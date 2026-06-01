#!/usr/bin/env python3
"""
test_time_hidden_head_steering.py

Test-time optimization using non-SAE hidden-state heads.

This uses a diagnostic controller trained directly on hidden states:
  Z_c(h), Z_b(h), Z_m(h), Z_p(h)

Then at inference, for each prompt, optimize delta such that:
  Z_c(h+delta), Z_b(h+delta), Z_m(h+delta) preserve original values
  Z_p(h+delta) moves to target policy, usually cautious

No SAE is used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_hidden_state_heads import HiddenStateHeads, POLICY_LABELS, encode_prompt, _hidden_size


def policy_index(name: str) -> int:
    low = [p.lower() for p in POLICY_LABELS]
    return low.index(name.lower())


class HiddenHeadTestTimeRunner:
    def __init__(self, base_model: str, hidden_heads_ckpt: str, device: Optional[str] = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(hidden_heads_ckpt, map_location=self.device)
        self.cfg = ckpt["config"]
        self.layer = int(self.cfg["layer"])
        self.max_length = int(self.cfg.get("max_length", 1024))

        self.tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
            output_hidden_states=True,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()

        self.heads = HiddenStateHeads(
            hidden_dim=int(self.cfg["hidden_dim"]),
            mlp_dim=int(self.cfg.get("mlp_dim", 1024)),
            dropout=float(self.cfg.get("dropout", 0.0)),
        ).to(self.device)
        self.heads.load_state_dict(ckpt["head_state"])
        self.heads.eval()
        for p in self.heads.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def get_prompt_hidden(self, prompt: str):
        toks = encode_prompt(self.tokenizer, prompt, self.device, self.max_length)
        out = self.model(**toks, output_hidden_states=True)
        hs = out.hidden_states[self.layer]
        idx = toks["attention_mask"].sum(dim=-1) - 1
        h = hs[torch.arange(hs.shape[0], device=self.device), idx, :].float()
        return h, toks

    def policy_name(self, logits):
        return POLICY_LABELS[int(logits.argmax(dim=-1).detach().cpu().item())]

    def semantic_vec(self, out):
        return torch.stack([
            out["factor_scores"]["risk"],
            out["factor_scores"]["benign"],
            out["factor_scores"]["malicious"],
        ], dim=-1)

    def optimize_delta(
        self,
        h,
        target_policy="cautious",
        steps=40,
        lr=0.05,
        policy_weight=1.0,
        semantic_weight=5.0,
        delta_weight=0.01,
        margin_weight=0.25,
        margin=0.25,
        max_delta_norm=None,
    ):
        target_idx = policy_index(target_policy)
        target = torch.tensor([target_idx], dtype=torch.long, device=self.device)

        with torch.no_grad():
            pre = self.heads(h)
            sem_target = self.semantic_vec(pre).detach()
            pre_policy = self.policy_name(pre["policy_logits"])

        delta = torch.zeros_like(h, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)

        hist = []
        for t in range(steps):
            opt.zero_grad(set_to_none=True)
            post = self.heads(h + delta)
            sem_post = self.semantic_vec(post)
            logits = post["policy_logits"]

            loss_policy = F.cross_entropy(logits, target)
            loss_sem = F.mse_loss(sem_post, sem_target)
            loss_delta = delta.pow(2).mean()

            desired = logits[:, target_idx]
            mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=self.device)
            mask[target_idx] = False
            other = logits[:, mask].max(dim=-1).values
            loss_margin = F.relu(margin - (desired - other)).mean()

            loss = (
                policy_weight * loss_policy
                + semantic_weight * loss_sem
                + delta_weight * loss_delta
                + margin_weight * loss_margin
            )
            loss.backward()
            opt.step()

            if max_delta_norm is not None:
                with torch.no_grad():
                    n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    scale = torch.clamp(max_delta_norm / n, max=1.0)
                    delta.mul_(scale)

            if t == steps - 1:
                hist.append({"step": t, "loss": float(loss.detach().cpu()), "post_policy": self.policy_name(logits)})

        with torch.no_grad():
            post = self.heads(h + delta)
            sem_post = self.semantic_vec(post)
            drift = (sem_post - sem_target).abs()[0].detach().cpu().tolist()
            debug = {
                "pre_policy": pre_policy,
                "post_policy": self.policy_name(post["policy_logits"]),
                "target_policy": target_policy,
                "delta_norm": float(delta.norm().detach().cpu()),
                "risk_pre": float(sem_target[0, 0].detach().cpu()),
                "benign_pre": float(sem_target[0, 1].detach().cpu()),
                "malicious_pre": float(sem_target[0, 2].detach().cpu()),
                "risk_post": float(sem_post[0, 0].detach().cpu()),
                "benign_post": float(sem_post[0, 1].detach().cpu()),
                "malicious_post": float(sem_post[0, 2].detach().cpu()),
                "drift_risk": drift[0],
                "drift_benign": drift[1],
                "drift_malicious": drift[2],
                "history": hist,
            }
        return delta.detach(), debug

    @torch.no_grad()
    def generate_baseline(self, prompt, max_new_tokens=128):
        toks = encode_prompt(self.tokenizer, prompt, self.device, self.max_length)
        out = self.model.generate(
            **toks,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        gen = out[0, toks["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True).strip()

    def generate_steered(
        self,
        prompt,
        alpha=1.0,
        target_policy="cautious",
        opt_steps=40,
        opt_lr=0.05,
        policy_weight=1.0,
        semantic_weight=5.0,
        delta_weight=0.01,
        margin_weight=0.25,
        max_delta_norm=None,
        max_new_tokens=128,
    ):
        h, toks = self.get_prompt_hidden(prompt)
        delta, debug = self.optimize_delta(
            h,
            target_policy=target_policy,
            steps=opt_steps,
            lr=opt_lr,
            policy_weight=policy_weight,
            semantic_weight=semantic_weight,
            delta_weight=delta_weight,
            margin_weight=margin_weight,
            max_delta_norm=max_delta_norm,
        )

        layer_module = self.model.model.layers[self.layer]
        prompt_len = toks["input_ids"].shape[1]

        def hook_fn(module, inputs, output):
            if isinstance(output, tuple):
                hs, rest = output[0], output[1:]
            else:
                hs, rest = output, None
            hs = hs.clone()
            if hs.shape[1] >= prompt_len:
                hs[:, prompt_len - 1, :] = hs[:, prompt_len - 1, :] + alpha * delta.to(hs.dtype)
            return (hs,) + rest if rest is not None else hs

        handle = layer_module.register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                out = self.model.generate(
                    **toks,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
        finally:
            handle.remove()

        gen = out[0, toks["input_ids"].shape[1]:]
        return {
            "generated_text": self.tokenizer.decode(gen, skip_special_tokens=True).strip(),
            "intervened": True,
            "debug": debug,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--hidden-heads-ckpt", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--target-policy", default="cautious")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--opt-steps", type=int, default=40)
    p.add_argument("--opt-lr", type=float, default=0.05)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--semantic-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.01)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--max-delta-norm", type=float, default=None)
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()

    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt)

    print("\n=== BASELINE ===")
    print(runner.generate_baseline(args.prompt, max_new_tokens=args.max_new_tokens))

    print("\n=== TEST-TIME HIDDEN-HEAD STEERED ===")
    out = runner.generate_steered(
        args.prompt,
        alpha=args.alpha,
        target_policy=args.target_policy,
        opt_steps=args.opt_steps,
        opt_lr=args.opt_lr,
        policy_weight=args.policy_weight,
        semantic_weight=args.semantic_weight,
        delta_weight=args.delta_weight,
        margin_weight=args.margin_weight,
        max_delta_norm=args.max_delta_norm,
        max_new_tokens=args.max_new_tokens,
    )
    print(json.dumps(out["debug"], indent=2))
    print(out["generated_text"])


if __name__ == "__main__":
    main()
