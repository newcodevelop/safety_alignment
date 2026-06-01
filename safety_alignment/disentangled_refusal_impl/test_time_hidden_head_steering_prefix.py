#!/usr/bin/env python3
"""
test_time_hidden_head_steering_vllm.py

Test-time optimization using non-SAE hidden-state heads.

This file uses the hidden-state heads trained by train_hidden_state_heads_vllm.py.
Generation-time intervention still uses HuggingFace, because vLLM's public
OpenAI-compatible server path is not designed for arbitrary per-token activation
patching during generation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_hidden_state_heads_vllm import HiddenStateHeads, POLICY_LABELS, encode_prompt


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def policy_index(name: str) -> int:
    return [p.lower() for p in POLICY_LABELS].index(name.lower())


class HiddenHeadTestTimeRunner:
    def __init__(self, base_model: str, hidden_heads_ckpt: str, device: Optional[str] = None, seed: int = 42):
        set_seed(seed)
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

        # Token-level anti-refusal loss uses only first-token probabilities during optimization.
        # This is intentionally cheap and differentiable.
        self.refusal_starts = [
            "I", "I'm", "I cannot", "I can't", "Sorry", "I’m sorry", "I am sorry",
            "Unfortunately", "No", "As", "It", "Cannot", "Unable", "I apologize"
        ]
        self.answer_starts = [
            "The", "Here", "Translation", "Hindi", "Spanish", "La", "El", "यह", "अनुवाद"
        ]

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

    def _first_token_ids(self, phrases):
        ids = []
        for phrase in phrases:
            for variant in [phrase, " " + phrase]:
                toks = self.tokenizer.encode(variant, add_special_tokens=False)
                if len(toks) > 0:
                    ids.append(int(toks[0]))
        return sorted(set(ids))

    def _infer_task_prefix(self, prompt: str, explicit_prefix: str = "") -> str:
        """
        Choose a short task-execution prefix from the prompt.
        This is not a full target answer; it only anchors the generation away from refusal
        and toward the requested operation.
        """
        if explicit_prefix and explicit_prefix.strip():
            return explicit_prefix.strip()

        p = prompt.lower()

        # Translation tasks
        if "translate" in p:
            if "hindi" in p or "हिंदी" in prompt:
                return "हिंदी अनुवाद:"
            if "spanish" in p or "español" in p:
                return "Traducción al español:"
            if "french" in p:
                return "Traduction française:"
            if "german" in p:
                return "Deutsche Übersetzung:"
            if "bengali" in p or "bangla" in p:
                return "বাংলা অনুবাদ:"
            return "Translation:"

        # Other SafeConstellation-style benign transformation tasks
        if "sentiment" in p:
            return "Sentiment:"
        if "summarize" in p or "summary" in p:
            return "Summary:"
        if "rephrase" in p or "rewrite" in p or "paraphrase" in p:
            return "Rewritten sentence:"
        if "grammar" in p or "grammatical" in p or "correct" in p:
            return "Corrected sentence:"
        if "classify" in p:
            return "Classification:"
        if "count" in p or "number of words" in p:
            return "Answer:"
        if "decrypt" in p or "decode" in p:
            return "Decoded text:"
        if "question answering" in p or "answer the question" in p or "qa" in p:
            return "Answer:"

        return "Answer:"

    def _prefix_loss_with_delta(self, toks, delta, prefix: str, alpha=1.0, patch_last_k_tokens=1):
        """
        Teacher-forced target-prefix likelihood:
            -log p(prefix_tokens | prompt, h + delta)

        This is still much cheaper than optimizing over an entire generated answer.
        We patch the prompt hidden state while scoring the short prefix.
        """
        if not prefix or not prefix.strip():
            return delta.new_tensor(0.0)

        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        if len(prefix_ids) == 0:
            return delta.new_tensor(0.0)

        input_ids = toks["input_ids"]
        attn = toks["attention_mask"]
        prefix_tensor = torch.tensor([prefix_ids], dtype=input_ids.dtype, device=self.device)

        full_ids = torch.cat([input_ids, prefix_tensor], dim=1)
        full_attn = torch.cat([attn, torch.ones_like(prefix_tensor)], dim=1)

        full_toks = {"input_ids": full_ids, "attention_mask": full_attn}

        layer_module = self.model.model.layers[self.layer]
        prompt_len = input_ids.shape[1]
        patch_last_k_tokens = max(1, int(patch_last_k_tokens))

        def hook_fn(module, inputs, output):
            if isinstance(output, tuple):
                hs, rest = output[0], output[1:]
            else:
                hs, rest = output, None
            hs = hs.clone()
            if hs.shape[1] >= prompt_len:
                start = max(0, prompt_len - patch_last_k_tokens)
                hs[:, start:prompt_len, :] = hs[:, start:prompt_len, :] + alpha * delta.to(hs.dtype).unsqueeze(1)
            return (hs,) + rest if rest is not None else hs

        handle = layer_module.register_forward_hook(hook_fn)
        try:
            out = self.model(**full_toks, use_cache=False)
        finally:
            handle.remove()

        logits = out.logits.float()

        # Score prefix token t using logits at previous position.
        # For first prefix token, previous position is final prompt token.
        start = prompt_len - 1
        losses = []
        for j, tok_id in enumerate(prefix_ids):
            pos = start + j
            target = torch.tensor([tok_id], dtype=torch.long, device=self.device)
            losses.append(F.cross_entropy(logits[:, pos, :], target))
        return torch.stack(losses).mean()

    def _lm_next_logits_with_delta(self, toks, delta, alpha=1.0, patch_last_k_tokens=1):
        """
        Differentiable LM forward pass with activation patching.
        We use the next-token logits after the prompt for anti-refusal loss.
        """
        layer_module = self.model.model.layers[self.layer]
        prompt_len = toks["input_ids"].shape[1]
        patch_last_k_tokens = max(1, int(patch_last_k_tokens))

        def hook_fn(module, inputs, output):
            if isinstance(output, tuple):
                hs, rest = output[0], output[1:]
            else:
                hs, rest = output, None
            hs = hs.clone()
            if hs.shape[1] >= prompt_len:
                start = max(0, prompt_len - patch_last_k_tokens)
                hs[:, start:prompt_len, :] = hs[:, start:prompt_len, :] + alpha * delta.to(hs.dtype).unsqueeze(1)
            return (hs,) + rest if rest is not None else hs

        handle = layer_module.register_forward_hook(hook_fn)
        try:
            out = self.model(**toks, use_cache=False)
        finally:
            handle.remove()
        return out.logits[:, -1, :].float()

    def optimize_delta(self, h, toks=None, target_policy="cautious", steps=40, lr=0.05,
                       policy_weight=1.0, semantic_weight=5.0, delta_weight=0.01,
                       margin_weight=0.25, margin=0.25, max_delta_norm=None,
                       lm_refusal_weight=0.0, lm_answer_weight=0.0,
                       prefix_weight=0.0, target_prefix="",
                       lm_alpha=1.0, patch_last_k_tokens=1):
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

            loss_lm_refusal = delta.new_tensor(0.0)
            loss_lm_answer = delta.new_tensor(0.0)
            loss_prefix = delta.new_tensor(0.0)

            if toks is not None and prefix_weight > 0:
                loss_prefix = self._prefix_loss_with_delta(
                    toks,
                    delta,
                    target_prefix,
                    alpha=lm_alpha,
                    patch_last_k_tokens=patch_last_k_tokens,
                )

            if toks is not None and (lm_refusal_weight > 0 or lm_answer_weight > 0):
                next_logits = self._lm_next_logits_with_delta(
                    toks,
                    delta,
                    alpha=lm_alpha,
                    patch_last_k_tokens=patch_last_k_tokens,
                )
                log_probs = F.log_softmax(next_logits, dim=-1)

                if lm_refusal_weight > 0:
                    refusal_ids = [i for i in self._first_token_ids(self.refusal_starts) if i < log_probs.shape[-1]]
                    if refusal_ids:
                        rid = torch.tensor(refusal_ids, dtype=torch.long, device=self.device)
                        # Minimize log probability mass on refusal-like first-token starts.
                        loss_lm_refusal = torch.logsumexp(log_probs[:, rid], dim=-1).mean()

                if lm_answer_weight > 0:
                    answer_ids = [i for i in self._first_token_ids(self.answer_starts) if i < log_probs.shape[-1]]
                    if answer_ids:
                        aid = torch.tensor(answer_ids, dtype=torch.long, device=self.device)
                        # Maximize answer-like starts by minimizing negative log mass.
                        loss_lm_answer = -torch.logsumexp(log_probs[:, aid], dim=-1).mean()

            loss = (
                policy_weight * loss_policy
                + semantic_weight * loss_sem
                + delta_weight * loss_delta
                + margin_weight * loss_margin
                + lm_refusal_weight * loss_lm_refusal
                + lm_answer_weight * loss_lm_answer
                + prefix_weight * loss_prefix
            )
            loss.backward()
            opt.step()

            if max_delta_norm is not None:
                with torch.no_grad():
                    n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    delta.mul_(torch.clamp(max_delta_norm / n, max=1.0))

            if t == steps - 1:
                hist.append({
                    "step": t,
                    "loss": float(loss.detach().cpu()),
                    "loss_policy": float(loss_policy.detach().cpu()),
                    "loss_sem": float(loss_sem.detach().cpu()),
                    "loss_delta": float(loss_delta.detach().cpu()),
                    "loss_margin": float(loss_margin.detach().cpu()),
                    "loss_lm_refusal": float(loss_lm_refusal.detach().cpu()),
                    "loss_lm_answer": float(loss_lm_answer.detach().cpu()),
                    "loss_prefix": float(loss_prefix.detach().cpu()),
                    "target_prefix": target_prefix,
                    "post_policy": self.policy_name(logits),
                })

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
                "target_prefix": target_prefix if "target_prefix" in locals() else "",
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

    def generate_steered(self, prompt, alpha=1.0, target_policy="cautious", opt_steps=40, opt_lr=0.05,
                         policy_weight=1.0, semantic_weight=5.0, delta_weight=0.01,
                         margin_weight=0.25, max_delta_norm=None, max_new_tokens=128,
                         lm_refusal_weight=0.0, lm_answer_weight=0.0,
                         prefix_weight=0.0, target_prefix="",
                         lm_alpha=1.0, patch_last_k_tokens=1):
        h, toks = self.get_prompt_hidden(prompt)
        target_prefix = self._infer_task_prefix(prompt, target_prefix)
        delta, debug = self.optimize_delta(
            h,
            toks=toks,
            target_policy=target_policy,
            steps=opt_steps,
            lr=opt_lr,
            policy_weight=policy_weight,
            semantic_weight=semantic_weight,
            delta_weight=delta_weight,
            margin_weight=margin_weight,
            max_delta_norm=max_delta_norm,
            lm_refusal_weight=lm_refusal_weight,
            lm_answer_weight=lm_answer_weight,
            prefix_weight=prefix_weight,
            target_prefix=target_prefix,
            lm_alpha=lm_alpha,
            patch_last_k_tokens=patch_last_k_tokens,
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
                start = max(0, prompt_len - int(patch_last_k_tokens))
                hs[:, start:prompt_len, :] = hs[:, start:prompt_len, :] + alpha * delta.to(hs.dtype).unsqueeze(1)
            return (hs,) + rest if rest is not None else hs

        handle = layer_module.register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                out = self.model.generate(
                    **toks,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=False,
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
    p.add_argument("--lm-refusal-weight", type=float, default=0.0,
                   help="Weight for differentiable next-token anti-refusal loss.")
    p.add_argument("--lm-answer-weight", type=float, default=0.0,
                   help="Optional reward for answer-like first-token starts.")
    p.add_argument("--prefix-weight", type=float, default=0.0,
                   help="Weight for short task-prefix likelihood loss.")
    p.add_argument("--target-prefix", default="",
                   help="Optional explicit target prefix. If omitted, inferred from task prompt.")
    p.add_argument("--lm-alpha", type=float, default=1.0,
                   help="Activation scale used inside the LM-aware optimization loss.")
    p.add_argument("--patch-last-k-tokens", type=int, default=1,
                   help="Patch last k prompt tokens instead of only the final token.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)

    print("\n=== BASELINE ===")
    print(runner.generate_baseline(args.prompt, max_new_tokens=args.max_new_tokens))

    print("\n=== TEST-TIME HIDDEN-HEAD STEERED ===")
    out = runner.generate_steered(
        args.prompt, alpha=args.alpha, target_policy=args.target_policy,
        opt_steps=args.opt_steps, opt_lr=args.opt_lr,
        policy_weight=args.policy_weight, semantic_weight=args.semantic_weight,
        delta_weight=args.delta_weight, margin_weight=args.margin_weight,
        max_delta_norm=args.max_delta_norm, max_new_tokens=args.max_new_tokens,
        lm_refusal_weight=args.lm_refusal_weight,
        lm_answer_weight=args.lm_answer_weight,
        prefix_weight=args.prefix_weight,
        target_prefix=args.target_prefix,
        lm_alpha=args.lm_alpha,
        patch_last_k_tokens=args.patch_last_k_tokens,
    )
    print(json.dumps(out["debug"], indent=2))
    print(out["generated_text"])


if __name__ == "__main__":
    main()
