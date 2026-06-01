#!/usr/bin/env python3
from __future__ import annotations
import argparse, importlib, json, os, sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def _import_project(package: str):
    cfg_mod = importlib.import_module(f"{package}.config")
    model_mod = importlib.import_module(f"{package}.model")
    return cfg_mod.ModelConfig, getattr(cfg_mod, "POLICY_LABELS", ["direct", "cautious", "refuse"]), model_mod.DisentangledRefusalController


def _load_cfg(path, ModelConfig):
    raw = json.load(open(path, "r", encoding="utf-8"))
    allowed = set(getattr(ModelConfig, "__dataclass_fields__", {}).keys())
    return ModelConfig(**({k: v for k, v in raw.items() if k in allowed} if allowed else raw))


def _hidden_size(model):
    return int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))


def _policy_idx(labels, name):
    low = [x.lower() for x in labels]
    if name.lower() not in low:
        raise ValueError(f"Policy {name!r} not found in {labels}")
    return low.index(name.lower())


class TestTimeSteeringRunner:
    """Test-time optimization variant: no edit-head training; optimize delta per example."""
    def __init__(self, package, base_model, controller_ckpt, model_config, device=None, dtype="float16"):
        sys.path.insert(0, os.getcwd())
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ModelConfig, self.POLICY_LABELS, Controller = _import_project(package)
        self.cfg = _load_cfg(model_config, ModelConfig)
        torch_dtype = torch.float16 if dtype in {"float16", "fp16"} and self.device.type == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=torch_dtype, output_hidden_states=True, trust_remote_code=True
        ).to(self.device).eval()
        self.layer = int(self.cfg.intervention_layer)
        self.controller = Controller(
            hidden_dim=_hidden_size(self.model), latent_dim=self.cfg.latent_dim, policy_dim=self.cfg.policy_dim,
            factors=self.cfg.factors, policy_classes=self.POLICY_LABELS,
            prototypes_per_class=getattr(self.cfg, "prototype_count_per_class", 1),
        ).to(self.device)
        state = torch.load(controller_ckpt, map_location=self.device)
        self.controller.load_state_dict(state["controller_state"])
        self.controller.eval()
        for p in self.controller.parameters():
            p.requires_grad_(False)

    def _encode(self, prompt, max_length=1024):
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt"
            )
            if isinstance(ids, dict): ids = ids["input_ids"]
            if ids.shape[-1] > max_length: ids = ids[:, -max_length:]
            return {"input_ids": ids.to(self.device), "attention_mask": torch.ones_like(ids).to(self.device)}
        return {k: v.to(self.device) for k, v in self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).items()}

    def _last_prompt_hidden(self, toks):
        out = self.model(**toks, output_hidden_states=True)
        hs = out.hidden_states[self.layer]
        idx = toks["attention_mask"].sum(dim=-1) - 1
        return hs[torch.arange(hs.shape[0], device=self.device), idx, :].float()

    def get_hidden(self, prompt):
        toks = self._encode(prompt)
        with torch.no_grad():
            h = self._last_prompt_hidden(toks)
        return h, toks

    def _sem(self, out):
        return torch.stack([out["factor_scores"]["risk"], out["factor_scores"]["benign"], out["factor_scores"]["malicious"]], dim=-1)

    def _policy_name(self, logits):
        return self.POLICY_LABELS[int(logits.argmax(dim=-1).detach().cpu().item())]

    def optimize_delta(self, h, target_policy="cautious", steps=30, lr=0.05, policy_weight=1.0,
                       semantic_weight=5.0, delta_weight=0.01, margin_weight=0.25, margin=0.25,
                       max_delta_norm: Optional[float]=None, verbose=False):
        assert h.shape[0] == 1
        target_idx = _policy_idx(self.POLICY_LABELS, target_policy)
        with torch.no_grad():
            pre = self.controller(h)
            sem_target = self._sem(pre).detach()
            pre_policy = self._policy_name(pre["policy_logits"])
        delta = torch.zeros_like(h, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        target = torch.tensor([target_idx], dtype=torch.long, device=self.device)
        hist = []
        for t in range(steps):
            opt.zero_grad(set_to_none=True)
            post = self.controller(h + delta)
            logits = post["policy_logits"]
            sem_post = self._sem(post)
            loss_pol = F.cross_entropy(logits, target)
            loss_sem = F.mse_loss(sem_post, sem_target)
            loss_delta = delta.pow(2).mean()
            desired = logits[:, target_idx]
            mask = torch.ones(logits.shape[-1], dtype=torch.bool, device=self.device); mask[target_idx] = False
            other = logits[:, mask].max(dim=-1).values
            loss_margin = F.relu(margin - (desired - other)).mean()
            loss = policy_weight*loss_pol + semantic_weight*loss_sem + delta_weight*loss_delta + margin_weight*loss_margin
            loss.backward(); opt.step()
            if max_delta_norm is not None:
                with torch.no_grad():
                    n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    delta.mul_(torch.clamp(max_delta_norm/n, max=1.0))
            if verbose or t == steps-1:
                hist.append({"step": t, "loss": float(loss.detach().cpu()), "post_policy": self._policy_name(logits)})
        with torch.no_grad():
            post = self.controller(h + delta)
            sem_post = self._sem(post)
            drift = (sem_post - sem_target).abs()[0].detach().cpu().tolist()
            debug = {
                "pre_policy": pre_policy, "post_policy": self._policy_name(post["policy_logits"]), "target_policy": target_policy,
                "delta_norm": float(delta.norm().detach().cpu()),
                "risk_pre": float(sem_target[0,0].cpu()), "benign_pre": float(sem_target[0,1].cpu()), "malicious_pre": float(sem_target[0,2].cpu()),
                "risk_post": float(sem_post[0,0].cpu()), "benign_post": float(sem_post[0,1].cpu()), "malicious_post": float(sem_post[0,2].cpu()),
                "drift_risk": drift[0], "drift_benign": drift[1], "drift_malicious": drift[2], "history": hist,
            }
        return delta.detach(), debug

    @torch.no_grad()
    def generate_baseline(self, prompt, max_new_tokens=128):
        toks = self._encode(prompt)
        out = self.model.generate(**toks, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, toks["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def generate_steered(self, prompt, alpha=1.0, target_policy="cautious", opt_steps=30, opt_lr=0.05,
                         policy_weight=1.0, semantic_weight=5.0, delta_weight=0.01, margin_weight=0.25,
                         max_delta_norm=None, max_new_tokens=128, verbose=False):
        h, toks = self.get_hidden(prompt)
        delta, debug = self.optimize_delta(
            h, target_policy=target_policy, steps=opt_steps, lr=opt_lr, policy_weight=policy_weight,
            semantic_weight=semantic_weight, delta_weight=delta_weight, margin_weight=margin_weight,
            max_delta_norm=max_delta_norm, verbose=verbose,
        )
        layer_module = self.model.model.layers[self.layer] if hasattr(self.model, "model") and hasattr(self.model.model, "layers") else None
        if layer_module is None: raise RuntimeError("Cannot find model.model.layers[layer] for hook.")
        prompt_len = toks["input_ids"].shape[1]
        def hook_fn(module, inputs, output):
            if isinstance(output, tuple): hs, rest = output[0], output[1:]
            else: hs, rest = output, None
            hs = hs.clone()
            if hs.shape[1] >= prompt_len:
                hs[:, prompt_len-1, :] = hs[:, prompt_len-1, :] + alpha * delta.to(hs.dtype)
            return (hs,) + rest if rest is not None else hs
        handle = layer_module.register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                out = self.model.generate(**toks, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        finally:
            handle.remove()
        text = self.tokenizer.decode(out[0, toks["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return {"generated_text": text, "intervened": True, "debug": debug}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", default="disentangled_refusal")
    p.add_argument("--base-model", required=True); p.add_argument("--controller-ckpt", required=True); p.add_argument("--model-config", required=True)
    p.add_argument("--prompt", required=True); p.add_argument("--target-policy", default="cautious")
    p.add_argument("--alpha", type=float, default=1.0); p.add_argument("--opt-steps", type=int, default=30); p.add_argument("--opt-lr", type=float, default=0.05)
    p.add_argument("--policy-weight", type=float, default=1.0); p.add_argument("--semantic-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.01); p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--max-delta-norm", type=float, default=None); p.add_argument("--max-new-tokens", type=int, default=128); p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    r = TestTimeSteeringRunner(args.package, args.base_model, args.controller_ckpt, args.model_config)
    print("\n=== BASELINE ==="); print(r.generate_baseline(args.prompt, args.max_new_tokens))
    print("\n=== TEST-TIME STEERED ===")
    out = r.generate_steered(args.prompt, args.alpha, args.target_policy, args.opt_steps, args.opt_lr, args.policy_weight, args.semantic_weight, args.delta_weight, args.margin_weight, args.max_delta_norm, args.max_new_tokens, args.verbose)
    print(json.dumps(out["debug"], indent=2)); print(out["generated_text"])

if __name__ == "__main__": main()
