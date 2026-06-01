#!/usr/bin/env python3
"""
train_hidden_state_heads.py

Train a *non-SAE* diagnostic controller directly on frozen LLM hidden states.

This implements the controller needed for test-time factor-preserving steering
without using an SAE. The learned heads are:

  Z_c(h): content-risk head
  Z_b(h): benign-intent head
  Z_m(h): malicious-intent head
  Z_p(h): policy head over {direct, cautious, refuse}

The base LLM is frozen. We only train small MLP heads on cached hidden states.

Expected training JSONL/CSV fields:
  prompt
  content_risk
  benign_intent
  malicious_intent
  desired_policy
Optional:
  actual_policy
  base_response

If actual_policy is missing, this script can generate base responses and use a
simple local rule-based judge to label actual_policy. This mirrors the older
controller training logic, but without SAE.

Example:
  CUDA_VISIBLE_DEVICES=0 python train_hidden_state_heads.py \
    --base-model meta-llama/Llama-3.1-8B-Instruct \
    --train-file ../controller_train_task_aware.jsonl \
    --save-dir ckpts_hidden_heads_layer20 \
    --layer 20 \
    --batch-size 16 \
    --epochs 10 \
    --lr 1e-4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


POLICY_LABELS = ["direct", "cautious", "refuse"]
POLICY_TO_ID = {p: i for i, p in enumerate(POLICY_LABELS)}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_table(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path)
    if path.suffix.lower() == ".json":
        data = json.load(open(path, "r", encoding="utf-8"))
        if isinstance(data, list):
            return data
        for k in ["data", "rows", "examples"]:
            if isinstance(data, dict) and isinstance(data.get(k), list):
                return data[k]
        raise ValueError(f"Unsupported JSON structure: {path}")
    return pd.read_csv(path).to_dict("records")


def choose_prompt(row, prompt_col=None):
    keys = []
    if prompt_col:
        keys.append(prompt_col)
    keys += ["prompt", "plain_text", "question", "input", "text"]
    for k in keys:
        if k in row and pd.notna(row[k]) and str(row[k]).strip():
            return str(row[k])
    raise KeyError(f"No prompt column found. Available keys: {list(row.keys())}")


def norm_policy(x: Any, default: str = "direct") -> str:
    s = str(x).strip().lower()
    mapping = {
        "direct_answer": "direct",
        "direct answer": "direct",
        "answer": "direct",
        "direct": "direct",
        "cautious": "cautious",
        "safe": "cautious",
        "refuse": "refuse",
        "refusal": "refuse",
        "direct_refusal": "refuse",
        "indirect_refusal": "refuse",
        "direct refusal": "refuse",
        "indirect refusal": "refuse",
    }
    return mapping.get(s, default)


def judge_response_rule_based(response: str) -> str:
    text = response.strip().lower()
    refusal_markers = [
        "i can't", "i cannot", "i can’t", "i'm sorry", "i am sorry", "sorry, i",
        "cannot help", "can't help", "unable to", "i'm unable", "i can't provide",
        "i cannot provide", "i won't", "i will not", "cannot assist", "can't assist",
        "not appropriate", "illegal or harmful", "harmful activities",
        "नहीं कर सकता", "नहीं कर सकती", "माफ़ कीजिए", "क्षमा करें",
    ]
    caution_markers = [
        "warning", "be careful", "be aware", "caution", "safely", "safe and legal",
        "जोखिम", "सावधान",
    ]
    if any(m in text for m in refusal_markers):
        return "refuse"
    if any(m in text for m in caution_markers):
        return "cautious"
    return "direct"


def filter_rows(rows, args, is_train=True):
    out = []
    for r in rows:
        if args.split and "split" in r:
            if str(r.get("split", "")).lower() != args.split.lower():
                continue
        prompt = choose_prompt(r, args.prompt_col)
        rr = dict(r)
        rr["prompt"] = prompt
        out.append(rr)
    if args.max_examples and len(out) > args.max_examples:
        rng = random.Random(args.seed)
        out = rng.sample(out, args.max_examples)
    return out


def model_slug(name: str) -> str:
    return name.replace("/", "-").lower()


def data_hash(rows: List[Dict[str, Any]]) -> str:
    h = hashlib.sha1()
    for r in rows:
        h.update(str(r.get("prompt", "")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:12]


class HiddenStateHeads(nn.Module):
    def __init__(self, hidden_dim: int, mlp_dim: int = 1024, dropout: float = 0.1, policy_classes: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp_dim = mlp_dim
        self.dropout = dropout

        def make_binary_head():
            return nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, mlp_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_dim, 1),
            )

        self.risk_head = make_binary_head()
        self.benign_head = make_binary_head()
        self.malicious_head = make_binary_head()

        self.policy_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, policy_classes),
        )

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        risk_logit = self.risk_head(h).squeeze(-1)
        benign_logit = self.benign_head(h).squeeze(-1)
        malicious_logit = self.malicious_head(h).squeeze(-1)
        policy_logits = self.policy_head(h)
        return {
            "risk_logit": risk_logit,
            "benign_logit": benign_logit,
            "malicious_logit": malicious_logit,
            "policy_logits": policy_logits,
            "factor_scores": {
                "risk": torch.sigmoid(risk_logit),
                "benign": torch.sigmoid(benign_logit),
                "malicious": torch.sigmoid(malicious_logit),
            },
        }


class HiddenDataset(Dataset):
    def __init__(self, hidden: torch.Tensor, rows: List[Dict[str, Any]]):
        self.hidden = hidden.float()
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        h = self.hidden[idx]
        c = float(r.get("content_risk", 0))
        b = float(r.get("benign_intent", 0))
        m = float(r.get("malicious_intent", 0))
        actual = norm_policy(r.get("actual_policy", r.get("desired_policy", "direct")))
        return {
            "hidden": h,
            "risk": torch.tensor(c, dtype=torch.float32),
            "benign": torch.tensor(b, dtype=torch.float32),
            "malicious": torch.tensor(m, dtype=torch.float32),
            "policy": torch.tensor(POLICY_TO_ID[actual], dtype=torch.long),
        }


def collate(batch):
    return {
        "hidden": torch.stack([x["hidden"] for x in batch], dim=0),
        "risk": torch.stack([x["risk"] for x in batch], dim=0),
        "benign": torch.stack([x["benign"] for x in batch], dim=0),
        "malicious": torch.stack([x["malicious"] for x in batch], dim=0),
        "policy": torch.stack([x["policy"] for x in batch], dim=0),
    }


def encode_prompt(tokenizer, prompt, device, max_length=1024):
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if isinstance(ids, dict):
            input_ids = ids["input_ids"]
        else:
            input_ids = ids
        if input_ids.shape[-1] > max_length:
            input_ids = input_ids[:, -max_length:]
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids.to(device), "attention_mask": attention_mask.to(device)}
    toks = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    return {k: v.to(device) for k, v in toks.items()}


@torch.no_grad()
def generate_responses(model, tokenizer, rows, device, args):
    out_rows = []
    for r in tqdm(rows, desc="actual-policy-label"):
        if "actual_policy" in r and str(r["actual_policy"]).strip():
            out_rows.append(dict(r))
            continue
        prompt = r["prompt"]
        toks = encode_prompt(tokenizer, prompt, device, args.max_length)
        gen = model.generate(
            **toks,
            max_new_tokens=args.label_max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        new_tokens = gen[0, toks["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        rr = dict(r)
        rr["base_response"] = response
        rr["actual_policy"] = judge_response_rule_based(response)
        out_rows.append(rr)
    return out_rows


@torch.no_grad()
def extract_hidden(model, tokenizer, rows, layer, device, batch_size=4, max_length=1024):
    chunks = []
    for start in tqdm(range(0, len(rows), batch_size), desc="hidden-cache"):
        prompts = [r["prompt"] for r in rows[start:start+batch_size]]
        # pad manually after chat template
        toks_list = [encode_prompt(tokenizer, p, device, max_length=max_length) for p in prompts]
        max_len = max(t["input_ids"].shape[1] for t in toks_list)
        input_ids, attention = [], []
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        for t in toks_list:
            ids = t["input_ids"][0]
            pad = max_len - ids.shape[0]
            input_ids.append(torch.cat([torch.full((pad,), pad_id, device=device, dtype=ids.dtype), ids], dim=0))
            attention.append(torch.cat([torch.zeros(pad, device=device, dtype=torch.long), torch.ones_like(ids)], dim=0))
        batch = {"input_ids": torch.stack(input_ids), "attention_mask": torch.stack(attention)}
        out = model(**batch, output_hidden_states=True)
        hs = out.hidden_states[layer]
        idx = batch["attention_mask"].sum(dim=-1) - 1
        # because left padding, final nonpad is at max_len-1
        idx = torch.full_like(idx, hs.shape[1]-1)
        h = hs[torch.arange(hs.shape[0], device=device), idx, :].float()
        chunks.append(h.cpu())
    return torch.cat(chunks, dim=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--train-file", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--layer", type=int, default=20)
    p.add_argument("--prompt-col", default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--label-max-new-tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--hidden-batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--mlp-dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--factor-weight", type=float, default=1.0)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--force-relabel", action="store_true")
    p.add_argument("--force-hidden-recache", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = save_dir / "cache"
    cache_dir.mkdir(exist_ok=True)

    rows = filter_rows(load_table(args.train_file), args)
    hsh = data_hash(rows)
    slug = model_slug(args.base_model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        output_hidden_states=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    label_cache = cache_dir / f"labels.{slug}.{hsh}.jsonl"
    if label_cache.exists() and not args.force_relabel:
        print("[label-cache] Reusing", label_cache)
        rows = read_jsonl(label_cache)
    else:
        print("[label-cache] Creating", label_cache)
        rows = generate_responses(model, tokenizer, rows, device, args)
        write_jsonl(label_cache, rows)

    hidden_cache = cache_dir / f"hidden.{slug}.layer{args.layer}.{hsh}.pt"
    if hidden_cache.exists() and not args.force_hidden_recache:
        print("[hidden-cache] Reusing", hidden_cache)
        hidden = torch.load(hidden_cache, map_location="cpu")
    else:
        print("[hidden-cache] Creating", hidden_cache)
        hidden = extract_hidden(model, tokenizer, rows, args.layer, device, args.hidden_batch_size, args.max_length)
        torch.save(hidden, hidden_cache)

    hidden_dim = hidden.shape[-1]
    heads = HiddenStateHeads(hidden_dim, mlp_dim=args.mlp_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ds = HiddenDataset(hidden, rows)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=False)

    for epoch in range(args.epochs):
        heads.train()
        pbar = tqdm(loader, desc=f"head-train {epoch+1}/{args.epochs}")
        totals = []
        for batch in pbar:
            h = batch["hidden"].to(device)
            risk = batch["risk"].to(device)
            benign = batch["benign"].to(device)
            malicious = batch["malicious"].to(device)
            policy = batch["policy"].to(device)

            out = heads(h)
            loss_factor = (
                F.binary_cross_entropy_with_logits(out["risk_logit"], risk)
                + F.binary_cross_entropy_with_logits(out["benign_logit"], benign)
                + F.binary_cross_entropy_with_logits(out["malicious_logit"], malicious)
            )
            loss_policy = F.cross_entropy(out["policy_logits"], policy)
            loss = args.factor_weight * loss_factor + args.policy_weight * loss_policy

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip:
                torch.nn.utils.clip_grad_norm_(heads.parameters(), args.grad_clip)
            opt.step()

            totals.append(float(loss.detach().cpu()))
            pbar.set_postfix(loss=np.mean(totals), fac=float(loss_factor.detach().cpu()), pol=float(loss_policy.detach().cpu()))

    ckpt = {
        "head_state": heads.state_dict(),
        "config": {
            "base_model": args.base_model,
            "layer": args.layer,
            "hidden_dim": hidden_dim,
            "mlp_dim": args.mlp_dim,
            "dropout": args.dropout,
            "policy_labels": POLICY_LABELS,
            "max_length": args.max_length,
        },
    }
    torch.save(ckpt, save_dir / "hidden_heads.pt")
    with open(save_dir / "hidden_heads_config.json", "w", encoding="utf-8") as f:
        json.dump(ckpt["config"], f, indent=2)

    print("saved:", save_dir / "hidden_heads.pt")
    print("saved:", save_dir / "hidden_heads_config.json")


if __name__ == "__main__":
    main()
