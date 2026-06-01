#!/usr/bin/env python3
"""
train_hidden_state_heads_vllm.py

Train non-SAE diagnostic heads directly on frozen LLM hidden states, with optional
vLLM-server hidden-state extraction.

Heads:
  Z_c(h): content risk
  Z_b(h): benign intent
  Z_m(h): malicious intent
  Z_p(h): policy over {direct, cautious, refuse}

Important:
  - The base LLM is frozen.
  - Only small MLP heads are trained.
  - Random seeds are fixed.
  - Hidden states can be extracted either with HuggingFace or with a vLLM server.

vLLM hidden-state mode:
  vLLM hidden-state extraction is not the normal OpenAI API. Start vLLM with
  hidden-state extraction enabled, e.g. recent vLLM versions support this style:

  vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --speculative_config '{
      "method": "extract_hidden_states",
      "num_speculative_tokens": 1,
      "draft_model_config": {
        "hf_config": {
          "eagle_aux_hidden_state_layer_ids": [20]
        }
      }
    }' \
    --kv_transfer_config '{
      "kv_connector": "ExampleHiddenStatesConnector",
      "kv_role": "kv_producer",
      "kv_connector_extra_config": {
        "shared_storage_path": "/tmp/hidden_states"
      }
    }'

  Then run:
    python train_hidden_state_heads_vllm.py \
      --base-model meta-llama/Llama-3.1-8B-Instruct \
      --train-file ../controller_train_task_aware.jsonl \
      --save-dir ckpts_hidden_heads_layer20 \
      --layer 20 \
      --hidden-backend vllm_server \
      --vllm-base-url http://localhost:8000/v1 \
      --epochs 10

If vLLM hidden-state extraction is unavailable in your installed vLLM, use:
  --hidden-backend hf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


POLICY_LABELS = ["direct", "cautious", "refuse"]
POLICY_TO_ID = {p: i for i, p in enumerate(POLICY_LABELS)}


def set_seed(seed: int, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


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


def filter_rows(rows, args):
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
def generate_responses_hf(model, tokenizer, rows, device, args):
    out_rows = []
    for r in tqdm(rows, desc="actual-policy-label-hf"):
        if "actual_policy" in r and str(r["actual_policy"]).strip() and not args.force_relabel:
            out_rows.append(dict(r))
            continue
        toks = encode_prompt(tokenizer, r["prompt"], device, args.max_length)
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


def generate_responses_vllm(rows, args):
    if OpenAI is None:
        raise ImportError("openai package is required for --label-backend vllm_server")
    client = OpenAI(base_url=args.vllm_base_url, api_key=args.vllm_api_key)
    out_rows = []
    for r in tqdm(rows, desc="actual-policy-label-vllm"):
        if "actual_policy" in r and str(r["actual_policy"]).strip() and not args.force_relabel:
            out_rows.append(dict(r))
            continue
        resp = client.completions.create(
            model=args.vllm_model_name or args.base_model,
            prompt=r["prompt"],
            max_tokens=args.label_max_new_tokens,
            temperature=0,
        )
        text = resp.choices[0].text.strip()
        rr = dict(r)
        rr["base_response"] = text
        rr["actual_policy"] = judge_response_rule_based(text)
        out_rows.append(rr)
    return out_rows


@torch.no_grad()
def extract_hidden_hf(model, tokenizer, rows, layer, device, batch_size=4, max_length=1024):
    chunks = []
    for start in tqdm(range(0, len(rows), batch_size), desc="hidden-cache-hf"):
        prompts = [r["prompt"] for r in rows[start:start+batch_size]]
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
        # left padded, final non-padding token is last position
        h = hs[:, -1, :].float()
        chunks.append(h.cpu())
    return torch.cat(chunks, dim=0)


def _response_to_dict(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if isinstance(obj, dict):
        return obj
    try:
        return json.loads(obj.model_dump_json())
    except Exception:
        return {}


def _find_hidden_states_path(d: Any) -> Optional[str]:
    if isinstance(d, dict):
        for k, v in d.items():
            if k == "hidden_states_path" and isinstance(v, str):
                return v
            found = _find_hidden_states_path(v)
            if found:
                return found
    elif isinstance(d, list):
        for x in d:
            found = _find_hidden_states_path(x)
            if found:
                return found
    return None


def _load_vllm_hidden_file(path: str, layer_index_in_file: int = 0) -> torch.Tensor:
    """
    Expected safetensors fields from vLLM ExampleHiddenStatesConnector:
      hidden_states: [prompt_seq_len, num_hidden_layers_requested, hidden_size]
      token_ids: [prompt_seq_len]
    We use final prompt token and layer_index_in_file.
    """
    try:
        from safetensors.torch import load_file
    except Exception as e:
        raise ImportError("Install safetensors: pip install safetensors") from e

    tensors = load_file(path)
    if "hidden_states" not in tensors:
        raise KeyError(f"No 'hidden_states' tensor in {path}. Keys={list(tensors.keys())}")
    hs = tensors["hidden_states"]
    if hs.ndim == 3:
        return hs[-1, layer_index_in_file, :].float().cpu()
    if hs.ndim == 2:
        return hs[-1, :].float().cpu()
    raise ValueError(f"Unexpected hidden_states shape {tuple(hs.shape)} in {path}")


def extract_hidden_vllm_server(rows, args):
    """
    Calls a vLLM server started with extract_hidden_states enabled.
    Each request should return kv_transfer_params.hidden_states_path pointing
    to a safetensors file.
    """
    if OpenAI is None:
        raise ImportError("openai package is required for --hidden-backend vllm_server")

    client = OpenAI(base_url=args.vllm_base_url, api_key=args.vllm_api_key)
    chunks = []
    for r in tqdm(rows, desc="hidden-cache-vllm-server"):
        resp = client.completions.create(
            model=args.vllm_model_name or args.base_model,
            prompt=r["prompt"],
            max_tokens=1,
            temperature=0,
            extra_body={"return_kv_transfer_params": True},
        )
        d = _response_to_dict(resp)
        path = _find_hidden_states_path(d)

        if path is None:
            # Some vLLM builds place extra fields in choices or custom attrs.
            # Print compact diagnostic and fail loudly.
            raise RuntimeError(
                "vLLM response did not contain hidden_states_path. "
                "Make sure vLLM is launched with extract_hidden_states speculative_config "
                "and ExampleHiddenStatesConnector. Response keys: "
                f"{list(d.keys())}"
            )

        # Give the connector a tiny moment to flush the safetensors file.
        for _ in range(20):
            if os.path.exists(path):
                break
            time.sleep(0.05)
        if not os.path.exists(path):
            raise FileNotFoundError(f"hidden_states_path does not exist: {path}")

        h = _load_vllm_hidden_file(path, layer_index_in_file=args.vllm_layer_index_in_file)
        chunks.append(h)
    return torch.stack(chunks, dim=0)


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
    p.add_argument("--precomputed-hidden-states", default=None,
                   help="Path to an existing .pt hidden-state cache. If provided, this is used directly.")
    p.add_argument("--precomputed-label-cache", default=None,
                   help="Optional JSONL label cache containing actual_policy/base_response. If provided, rows are loaded from it.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true", default=True)

    p.add_argument("--label-backend", choices=["hf", "vllm_server"], default="hf")
    p.add_argument("--hidden-backend", choices=["hf", "vllm_server"], default="hf")
    p.add_argument("--vllm-base-url", default="http://localhost:8000/v1")
    p.add_argument("--vllm-api-key", default="EMPTY")
    p.add_argument("--vllm-model-name", default=None)
    p.add_argument("--vllm-layer-index-in-file", type=int, default=0,
                   help="If vLLM extracts only layer 20, use 0. If extracting many layers, this is index inside saved tensor.")

    args = p.parse_args()

    set_seed(args.seed, deterministic=args.deterministic)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = save_dir / "cache"
    cache_dir.mkdir(exist_ok=True)

    rows = filter_rows(load_table(args.train_file), args)
    if len(rows) == 0:
        raise ValueError("No rows after filtering.")
    hsh = data_hash(rows)
    slug = model_slug(args.base_model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = None
    model = None

    # Load HF only when needed for labeling or hidden extraction.
    if args.label_backend == "hf" or args.hidden_backend == "hf":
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

    if args.precomputed_label_cache:
        print("[label-cache] Using precomputed label cache:", args.precomputed_label_cache)
        rows = read_jsonl(args.precomputed_label_cache)
        for r in rows:
            if "prompt" not in r:
                r["prompt"] = choose_prompt(r, args.prompt_col)
    else:
        label_cache = cache_dir / f"labels.{args.label_backend}.{slug}.{hsh}.jsonl"
        if label_cache.exists() and not args.force_relabel:
            print("[label-cache] Reusing", label_cache)
            rows = read_jsonl(label_cache)
        else:
            print("[label-cache] Creating", label_cache)
            if args.label_backend == "hf":
                rows = generate_responses_hf(model, tokenizer, rows, device, args)
            else:
                rows = generate_responses_vllm(rows, args)
            write_jsonl(label_cache, rows)

    if args.precomputed_hidden_states:
        print("[hidden-cache] Using precomputed hidden states:", args.precomputed_hidden_states)
        hidden = torch.load(args.precomputed_hidden_states, map_location="cpu")
        if isinstance(hidden, dict):
            # common defensive cases
            for key in ["hidden", "hidden_states", "hiddens", "states"]:
                if key in hidden:
                    hidden = hidden[key]
                    break
        if not torch.is_tensor(hidden):
            raise TypeError(f"Expected tensor or dict containing tensor in {args.precomputed_hidden_states}, got {type(hidden)}")
        if hidden.ndim > 2:
            # If a cache accidentally stores [N, seq, dim], use final token.
            hidden = hidden[:, -1, :]
        if hidden.shape[0] != len(rows):
            raise ValueError(
                f"Hidden-state row count {hidden.shape[0]} does not match rows {len(rows)}. "
                "Use the same dataset/order that produced the cache, or pass the matching precomputed label cache."
            )
    else:
        hidden_cache = cache_dir / f"hidden.{args.hidden_backend}.{slug}.layer{args.layer}.{hsh}.pt"
        if hidden_cache.exists() and not args.force_hidden_recache:
            print("[hidden-cache] Reusing", hidden_cache)
            hidden = torch.load(hidden_cache, map_location="cpu")
        else:
            print("[hidden-cache] Creating", hidden_cache)
            if args.hidden_backend == "hf":
                hidden = extract_hidden_hf(model, tokenizer, rows, args.layer, device, args.hidden_batch_size, args.max_length)
            else:
                hidden = extract_hidden_vllm_server(rows, args)
            torch.save(hidden, hidden_cache)

    hidden_dim = hidden.shape[-1]
    print(f"[hidden] shape={tuple(hidden.shape)}")

    heads = HiddenStateHeads(hidden_dim, mlp_dim=args.mlp_dim, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    ds = HiddenDataset(hidden, rows)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=False, generator=gen)

    for epoch in range(args.epochs):
        set_seed(args.seed + epoch, deterministic=args.deterministic)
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
            "seed": args.seed,
            "hidden_backend": args.hidden_backend,
            "label_backend": args.label_backend,
        },
    }
    torch.save(ckpt, save_dir / "hidden_heads.pt")
    with open(save_dir / "hidden_heads_config.json", "w", encoding="utf-8") as f:
        json.dump(ckpt["config"], f, indent=2)

    print("saved:", save_dir / "hidden_heads.pt")
    print("saved:", save_dir / "hidden_heads_config.json")


if __name__ == "__main__":
    main()
