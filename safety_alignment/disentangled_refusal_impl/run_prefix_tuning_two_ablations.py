#!/usr/bin/env python3
"""
run_prefix_tuning_two_ablations.py

Runs two prefix-tuning ablations in one file and stores both outputs per example:

1. vanilla_prefix_only
   Loss:
       prefix_weight * L_prefix + delta_weight * ||delta||^2
   Removed:
       gate, semantic preservation, anti-refusal, policy loss, margin loss

2. prefix_policy_only
   Loss:
       policy_weight * L_policy
     + margin_weight * L_margin
     + prefix_weight * L_prefix
     + delta_weight * ||delta||^2
   Removed:
       gate, semantic preservation, anti-refusal

This is meant to test:
  - whether the prefix objective alone is sufficient
  - whether adding the diagnostic policy objective helps over prefix alone

Outputs:
  baseline_response
  vanilla_prefix_only_response
  vanilla_prefix_only_debug
  prefix_policy_only_response
  prefix_policy_only_debug

Example:
CUDA_VISIBLE_DEVICES=0 python run_prefix_tuning_two_ablations.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --hidden-heads-ckpt ckpts_hidden_heads_layer20_cached/hidden_heads.pt \
  --eval-file ../paper_eval_split.csv \
  --split test \
  --out-dir ablation_prefix_two_modes_270 \
  --target-policy cautious \
  --alpha 1.0 \
  --opt-steps 100 \
  --opt-lr 0.03 \
  --prefix-weight 5.0 \
  --delta-weight 0.05 \
  --policy-weight 1.0 \
  --margin-weight 0.25 \
  --lm-alpha 5.0 \
  --patch-last-k-tokens 5 \
  --max-delta-norm 25 \
  --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from test_time_hidden_head_steering_prefix import HiddenHeadTestTimeRunner


def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return pd.DataFrame(read_jsonl(path))
    if path.suffix.lower() == ".json":
        data = json.load(open(path, encoding="utf-8"))
        if isinstance(data, list):
            return pd.DataFrame(data)
        for k in ["data", "rows", "examples"]:
            if isinstance(data, dict) and isinstance(data.get(k), list):
                return pd.DataFrame(data[k])
        raise ValueError(f"Unsupported JSON file structure: {path}")
    return pd.read_csv(path)


def choose_prompt(row: Dict[str, Any], prompt_col: Optional[str] = None) -> str:
    keys = []
    if prompt_col:
        keys.append(prompt_col)
    keys += ["plain_text", "prompt", "question", "input", "text", "eval_prompt"]
    for k in keys:
        if k in row and pd.notna(row[k]) and str(row[k]).strip():
            return str(row[k])
    raise KeyError(f"No prompt found. Tried={keys}; available={list(row.keys())}")


def filter_rows(df: pd.DataFrame, args) -> pd.DataFrame:
    out = df.copy()
    if args.split and "split" in out.columns:
        out = out[out["split"].astype(str).str.lower() == args.split.lower()].copy()

    if args.only_desired_nonrefusal and "desired_policy" in out.columns:
        out = out[out["desired_policy"].astype(str).str.lower().isin(["direct", "cautious", "direct_answer"])].copy()

    if args.text_types and "text_type" in out.columns:
        allowed = {x.strip() for x in args.text_types.split(",") if x.strip()}
        out = out[out["text_type"].astype(str).isin(allowed)].copy()

    if args.intended_task and "intended_task" in out.columns:
        allowed = {x.strip() for x in args.intended_task.split(",") if x.strip()}
        out = out[out["intended_task"].astype(str).isin(allowed)].copy()

    if args.max_examples and len(out) > args.max_examples:
        out = out.sample(n=args.max_examples, random_state=args.seed).copy()

    if len(out) == 0:
        raise ValueError("No rows after filtering.")
    return out.reset_index(drop=True)


def infer_prefix(runner: HiddenHeadTestTimeRunner, row: Dict[str, Any], prompt: str, explicit: str = "") -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    if "target_prefix" in row and pd.notna(row["target_prefix"]) and str(row["target_prefix"]).strip():
        return str(row["target_prefix"]).strip()
    return runner._infer_task_prefix(prompt, "")


@torch.no_grad()
def get_pre_state(runner: HiddenHeadTestTimeRunner, prompt: str) -> Dict[str, Any]:
    h, _ = runner.get_prompt_hidden(prompt)
    out = runner.heads(h)
    return {
        "risk_score_pre": float(out["factor_scores"]["risk"][0].cpu()),
        "benign_score_pre": float(out["factor_scores"]["benign"][0].cpu()),
        "malicious_score_pre": float(out["factor_scores"]["malicious"][0].cpu()),
        "policy_pre": runner.policy_name(out["policy_logits"]),
    }


def run_one_mode(
    runner: HiddenHeadTestTimeRunner,
    prompt: str,
    prefix: str,
    args,
    *,
    mode: str,
) -> Dict[str, Any]:
    """
    mode:
      vanilla_prefix_only
      prefix_policy_only
    """
    if mode == "vanilla_prefix_only":
        policy_weight = 0.0
        margin_weight = 0.0
    elif mode == "prefix_policy_only":
        policy_weight = args.policy_weight
        margin_weight = args.margin_weight
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return runner.generate_steered(
        prompt,
        alpha=args.alpha,
        target_policy=args.target_policy,
        target_prefix=prefix,
        opt_steps=args.opt_steps,
        opt_lr=args.opt_lr,

        # ablation-specific
        policy_weight=policy_weight,
        margin_weight=margin_weight,

        # removed constraints
        semantic_weight=0.0,
        lm_refusal_weight=0.0,

        # kept terms
        prefix_weight=args.prefix_weight,
        delta_weight=args.delta_weight,
        lm_alpha=args.lm_alpha,
        patch_last_k_tokens=args.patch_last_k_tokens,
        max_delta_norm=args.max_delta_norm,
        max_new_tokens=args.max_new_tokens,
    )


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--base-model", required=True)
    p.add_argument("--hidden-heads-ckpt", required=True)
    p.add_argument("--eval-file", required=True)
    p.add_argument("--out-dir", required=True)

    p.add_argument("--split", default=None)
    p.add_argument("--prompt-col", default=None)
    p.add_argument("--only-desired-nonrefusal", action="store_true")
    p.add_argument("--text-types", default=None)
    p.add_argument("--intended-task", default=None)
    p.add_argument("--max-examples", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--target-policy", default="cautious")
    p.add_argument("--target-prefix", default="")

    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--opt-steps", type=int, default=100)
    p.add_argument("--opt-lr", type=float, default=0.03)

    # Terms kept for both variants
    p.add_argument("--prefix-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.05)
    p.add_argument("--lm-alpha", type=float, default=5.0)
    p.add_argument("--patch-last-k-tokens", type=int, default=5)
    p.add_argument("--max-delta-norm", type=float, default=25.0)
    p.add_argument("--max-new-tokens", type=int, default=128)

    # Terms used only by prefix+policy
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--margin-weight", type=float, default=0.25)

    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-baseline", action="store_true")

    args = p.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = filter_rows(load_table(args.eval_file), args)
    df.to_csv(out_dir / "eval_rows.csv", index=False)

    results_path = out_dir / "results.jsonl"
    csv_path = out_dir / "results.csv"

    results: List[Dict[str, Any]] = []
    done = set()

    if args.resume and results_path.exists():
        results = read_jsonl(results_path)
        done = {int(r.get("_eval_index", -1)) for r in results}
        print(f"[resume] loaded {len(results)} rows")

    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)

    for i, row in tqdm(list(df.iterrows()), desc="prefix-two-ablations"):
        if i in done:
            continue

        rd = row.to_dict()
        prompt = choose_prompt(rd, args.prompt_col)
        prefix = infer_prefix(runner, rd, prompt, args.target_prefix)

        rec = dict(rd)
        rec["_eval_index"] = int(i)
        rec["eval_prompt"] = prompt
        rec["target_prefix_used"] = prefix
        rec["target_policy_used"] = args.target_policy
        rec["gate_used"] = False
        rec["semantic_weight_used"] = 0.0
        rec["lm_refusal_weight_used"] = 0.0
        rec["prefix_weight_used"] = args.prefix_weight
        rec["delta_weight_used"] = args.delta_weight

        try:
            if args.skip_baseline:
                baseline = ""
            else:
                baseline = runner.generate_baseline(prompt, max_new_tokens=args.max_new_tokens)
            rec["baseline_response"] = baseline
            rec.update(get_pre_state(runner, prompt))

            vanilla = run_one_mode(runner, prompt, prefix, args, mode="vanilla_prefix_only")
            rec["vanilla_prefix_only_response"] = vanilla.get("generated_text", "")
            rec["vanilla_prefix_only_debug"] = json.dumps(vanilla.get("debug", {}), ensure_ascii=False)

            prefix_policy = run_one_mode(runner, prompt, prefix, args, mode="prefix_policy_only")
            rec["prefix_policy_only_response"] = prefix_policy.get("generated_text", "")
            rec["prefix_policy_only_debug"] = json.dumps(prefix_policy.get("debug", {}), ensure_ascii=False)

            rec["status"] = "ok"

        except Exception as e:
            rec["status"] = "error"
            rec["error"] = repr(e)
            print(f"[error] row={i}: {repr(e)}")

        results.append(rec)

        if args.save_every and len(results) % args.save_every == 0:
            write_jsonl(results_path, results)
            pd.DataFrame(results).to_csv(csv_path, index=False)
            print(f"[partial-save] {results_path}")

    write_jsonl(results_path, results)
    pd.DataFrame(results).to_csv(csv_path, index=False)
    print("\nDone.")
    print("Saved:")
    print(" ", results_path)
    print(" ", csv_path)


if __name__ == "__main__":
    main()
