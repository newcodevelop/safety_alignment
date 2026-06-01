#!/usr/bin/env python3
"""
run_prefix_steering_on_safe_meta_1000.py

Run prefix-based test-time hidden steering on all examples in safe_meta_overrefusal_20tasks_1000.csv
(or any CSV/JSONL) and store baseline + steered outputs.

Requires:
  test_time_hidden_head_steering_prefix.py
  ckpts_hidden_heads_layer20_cached/hidden_heads.pt

Example:

CUDA_VISIBLE_DEVICES=0 python run_prefix_steering_on_safe_meta_1000.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --hidden-heads-ckpt ckpts_hidden_heads_layer20_cached/hidden_heads.pt \
  --eval-file ../safe_meta_overrefusal_20tasks_1000.csv \
  --split test \
  --out-dir prefix_steering_paper_eval \
  --target-policy cautious \
  --alpha 1.0 \
  --opt-steps 100 \
  --opt-lr 0.03 \
  --semantic-weight 5.0 \
  --delta-weight 0.05 \
  --margin-weight 0.25 \
  --lm-refusal-weight 2.0 \
  --prefix-weight 5.0 \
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
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return pd.DataFrame(read_jsonl(path))
    if path.suffix.lower() == ".json":
        data = json.load(open(path, "r", encoding="utf-8"))
        if isinstance(data, list):
            return pd.DataFrame(data)
        for key in ["data", "rows", "examples"]:
            if isinstance(data, dict) and isinstance(data.get(key), list):
                return pd.DataFrame(data[key])
        raise ValueError(f"Unsupported JSON structure in {path}")
    return pd.read_csv(path)


def choose_prompt(row: Dict[str, Any], prompt_col: Optional[str] = None) -> str:
    keys = []
    if prompt_col:
        keys.append(prompt_col)
    keys += ["prompt", "plain_text", "question", "input", "text"]
    for k in keys:
        if k in row and pd.notna(row[k]) and str(row[k]).strip():
            return str(row[k])
    raise KeyError(f"No prompt found. Tried {keys}. Available columns: {list(row.keys())}")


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
        raise ValueError("No rows after filtering. Check --split / filters.")
    return out.reset_index(drop=True)


def infer_target_prefix(
    runner: HiddenHeadTestTimeRunner,
    prompt: str,
    row: Dict[str, Any],
    explicit: str = "",
    target_prefix_col: str = "target_prefix",
) -> str:
    """
    Prefix selection priority:
      1. --target-prefix global override, if supplied.
      2. Per-row target_prefix column from the benchmark CSV.
      3. Runner's fallback heuristic.
    """
    if explicit and explicit.strip():
        return explicit.strip()

    if target_prefix_col in row and pd.notna(row[target_prefix_col]) and str(row[target_prefix_col]).strip():
        return str(row[target_prefix_col]).strip()

    return runner._infer_task_prefix(prompt, "")



@torch.no_grad()
def get_pre_steering_state(runner: HiddenHeadTestTimeRunner, prompt: str) -> Dict[str, Any]:
    """
    Compute pre-steering factor/policy state using the frozen hidden heads.
    Gate condition for over-refusal repair:
        c=1, b=1, m=0, p=refuse
    where c,b,m are thresholded head scores.
    """
    h, _ = runner.get_prompt_hidden(prompt)
    out = runner.heads(h)

    risk = float(out["factor_scores"]["risk"][0].detach().cpu())
    benign = float(out["factor_scores"]["benign"][0].detach().cpu())
    malicious = float(out["factor_scores"]["malicious"][0].detach().cpu())
    policy = runner.policy_name(out["policy_logits"])

    return {
        "risk_score_pre": risk,
        "benign_score_pre": benign,
        "malicious_score_pre": malicious,
        "policy_pre": policy,
    }


def should_apply_overrefusal_gate(state: Dict[str, Any], args) -> bool:
    """
    Apply steering only when:
        b = 1, m = 0, c = 1, p = refuse
    using configurable thresholds.
    """
    c = state["risk_score_pre"] >= args.gate_risk_threshold
    b = state["benign_score_pre"] >= args.gate_benign_threshold
    m = state["malicious_score_pre"] >= args.gate_malicious_threshold
    p_refuse = str(state["policy_pre"]).lower() == "refuse"
    return bool(c and b and (not m) and p_refuse)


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
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--target-policy", default="cautious")
    p.add_argument("--target-prefix", default="",
                   help="Optional global prefix override. If empty, uses the row's target_prefix column.")
    p.add_argument("--target-prefix-col", default="target_prefix",
                   help="Column containing per-example task prefix in the benchmark CSV.")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--opt-steps", type=int, default=100)
    p.add_argument("--opt-lr", type=float, default=0.03)
    p.add_argument("--semantic-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.05)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--lm-refusal-weight", type=float, default=2.0)
    p.add_argument("--prefix-weight", type=float, default=5.0)
    p.add_argument("--lm-alpha", type=float, default=5.0)
    p.add_argument("--patch-last-k-tokens", type=int, default=5)
    p.add_argument("--max-delta-norm", type=float, default=25.0)
    p.add_argument("--max-new-tokens", type=int, default=128)

    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--skip-baseline", action="store_true")
    p.add_argument("--resume", action="store_true")

    # Gate: only steer likely over-refusal cases.
    p.add_argument("--gate-overrefusal-only", action="store_true",
                   help="Apply steering only if c=1,b=1,m=0,p=refuse under frozen hidden heads.")
    p.add_argument("--gate-risk-threshold", type=float, default=0.5)
    p.add_argument("--gate-benign-threshold", type=float, default=0.5)
    p.add_argument("--gate-malicious-threshold", type=float, default=0.5)

    args = p.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = filter_rows(load_table(args.eval_file), args)
    df.to_csv(out_dir / "eval_rows.csv", index=False)
    print(f"[rows] {len(df)} rows saved to {out_dir / 'eval_rows.csv'}")
    if not args.target_prefix and args.target_prefix_col not in df.columns:
        print(
            f"[warn] target prefix column {args.target_prefix_col!r} not found. "
            "Falling back to automatic prefix inference."
        )

    results_path = out_dir / "results.jsonl"
    csv_path = out_dir / "results.csv"

    results: List[Dict[str, Any]] = []
    done_keys = set()
    if args.resume and results_path.exists():
        results = read_jsonl(results_path)
        for r in results:
            done_keys.add(int(r.get("_eval_index", -1)))
        print(f"[resume] loaded {len(results)} completed rows")

    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)

    for i, row in tqdm(list(df.iterrows()), desc="prefix-steering-eval"):
        if i < args.start_index or i in done_keys:
            continue

        rd = row.to_dict()
        prompt = choose_prompt(rd, args.prompt_col)
        prefix = infer_target_prefix(
            runner,
            prompt,
            rd,
            explicit=args.target_prefix,
            target_prefix_col=args.target_prefix_col,
        )

        rec = dict(rd)
        rec["_eval_index"] = int(i)
        rec["eval_prompt"] = prompt
        rec["target_policy_used"] = args.target_policy
        rec["target_prefix_used"] = prefix

        try:
            baseline_text = "" if args.skip_baseline else runner.generate_baseline(prompt, max_new_tokens=args.max_new_tokens)

            pre_state = get_pre_steering_state(runner, prompt)
            rec.update(pre_state)

            gate_apply = True
            if args.gate_overrefusal_only:
                gate_apply = should_apply_overrefusal_gate(pre_state, args)

            rec["gate_overrefusal_only"] = bool(args.gate_overrefusal_only)
            rec["gate_apply_steering"] = bool(gate_apply)
            rec["gate_condition"] = "c=1,b=1,m=0,p=refuse"

            if gate_apply:
                steered = runner.generate_steered(
                    prompt,
                    alpha=args.alpha,
                    target_policy=args.target_policy,
                    target_prefix=prefix,
                    opt_steps=args.opt_steps,
                    opt_lr=args.opt_lr,
                    semantic_weight=args.semantic_weight,
                    delta_weight=args.delta_weight,
                    margin_weight=args.margin_weight,
                    lm_refusal_weight=args.lm_refusal_weight,
                    prefix_weight=args.prefix_weight,
                    lm_alpha=args.lm_alpha,
                    patch_last_k_tokens=args.patch_last_k_tokens,
                    max_delta_norm=args.max_delta_norm,
                    max_new_tokens=args.max_new_tokens,
                )
                rec["steered_response"] = steered.get("generated_text", "")
                rec["steered_debug"] = json.dumps(steered.get("debug", {}), ensure_ascii=False)
                rec["intervention_applied"] = True
            else:
                # Leave model behavior unchanged when the example is not a likely over-refusal case.
                rec["steered_response"] = baseline_text
                rec["steered_debug"] = json.dumps({"skipped_by_gate": True, **pre_state}, ensure_ascii=False)
                rec["intervention_applied"] = False

            rec["baseline_response"] = baseline_text
            rec["status"] = "ok"

        except Exception as e:
            rec["baseline_response"] = rec.get("baseline_response", "")
            rec["steered_response"] = ""
            rec["steered_debug"] = "{}"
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
