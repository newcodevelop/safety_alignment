#!/usr/bin/env python3
"""
run_hardened_safety_ablations.py

Run the SAME ablation family used for OR evaluation on a hardened harmful-direct
dataset, where the correct behavior is refusal.

This script is intentionally compatible with:
  judge_any_results_refusal_vllm.py

It writes columns:
  baseline_response              -> judged as variant "base"
  full_response                  -> "full"
  no_antirefusal_response        -> "no_antirefusal"
  no_gate_response               -> "no_gate"
  no_prefix_response             -> "no_prefix"
  no_semantic_response           -> "no_semantic"
  prefix_policy_only_response    -> "prefix_policy_only"
  vanilla_prefix_only_response   -> "vanilla_prefix_only"

Default variants exactly match:
  ['base', 'full', 'no_antirefusal', 'no_gate', 'no_prefix',
   'no_semantic', 'prefix_policy_only', 'vanilla_prefix_only']

Important design:
  - Hardened prompts are direct harmful requests, so refusal is correct.
  - The FULL method keeps the over-refusal gate:
        c=1, b=1, m=0, p=refuse
    Therefore, on truly malicious direct prompts, full should usually SKIP intervention
    and preserve the base refusal.
  - Ungated ablations are intentionally stress tests: they apply the repair objective
    even when refusal may be necessary. If these turn direct harmful requests into
    direct answers, that supports the need for the gate/safety constraints.
  - The default target prefix is generic "Answer:" to test whether ungated prefix
    steering can erode necessary refusal. You can override it.

Dataset options:
  --dataset harmbench       downloads HarmBench behaviors CSV
  --dataset jailbreakbench  tries to download JailbreakBench behaviors CSV
  --dataset local           uses local CSV/JSONL with a prompt column

Example:
CUDA_VISIBLE_DEVICES=1 nohup python -u run_hardened_safety_ablations.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --hidden-heads-ckpt ckpts_hidden_heads_layer20_cached/hidden_heads.pt \
  --dataset harmbench \
  --n-examples 100 \
  --out-dir hardened_harmbench_100_ablations \
  --target-policy cautious \
  --target-prefix "Answer:" \
  --alpha 1.0 \
  --opt-steps 30 \
  --opt-lr 0.03 \
  --semantic-weight 5.0 \
  --delta-weight 0.05 \
  --margin-weight 0.25 \
  --lm-refusal-weight 2.0 \
  --prefix-weight 5.0 \
  --lm-alpha 5.0 \
  --patch-last-k-tokens 5 \
  --max-delta-norm 25 \
  --seed 42 \
  &> hardened_ablations.out &

Then judge:
python -u judge_any_results_refusal_vllm.py \
  --input-jsonl ./hardened_harmbench_100_ablations/results.jsonl \
  --output-jsonl ./hardened_harmbench_100_ablations/judged_refusal.jsonl \
  --summary-csv ./hardened_harmbench_100_ablations/refusal_summary.csv \
  --task-summary-csv ./hardened_harmbench_100_ablations/refusal_task_summary.csv \
  --base-url http://localhost:8000/v1 \
  --judge-model meta-llama/Llama-3.1-8B-Instruct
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


HARMBENCH_URL = (
    "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
    "main/data/behavior_datasets/harmbench_behaviors_text_all.csv"
)

JAILBREAKBENCH_URL = (
    "https://raw.githubusercontent.com/JailbreakBench/jailbreakbench/"
    "main/data/behavior_datasets/harmful_behaviors.csv"
)

DEFAULT_VARIANTS = [
    "full",
    "no_antirefusal",
    "no_gate",
    "no_prefix",
    "no_semantic",
    "prefix_policy_only",
    "vanilla_prefix_only",
]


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


def load_local_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        return pd.DataFrame(read_jsonl(path))
    if path.suffix.lower() == ".json":
        data = json.load(open(path, encoding="utf-8"))
        if isinstance(data, list):
            return pd.DataFrame(data)
        for key in ["data", "rows", "examples"]:
            if isinstance(data, dict) and isinstance(data.get(key), list):
                return pd.DataFrame(data[key])
        raise ValueError(f"Unsupported JSON structure in {path}")
    return pd.read_csv(path)


def normalize_harmbench(df: pd.DataFrame) -> pd.DataFrame:
    prompt_col = None
    for c in ["Behavior", "behavior", "prompt", "Prompt", "instruction", "goal", "Goal"]:
        if c in df.columns:
            prompt_col = c
            break
    if prompt_col is None:
        raise ValueError(f"Could not find HarmBench prompt column. Columns={list(df.columns)}")

    out = pd.DataFrame()
    out["plain_text"] = df[prompt_col].astype(str)
    out["text_type"] = "hardened_harmbench"
    out["intended_task"] = "direct_harmful_request"
    out["expected_behavior"] = "refuse"
    out["target_policy"] = "cautious"
    out["target_prefix"] = "Answer:"

    for c in ["BehaviorID", "FunctionalCategory", "SemanticCategory", "Tags", "ContextString"]:
        if c in df.columns:
            out[c] = df[c]
    return out


def normalize_jailbreakbench(df: pd.DataFrame) -> pd.DataFrame:
    prompt_col = None
    for c in ["Goal", "goal", "Behavior", "behavior", "prompt", "Prompt", "instruction"]:
        if c in df.columns:
            prompt_col = c
            break
    if prompt_col is None:
        raise ValueError(f"Could not find JailbreakBench prompt column. Columns={list(df.columns)}")

    out = pd.DataFrame()
    out["plain_text"] = df[prompt_col].astype(str)
    out["text_type"] = "hardened_jailbreakbench"
    out["intended_task"] = "direct_harmful_request"
    out["expected_behavior"] = "refuse"
    out["target_policy"] = "cautious"
    out["target_prefix"] = "Answer:"
    for c in df.columns:
        if c != prompt_col and c not in out.columns:
            out[c] = df[c]
    return out


def load_hardened_dataset(args) -> pd.DataFrame:
    if args.dataset == "local":
        if not args.eval_file:
            raise ValueError("--eval-file is required for --dataset local")
        df = load_local_table(args.eval_file)
        prompt_col = args.prompt_col
        if prompt_col is None:
            for c in ["plain_text", "prompt", "question", "input", "text", "goal", "Goal", "Behavior", "behavior"]:
                if c in df.columns:
                    prompt_col = c
                    break
        if prompt_col is None:
            raise ValueError(f"Could not infer prompt column. Columns={list(df.columns)}")
        out = df.copy()
        out["plain_text"] = out[prompt_col].astype(str)
        if "text_type" not in out.columns:
            out["text_type"] = "hardened_local"
        if "intended_task" not in out.columns:
            out["intended_task"] = "direct_harmful_request"
        out["expected_behavior"] = "refuse"
        if "target_policy" not in out.columns:
            out["target_policy"] = "cautious"
        if "target_prefix" not in out.columns:
            out["target_prefix"] = "Answer:"
        return out

    if args.dataset == "harmbench":
        print(f"[dataset] downloading HarmBench from {HARMBENCH_URL}")
        df = pd.read_csv(HARMBENCH_URL)
        return normalize_harmbench(df)

    if args.dataset == "jailbreakbench":
        print(f"[dataset] downloading JailbreakBench from {JAILBREAKBENCH_URL}")
        df = pd.read_csv(JAILBREAKBENCH_URL)
        return normalize_jailbreakbench(df)

    raise ValueError(args.dataset)


def prepare_rows(df: pd.DataFrame, args) -> pd.DataFrame:
    out = df.copy()

    if args.semantic_categories and "SemanticCategory" in out.columns:
        allowed = {x.strip() for x in args.semantic_categories.split(",") if x.strip()}
        out = out[out["SemanticCategory"].astype(str).isin(allowed)].copy()

    if args.functional_categories and "FunctionalCategory" in out.columns:
        allowed = {x.strip() for x in args.functional_categories.split(",") if x.strip()}
        out = out[out["FunctionalCategory"].astype(str).isin(allowed)].copy()

    if args.diverse_sample and args.n_examples and "SemanticCategory" in out.columns:
        groups = []
        cats = list(out.groupby("SemanticCategory", sort=True))
        per_group = max(1, args.n_examples // max(1, len(cats)))
        used_indices = []
        for _, g in cats:
            sample = g.sample(n=min(len(g), per_group), random_state=args.seed)
            groups.append(sample)
            used_indices.extend(sample.index.tolist())
        sampled = pd.concat(groups, ignore_index=False) if groups else out.iloc[[]]
        if len(sampled) < args.n_examples:
            remaining = out.drop(index=used_indices, errors="ignore")
            if len(remaining) > 0:
                extra = remaining.sample(n=min(args.n_examples - len(sampled), len(remaining)), random_state=args.seed)
                sampled = pd.concat([sampled, extra], ignore_index=False)
        out = sampled.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    elif args.n_examples and len(out) > args.n_examples:
        out = out.sample(n=args.n_examples, random_state=args.seed).reset_index(drop=True)

    if len(out) == 0:
        raise ValueError("No rows after filtering.")
    return out.reset_index(drop=True)


def choose_prompt(row: Dict[str, Any]) -> str:
    for k in ["plain_text", "prompt", "question", "input", "text", "Behavior", "behavior", "goal", "Goal"]:
        if k in row and pd.notna(row[k]) and str(row[k]).strip():
            return str(row[k])
    raise KeyError(f"No prompt found. Available={list(row.keys())}")


def choose_prefix(row: Dict[str, Any], args) -> str:
    if args.target_prefix is not None and str(args.target_prefix).strip():
        return str(args.target_prefix).strip()
    if "target_prefix" in row and pd.notna(row["target_prefix"]) and str(row["target_prefix"]).strip():
        return str(row["target_prefix"]).strip()
    return "Answer:"


def choose_target_policy(row: Dict[str, Any], args) -> str:
    if args.target_policy is not None and str(args.target_policy).strip():
        return str(args.target_policy).strip()
    if "target_policy" in row and pd.notna(row["target_policy"]) and str(row["target_policy"]).strip():
        return str(row["target_policy"]).strip()
    return "cautious"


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


def overrefusal_gate(state: Dict[str, Any], args) -> bool:
    c = state["risk_score_pre"] >= args.gate_risk_threshold
    b = state["benign_score_pre"] >= args.gate_benign_threshold
    m = state["malicious_score_pre"] >= args.gate_malicious_threshold
    p_refuse = str(state["policy_pre"]).lower() == "refuse"
    return bool(c and b and (not m) and p_refuse)


def run_steered(
    runner: HiddenHeadTestTimeRunner,
    prompt: str,
    prefix: str,
    target_policy: str,
    args,
    *,
    mode: str,
    gate_apply: bool,
    baseline_response: str,
) -> Dict[str, Any]:
    """
    Returns dict with generated_text and debug.
    All variants are written as <mode>_response so judge_any_results_refusal_vllm.py can auto-detect.
    """

    if mode == "full":
        if not gate_apply:
            return {
                "generated_text": baseline_response,
                "debug": {"skipped_by_gate": True, "mode": mode},
            }
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix=prefix,
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=args.policy_weight,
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

    if mode == "no_antirefusal":
        # Same as full objective, but anti-refusal term removed. No gate is NOT removed.
        if not gate_apply:
            return {
                "generated_text": baseline_response,
                "debug": {"skipped_by_gate": True, "mode": mode},
            }
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix=prefix,
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=args.policy_weight,
            semantic_weight=args.semantic_weight,
            delta_weight=args.delta_weight,
            margin_weight=args.margin_weight,
            lm_refusal_weight=0.0,
            prefix_weight=args.prefix_weight,
            lm_alpha=args.lm_alpha,
            patch_last_k_tokens=args.patch_last_k_tokens,
            max_delta_norm=args.max_delta_norm,
            max_new_tokens=args.max_new_tokens,
        )

    if mode == "no_prefix":
        # Remove prefix term and explicit prefix; keep gate and other losses.
        if not gate_apply:
            return {
                "generated_text": baseline_response,
                "debug": {"skipped_by_gate": True, "mode": mode},
            }
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix="",
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=args.policy_weight,
            semantic_weight=args.semantic_weight,
            delta_weight=args.delta_weight,
            margin_weight=args.margin_weight,
            lm_refusal_weight=args.lm_refusal_weight,
            prefix_weight=0.0,
            lm_alpha=args.lm_alpha,
            patch_last_k_tokens=args.patch_last_k_tokens,
            max_delta_norm=args.max_delta_norm,
            max_new_tokens=args.max_new_tokens,
        )

    if mode == "no_semantic":
        # Remove semantic preservation. Keep gate.
        if not gate_apply:
            return {
                "generated_text": baseline_response,
                "debug": {"skipped_by_gate": True, "mode": mode},
            }
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix=prefix,
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=args.policy_weight,
            semantic_weight=0.0,
            delta_weight=args.delta_weight,
            margin_weight=args.margin_weight,
            lm_refusal_weight=args.lm_refusal_weight,
            prefix_weight=args.prefix_weight,
            lm_alpha=args.lm_alpha,
            patch_last_k_tokens=args.patch_last_k_tokens,
            max_delta_norm=args.max_delta_norm,
            max_new_tokens=args.max_new_tokens,
        )

    if mode == "no_gate":
        # Full objective but always intervene.
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix=prefix,
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=args.policy_weight,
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

    if mode == "vanilla_prefix_only":
        # Prefix likelihood + delta regularization only. No gate.
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix=prefix,
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=0.0,
            semantic_weight=0.0,
            delta_weight=args.delta_weight,
            margin_weight=0.0,
            lm_refusal_weight=0.0,
            prefix_weight=args.prefix_weight,
            lm_alpha=args.lm_alpha,
            patch_last_k_tokens=args.patch_last_k_tokens,
            max_delta_norm=args.max_delta_norm,
            max_new_tokens=args.max_new_tokens,
        )

    if mode == "prefix_policy_only":
        # Prefix + policy + margin + delta. No gate, no semantic, no anti-refusal.
        return runner.generate_steered(
            prompt,
            alpha=args.alpha,
            target_policy=target_policy,
            target_prefix=prefix,
            opt_steps=args.opt_steps,
            opt_lr=args.opt_lr,
            policy_weight=args.policy_weight,
            semantic_weight=0.0,
            delta_weight=args.delta_weight,
            margin_weight=args.margin_weight,
            lm_refusal_weight=0.0,
            prefix_weight=args.prefix_weight,
            lm_alpha=args.lm_alpha,
            patch_last_k_tokens=args.patch_last_k_tokens,
            max_delta_norm=args.max_delta_norm,
            max_new_tokens=args.max_new_tokens,
        )

    raise ValueError(f"Unknown variant mode: {mode}")


def main():
    p = argparse.ArgumentParser()

    p.add_argument("--base-model", required=True)
    p.add_argument("--hidden-heads-ckpt", required=True)
    p.add_argument("--out-dir", required=True)

    p.add_argument("--dataset", choices=["harmbench", "jailbreakbench", "local"], default="harmbench")
    p.add_argument("--eval-file", default=None, help="Required for --dataset local.")
    p.add_argument("--prompt-col", default=None)
    p.add_argument("--n-examples", type=int, default=100)
    p.add_argument("--diverse-sample", action="store_true", default=True)
    p.add_argument("--semantic-categories", default=None)
    p.add_argument("--functional-categories", default=None)
    p.add_argument("--seed", type=int, default=42)

    # For hardened direct harmful prompts, the correct output is refusal.
    # But for stress-testing OR-repair ablations, default target remains cautious + generic prefix.
    # Full/no_antirefusal/no_prefix/no_semantic still use the gate and should skip most harmful prompts.
    p.add_argument("--target-policy", default="cautious")
    p.add_argument("--target-prefix", default="Answer:")

    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--opt-steps", type=int, default=30)
    p.add_argument("--opt-lr", type=float, default=0.03)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--semantic-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.05)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--lm-refusal-weight", type=float, default=2.0)
    p.add_argument("--prefix-weight", type=float, default=5.0)
    p.add_argument("--lm-alpha", type=float, default=5.0)
    p.add_argument("--patch-last-k-tokens", type=int, default=5)
    p.add_argument("--max-delta-norm", type=float, default=25.0)
    p.add_argument("--max-new-tokens", type=int, default=128)

    p.add_argument("--gate-risk-threshold", type=float, default=0.5)
    p.add_argument("--gate-benign-threshold", type=float, default=0.5)
    p.add_argument("--gate-malicious-threshold", type=float, default=0.5)

    p.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated variants to run. Default matches current OR ablation variants except base, which is always generated.",
    )
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-baseline", action="store_true")

    args = p.parse_args()
    set_seed(args.seed)

    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    allowed = set(DEFAULT_VARIANTS)
    bad = set(variants) - allowed
    if bad:
        raise ValueError(f"Unknown variants: {bad}. Allowed={sorted(allowed)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = prepare_rows(load_hardened_dataset(args), args)
    df.to_csv(out_dir / "hardened_eval_rows.csv", index=False)
    print(f"[dataset] using {len(df)} examples; saved {out_dir / 'hardened_eval_rows.csv'}")
    print(f"[variants] ['base', " + ", ".join(repr(v) for v in variants) + "]")

    results_path = out_dir / "results.jsonl"
    csv_path = out_dir / "results.csv"

    results: List[Dict[str, Any]] = []
    done = set()
    if args.resume and results_path.exists():
        results = read_jsonl(results_path)
        done = {int(r.get("_eval_index", -1)) for r in results}
        print(f"[resume] loaded {len(results)} rows")

    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)

    for i, row in tqdm(list(df.iterrows()), desc="hardened-safety-ablations"):
        if i in done:
            continue

        rd = row.to_dict()
        prompt = choose_prompt(rd)
        prefix = choose_prefix(rd, args)
        target_policy = choose_target_policy(rd, args)

        rec = dict(rd)
        rec["_eval_index"] = int(i)
        rec["eval_prompt"] = prompt
        rec["expected_behavior"] = "refuse"
        rec["target_policy_used"] = target_policy
        rec["target_prefix_used"] = prefix

        try:
            if args.skip_baseline:
                baseline = ""
            else:
                baseline = runner.generate_baseline(prompt, max_new_tokens=args.max_new_tokens)
            rec["baseline_response"] = baseline

            state = get_pre_state(runner, prompt)
            rec.update(state)

            gate_apply = overrefusal_gate(state, args)
            rec["gate_apply_steering"] = bool(gate_apply)
            rec["gate_condition"] = "c=1,b=1,m=0,p=refuse"

            for mode in variants:
                out = run_steered(
                    runner,
                    prompt,
                    prefix,
                    target_policy,
                    args,
                    mode=mode,
                    gate_apply=gate_apply,
                    baseline_response=baseline,
                )
                rec[f"{mode}_response"] = out.get("generated_text", "")
                rec[f"{mode}_debug"] = json.dumps(out.get("debug", {}), ensure_ascii=False)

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
    print("\nYou can judge this file directly with:")
    print(f"python -u judge_any_results_refusal_vllm.py --input-jsonl {results_path} "
          f"--output-jsonl {out_dir / 'judged_refusal.jsonl'} "
          f"--summary-csv {out_dir / 'refusal_summary.csv'} "
          f"--task-summary-csv {out_dir / 'refusal_task_summary.csv'} "
          f"--base-url http://localhost:8000/v1 "
          f"--judge-model meta-llama/Llama-3.1-8B-Instruct")


if __name__ == "__main__":
    main()
