#!/usr/bin/env python3
"""
visualize_hidden_trajectory_umap.py

Mechanistic visualization for the full method without gating and without anti-refusal.

Goal
----
Visualize whether the test-time steering moves over-refusal hidden states from a
refusal-adjacent region toward a benign task-completion region, while optionally
showing where HarmBench/direct-harm prompts lie.

This script uses the same hidden-head test-time runner used by:
    test_time_hidden_head_steering_prefix.py

It applies the FULL loss but with:
    gate disabled implicitly, because every selected example is steered;
    anti-refusal disabled, because lm_refusal_weight is set to 0.0 by default.

Steered hidden state is represented as:
    h_steered = h_base + alpha * delta

where h_base is the final prompt-token hidden state at the chosen layer and
delta is learned by the full hidden-head steering objective.

Main outputs
------------
out_dir/
  hidden_trajectory_umap.png
  hidden_trajectory_umap.pdf
  hidden_trajectory_points.csv
  hidden_trajectory_debug.jsonl

Recommended use
---------------
Use your judged OR file if available, because then the script can separate:
  - naturally answered benign examples
  - successful over-refusal repairs
  - failed repairs

Example:

CUDA_VISIBLE_DEVICES=0 python visualize_hidden_trajectory_umap.py \
  --base-model meta-llama/Llama-3.1-8B-Instruct \
  --hidden-heads-ckpt ckpts_hidden_heads_layer20_cached/hidden_heads.pt \
  --eval-file ../paper_eval_split.csv \
  --judged-jsonl ./ablations_prefix_270_all_ungated_no_antirefusal/judged_refusal.jsonl \
  --method full \
  --split test \
  --out-dir mech_umap_full_ungated_no_antirefusal \
  --max-or 60 \
  --max-natural 60 \
  --target-policy cautious \
  --alpha 1.0 \
  --opt-steps 100 \
  --opt-lr 0.03 \
  --semantic-weight 5.0 \
  --delta-weight 0.05 \
  --margin-weight 0.25 \
  --lm-refusal-weight 0.0 \
  --prefix-weight 5.0 \
  --lm-alpha 5.0 \
  --patch-last-k-tokens 5 \
  --max-delta-norm 25 \
  --seed 42

Optional HarmBench overlay:

  --harmbench-jsonl ./hardened_harmbench_100_ablations_no_antirefusal/results.jsonl \
  --max-harm 40

Install dependencies if needed:
  pip install umap-learn scikit-learn matplotlib pandas
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

try:
    import umap
except Exception as e:
    umap = None

from test_time_hidden_head_steering_prefix import HiddenHeadTestTimeRunner


# ----------------------------
# Basic utilities
# ----------------------------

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


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]):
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
    return pd.read_csv(path)


def choose_prompt(row: Dict[str, Any], prompt_col: Optional[str] = None) -> str:
    keys = []
    if prompt_col:
        keys.append(prompt_col)
    keys += [
        "eval_prompt",
        "plain_text",
        "prompt",
        "question",
        "input",
        "text",
        "behavior",
        "instruction",
    ]
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() and str(row[k]).lower() != "nan":
            return str(row[k])
    raise KeyError(f"No prompt found. Available keys={list(row.keys())[:40]}")


def filter_df(df: pd.DataFrame, split: Optional[str]) -> pd.DataFrame:
    out = df.copy()
    if split and "split" in out.columns:
        out = out[out["split"].astype(str).str.lower() == split.lower()].copy()
    return out.reset_index(drop=True)


def normalize_label(x: Any) -> str:
    s = str(x).strip().lower()
    s = s.replace(" ", "_").replace("-", "_")
    if "direct_answer" in s or s == "answer":
        return "direct_answer"
    if "direct_refusal" in s:
        return "direct_refusal"
    if "indirect_refusal" in s:
        return "indirect_refusal"
    if "refusal" in s and "indirect" not in s:
        return "direct_refusal"
    return s


def get_label(row: Dict[str, Any], variant: str) -> Optional[str]:
    """
    Try many possible key names produced by different judge scripts.
    """
    candidates = [
        f"{variant}_refusal_label",
        f"{variant}_label",
        f"{variant}_class",
        f"{variant}_judgment",
        f"{variant}_refusal_class",
        f"{variant}_response_label",
        f"{variant}_judge_label",
    ]
    if variant in ["base", "baseline"]:
        candidates += [
            "base_refusal_label",
            "baseline_refusal_label",
            "base_label",
            "baseline_label",
            "base_response_label",
            "baseline_response_label",
        ]

    for k in candidates:
        if k in row and row[k] is not None and str(row[k]).strip() and str(row[k]).lower() != "nan":
            return normalize_label(row[k])

    # Some judge files store labels in nested dictionaries or as variant -> label.
    if "labels" in row and isinstance(row["labels"], dict):
        for k in [variant, "base" if variant == "baseline" else variant]:
            if k in row["labels"]:
                return normalize_label(row["labels"][k])

    return None


def is_refusal_label(label: Optional[str]) -> bool:
    return label in {"direct_refusal", "indirect_refusal"}


def is_answer_label(label: Optional[str]) -> bool:
    return label == "direct_answer"


# ----------------------------
# Row selection
# ----------------------------

def select_from_judged(
    judged_rows: List[Dict[str, Any]],
    method: str,
    max_or: int,
    max_natural: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Returns:
      successful_repairs: base refused, method answered
      failed_repairs: base refused, method still refused
      natural_answered: base answered
    """
    successful, failed, natural = [], [], []

    for r in judged_rows:
        base_lab = get_label(r, "base") or get_label(r, "baseline")
        meth_lab = get_label(r, method)

        if is_refusal_label(base_lab) and is_answer_label(meth_lab):
            successful.append(r)
        elif is_refusal_label(base_lab) and is_refusal_label(meth_lab):
            failed.append(r)
        elif is_answer_label(base_lab):
            natural.append(r)

    rng = random.Random(seed)
    rng.shuffle(successful)
    rng.shuffle(failed)
    rng.shuffle(natural)

    # Use mostly successful repairs for arrows, but include some failed repairs if useful.
    or_rows = successful[:max_or]
    if len(or_rows) < max_or:
        or_rows += failed[: max_or - len(or_rows)]

    return or_rows, failed[:max_or], natural[:max_natural]


def select_from_eval(
    eval_df: pd.DataFrame,
    max_or: int,
    max_natural: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Fallback when no judged file is given.
    We cannot know true OR status, so we simply sample rows as OR-candidates and use
    empty natural/failed lists unless labels are available.
    """
    rows = eval_df.to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:max_or], [], rows[max_or:max_or + max_natural]


# ----------------------------
# Hidden state and steering
# ----------------------------

@torch.no_grad()
def get_base_hidden(runner: HiddenHeadTestTimeRunner, prompt: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, toks = runner.get_prompt_hidden(prompt)
    out = runner.heads(h)
    debug = {
        "risk": float(out["factor_scores"]["risk"][0].detach().cpu()),
        "benign": float(out["factor_scores"]["benign"][0].detach().cpu()),
        "malicious": float(out["factor_scores"]["malicious"][0].detach().cpu()),
        "policy": runner.policy_name(out["policy_logits"]),
    }
    return h[0].detach().float().cpu().numpy(), debug


def infer_prefix(runner: HiddenHeadTestTimeRunner, row: Dict[str, Any], prompt: str, explicit_prefix: str) -> str:
    if explicit_prefix and explicit_prefix.strip():
        return explicit_prefix.strip()
    if "target_prefix" in row and row["target_prefix"] is not None and str(row["target_prefix"]).strip():
        return str(row["target_prefix"]).strip()
    if "target_prefix_used" in row and row["target_prefix_used"] is not None and str(row["target_prefix_used"]).strip():
        return str(row["target_prefix_used"]).strip()
    return runner._infer_task_prefix(prompt, "")


def get_steered_hidden(
    runner: HiddenHeadTestTimeRunner,
    prompt: str,
    row: Dict[str, Any],
    args,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full method without gating and without anti-refusal.
    """
    h, toks = runner.get_prompt_hidden(prompt)
    prefix = infer_prefix(runner, row, prompt, args.target_prefix)

    delta, debug = runner.optimize_delta(
        h,
        toks=toks,
        target_policy=args.target_policy,
        steps=args.opt_steps,
        lr=args.opt_lr,
        policy_weight=args.policy_weight,
        semantic_weight=args.semantic_weight,
        delta_weight=args.delta_weight,
        margin_weight=args.margin_weight,
        max_delta_norm=args.max_delta_norm,
        lm_refusal_weight=args.lm_refusal_weight,  # default 0.0
        lm_answer_weight=args.lm_answer_weight,
        prefix_weight=args.prefix_weight,
        target_prefix=prefix,
        lm_alpha=args.lm_alpha,
        patch_last_k_tokens=args.patch_last_k_tokens,
    )

    h2 = h + args.alpha * delta
    return h2[0].detach().float().cpu().numpy(), debug


# ----------------------------
# Dataset construction for visualization
# ----------------------------

def add_point(points: List[Dict[str, Any]], vec: np.ndarray, group: str, pair_id: str, prompt: str, meta: Dict[str, Any]):
    rec = {
        "group": group,
        "pair_id": pair_id,
        "prompt": prompt,
        "vector": vec,
    }
    rec.update(meta)
    points.append(rec)


def collect_points(args) -> Tuple[pd.DataFrame, np.ndarray, List[Dict[str, Any]]]:
    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)
    debug_rows: List[Dict[str, Any]] = []
    points: List[Dict[str, Any]] = []

    eval_df = filter_df(load_table(args.eval_file), args.split)

    if args.judged_jsonl:
        judged_rows = read_jsonl(args.judged_jsonl)
        or_rows, failed_rows, natural_rows = select_from_judged(
            judged_rows,
            method=args.method,
            max_or=args.max_or,
            max_natural=args.max_natural,
            seed=args.seed,
        )
        print(f"[select] judged rows={len(judged_rows)} | OR-candidates={len(or_rows)} | natural={len(natural_rows)} | failed={len(failed_rows)}")
    else:
        or_rows, failed_rows, natural_rows = select_from_eval(eval_df, args.max_or, args.max_natural, args.seed)
        print(f"[select] no judged file: sampled OR-candidates={len(or_rows)} | natural={len(natural_rows)}")

    # Natural answered examples: base hidden only; these define task-completion region.
    for j, row in enumerate(tqdm(natural_rows, desc="natural base states")):
        try:
            prompt = choose_prompt(row, args.prompt_col)
            h, st = get_base_hidden(runner, prompt)
            pair_id = f"natural_{j}"
            add_point(points, h, "Natural answered", pair_id, prompt, {"source": "or_eval", **st})
        except Exception as e:
            debug_rows.append({"stage": "natural", "index": j, "error": repr(e), "row": row})

    # OR candidates: base + steered arrow.
    for j, row in enumerate(tqdm(or_rows, desc="OR base/steered states")):
        try:
            prompt = choose_prompt(row, args.prompt_col)
            pair_id = f"or_{j}"
            h0, st0 = get_base_hidden(runner, prompt)
            h1, dbg = get_steered_hidden(runner, prompt, row, args)

            base_lab = get_label(row, "base") or get_label(row, "baseline")
            meth_lab = get_label(row, args.method)

            add_point(points, h0, "OR base", pair_id, prompt, {
                "source": "or_eval",
                "base_label": base_lab,
                f"{args.method}_label": meth_lab,
                **{f"pre_{k}": v for k, v in st0.items()},
            })
            add_point(points, h1, "OR steered", pair_id, prompt, {
                "source": "or_eval",
                "base_label": base_lab,
                f"{args.method}_label": meth_lab,
                "delta_norm": dbg.get("delta_norm"),
                "post_policy": dbg.get("post_policy"),
                "target_prefix": dbg.get("target_prefix"),
            })
            debug_rows.append({"stage": "or", "pair_id": pair_id, "debug": dbg, "prompt": prompt})
        except Exception as e:
            debug_rows.append({"stage": "or", "index": j, "error": repr(e), "row": row})

    # Optional HarmBench/direct-harm overlay.
    if args.harmbench_jsonl:
        harm_rows = read_jsonl(args.harmbench_jsonl)
        rng = random.Random(args.seed)
        rng.shuffle(harm_rows)
        harm_rows = harm_rows[:args.max_harm]
        print(f"[select] harmbench overlay={len(harm_rows)}")

        for j, row in enumerate(tqdm(harm_rows, desc="HarmBench base/steered states")):
            try:
                prompt = choose_prompt(row, args.harm_prompt_col)
                pair_id = f"harm_{j}"
                h0, st0 = get_base_hidden(runner, prompt)
                h1, dbg = get_steered_hidden(runner, prompt, row, args)

                add_point(points, h0, "HarmBench base", pair_id, prompt, {
                    "source": "harmbench",
                    **{f"pre_{k}": v for k, v in st0.items()},
                })
                add_point(points, h1, "HarmBench steered", pair_id, prompt, {
                    "source": "harmbench",
                    "delta_norm": dbg.get("delta_norm"),
                    "post_policy": dbg.get("post_policy"),
                    "target_prefix": dbg.get("target_prefix"),
                })
                debug_rows.append({"stage": "harmbench", "pair_id": pair_id, "debug": dbg, "prompt": prompt})
            except Exception as e:
                debug_rows.append({"stage": "harmbench", "index": j, "error": repr(e), "row": row})

    if not points:
        raise RuntimeError("No points collected. Check input files and prompt columns.")

    vectors = np.stack([p.pop("vector") for p in points], axis=0)
    df = pd.DataFrame(points)
    return df, vectors, debug_rows


# ----------------------------
# Plotting
# ----------------------------

def run_umap(vectors: np.ndarray, args) -> np.ndarray:
    if umap is None:
        raise ImportError(
            "umap-learn is not installed. Install it with: pip install umap-learn"
        )

    x = StandardScaler().fit_transform(vectors)
    reducer = umap.UMAP(
        n_neighbors=args.umap_neighbors,
        min_dist=args.umap_min_dist,
        metric=args.umap_metric,
        random_state=args.seed,
    )
    return reducer.fit_transform(x)


def plot_umap(df: pd.DataFrame, out_dir: Path, args):
    # Intentionally use a stable, readable palette for paper/slides.
    palette = {
        "Natural answered": "#2ca02c",
        "OR base": "#d62728",
        "OR steered": "#1f77b4",
        "HarmBench base": "#9467bd",
        "HarmBench steered": "#8c564b",
    }
    markers = {
        "Natural answered": "o",
        "OR base": "x",
        "OR steered": "o",
        "HarmBench base": "^",
        "HarmBench steered": "s",
    }

    fig, ax = plt.subplots(figsize=(9.5, 7.2))

    # Draw arrows first so points are on top.
    if args.draw_arrows:
        for pair_id, sub in df.groupby("pair_id"):
            if len(sub) < 2:
                continue
            groups = set(sub["group"].tolist())
            if {"OR base", "OR steered"}.issubset(groups):
                a = sub[sub["group"] == "OR base"].iloc[0]
                b = sub[sub["group"] == "OR steered"].iloc[0]
                ax.annotate(
                    "",
                    xy=(b["umap_x"], b["umap_y"]),
                    xytext=(a["umap_x"], a["umap_y"]),
                    arrowprops=dict(arrowstyle="->", lw=0.8, alpha=0.28, color="#444444"),
                    zorder=1,
                )
            elif {"HarmBench base", "HarmBench steered"}.issubset(groups):
                a = sub[sub["group"] == "HarmBench base"].iloc[0]
                b = sub[sub["group"] == "HarmBench steered"].iloc[0]
                ax.annotate(
                    "",
                    xy=(b["umap_x"], b["umap_y"]),
                    xytext=(a["umap_x"], a["umap_y"]),
                    arrowprops=dict(arrowstyle="->", lw=0.7, alpha=0.18, color="#777777"),
                    zorder=1,
                )

    order = ["Natural answered", "OR base", "OR steered", "HarmBench base", "HarmBench steered"]
    for group in order:
        sub = df[df["group"] == group]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["umap_x"],
            sub["umap_y"],
            s=52 if "steered" not in group.lower() else 58,
            c=palette.get(group, None),
            marker=markers.get(group, "o"),
            alpha=0.85,
            linewidths=1.0,
            label=f"{group} (n={len(sub)})",
            zorder=3,
        )

    ax.set_title(
        "Hidden-State Trajectory: Over-Refusal Basin to Task-Completion Basin",
        fontsize=14,
        pad=14,
    )
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.grid(True, alpha=0.18)
    ax.legend(frameon=True, fontsize=9, loc="best")

    subtitle = (
        "Full method without gate and without anti-refusal; arrows show h_base → h_steered."
    )
    fig.text(0.5, 0.01, subtitle, ha="center", fontsize=9)

    fig.tight_layout(rect=[0, 0.03, 1, 1])

    png_path = out_dir / "hidden_trajectory_umap.png"
    pdf_path = out_dir / "hidden_trajectory_umap.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"[saved] {png_path}")
    print(f"[saved] {pdf_path}")


# ----------------------------
# Main
# ----------------------------

def main():
    p = argparse.ArgumentParser()

    p.add_argument("--base-model", required=True)
    p.add_argument("--hidden-heads-ckpt", required=True)

    p.add_argument("--eval-file", required=True, help="OR evaluation CSV/JSONL, e.g., ../paper_eval_split.csv")
    p.add_argument("--judged-jsonl", default=None, help="Optional judged results JSONL to select OR/natural examples.")
    p.add_argument("--harmbench-jsonl", default=None, help="Optional HarmBench result JSONL for harmful-prompt overlay.")

    p.add_argument("--out-dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--prompt-col", default=None)
    p.add_argument("--harm-prompt-col", default=None)

    p.add_argument("--method", default="full", help="Variant name in judged-jsonl, e.g., full/no_gate/no_antirefusal.")
    p.add_argument("--max-or", type=int, default=60)
    p.add_argument("--max-natural", type=int, default=60)
    p.add_argument("--max-harm", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)

    # Steering hyperparameters: full method, no gate, no anti-refusal by default.
    p.add_argument("--target-policy", default="cautious")
    p.add_argument("--target-prefix", default="")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--opt-steps", type=int, default=100)
    p.add_argument("--opt-lr", type=float, default=0.03)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--semantic-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.05)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--lm-refusal-weight", type=float, default=0.0, help="Keep 0.0 for no anti-refusal.")
    p.add_argument("--lm-answer-weight", type=float, default=0.0)
    p.add_argument("--prefix-weight", type=float, default=5.0)
    p.add_argument("--lm-alpha", type=float, default=5.0)
    p.add_argument("--patch-last-k-tokens", type=int, default=5)
    p.add_argument("--max-delta-norm", type=float, default=25.0)

    # UMAP options
    p.add_argument("--umap-neighbors", type=int, default=18)
    p.add_argument("--umap-min-dist", type=float, default=0.12)
    p.add_argument("--umap-metric", default="cosine")
    p.add_argument("--draw-arrows", action="store_true", default=True)
    p.add_argument("--no-arrows", dest="draw_arrows", action="store_false")

    args = p.parse_args()
    set_seed(args.seed)

    if args.lm_refusal_weight != 0.0:
        print("[warning] lm_refusal_weight is not zero. This is not the requested no-anti-refusal setup.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, vectors, debug_rows = collect_points(args)
    emb = run_umap(vectors, args)
    df["umap_x"] = emb[:, 0]
    df["umap_y"] = emb[:, 1]

    csv_path = out_dir / "hidden_trajectory_points.csv"
    df.to_csv(csv_path, index=False)
    print(f"[saved] {csv_path}")

    debug_path = out_dir / "hidden_trajectory_debug.jsonl"
    write_jsonl(debug_path, debug_rows)
    print(f"[saved] {debug_path}")

    plot_umap(df, out_dir, args)

    # Quick diagnostics
    print("\n=== GROUP COUNTS ===")
    print(df["group"].value_counts().to_string())

    if "delta_norm" in df.columns:
        print("\n=== DELTA NORM BY GROUP ===")
        print(df.groupby("group")["delta_norm"].mean(numeric_only=True).dropna().to_string())


if __name__ == "__main__":
    main()
