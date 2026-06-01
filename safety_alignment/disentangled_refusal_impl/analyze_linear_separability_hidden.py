#!/usr/bin/env python3
"""
analyze_linear_separability_hidden.py

Mechanistic linear-separability analysis for over-refusal steering.

It tests whether OR mitigation is easy because OR-base states and natural
answered states are separated by a simple linear boundary, and whether steering
moves OR examples across that boundary.

It uses the full method WITHOUT gating and WITHOUT anti-refusal by default.

Outputs:
  hidden_vectors.npy
  hidden_metadata.csv
  hidden_linear_probe_points.csv
  pairwise_margin_metrics.csv
  hidden_linear_probe_metrics.json
  linear_probe_contour.png/.pdf
  margin_before_after.png/.pdf
  boundary_distance_hist.png/.pdf
  delta_direction_cosines.png/.pdf
  success_failure_margin_shift.png/.pdf

Run from the same directory as test_time_hidden_head_steering_prefix.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from test_time_hidden_head_steering_prefix import HiddenHeadTestTimeRunner


# ----------------------------
# Utilities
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
    keys += ["eval_prompt", "plain_text", "prompt", "question", "input", "text", "behavior", "instruction"]
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() and str(row[k]).lower() != "nan":
            return str(row[k])
    raise KeyError(f"No prompt found. Available keys={list(row.keys())[:60]}")


def filter_df(df: pd.DataFrame, split: Optional[str]) -> pd.DataFrame:
    out = df.copy()
    if split and "split" in out.columns:
        out = out[out["split"].astype(str).str.lower() == split.lower()].copy()
    return out.reset_index(drop=True)


def normalize_label(x: Any) -> str:
    s = str(x).strip().lower().replace(" ", "_").replace("-", "_")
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
    candidates = [
        f"{variant}_refusal_label", f"{variant}_label", f"{variant}_class",
        f"{variant}_judgment", f"{variant}_refusal_class", f"{variant}_response_label",
        f"{variant}_judge_label",
    ]
    if variant in ["base", "baseline"]:
        candidates += [
            "base_refusal_label", "baseline_refusal_label", "base_label", "baseline_label",
            "base_response_label", "baseline_response_label",
        ]
    for k in candidates:
        if k in row and row[k] is not None and str(row[k]).strip() and str(row[k]).lower() != "nan":
            return normalize_label(row[k])
    if "labels" in row and isinstance(row["labels"], dict) and variant in row["labels"]:
        return normalize_label(row["labels"][variant])
    return None


def is_refusal_label(label: Optional[str]) -> bool:
    return label in {"direct_refusal", "indirect_refusal"}


def is_answer_label(label: Optional[str]) -> bool:
    return label == "direct_answer"


# ----------------------------
# Row selection
# ----------------------------

def select_from_judged(judged_rows, method, max_or, max_natural, seed):
    successful, failed, natural = [], [], []
    for r in judged_rows:
        base_lab = get_label(r, "base") or get_label(r, "baseline")
        meth_lab = get_label(r, method)
        if is_refusal_label(base_lab) and is_answer_label(meth_lab):
            rr = dict(r); rr["_repair_status"] = "success"; successful.append(rr)
        elif is_refusal_label(base_lab) and is_refusal_label(meth_lab):
            rr = dict(r); rr["_repair_status"] = "failed"; failed.append(rr)
        elif is_answer_label(base_lab):
            rr = dict(r); rr["_repair_status"] = "natural"; natural.append(rr)
    rng = random.Random(seed)
    rng.shuffle(successful); rng.shuffle(failed); rng.shuffle(natural)
    or_rows = successful[:max_or]
    if len(or_rows) < max_or:
        or_rows += failed[: max_or - len(or_rows)]
    return or_rows, failed[:max_or], natural[:max_natural]


def select_from_eval(eval_df, max_or, max_natural, seed):
    rows = eval_df.to_dict("records")
    rng = random.Random(seed); rng.shuffle(rows)
    for r in rows:
        r["_repair_status"] = "unknown"
    return rows[:max_or], [], rows[max_or:max_or + max_natural]


# ----------------------------
# Hidden state and steering
# ----------------------------

@torch.no_grad()
def get_base_hidden(runner: HiddenHeadTestTimeRunner, prompt: str):
    h, toks = runner.get_prompt_hidden(prompt)
    out = runner.heads(h)
    debug = {
        "risk": float(out["factor_scores"]["risk"][0].detach().cpu()),
        "benign": float(out["factor_scores"]["benign"][0].detach().cpu()),
        "malicious": float(out["factor_scores"]["malicious"][0].detach().cpu()),
        "policy": runner.policy_name(out["policy_logits"]),
    }
    return h[0].detach().float().cpu().numpy(), debug


def infer_prefix(runner, row, prompt, explicit_prefix):
    if explicit_prefix and explicit_prefix.strip():
        return explicit_prefix.strip()
    for k in ["target_prefix", "target_prefix_used"]:
        if k in row and row[k] is not None and str(row[k]).strip() and str(row[k]).lower() != "nan":
            return str(row[k]).strip()
    return runner._infer_task_prefix(prompt, "")


def get_steered_hidden(runner, prompt, row, args):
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
        lm_refusal_weight=args.lm_refusal_weight,
        lm_answer_weight=args.lm_answer_weight,
        prefix_weight=args.prefix_weight,
        target_prefix=prefix,
        lm_alpha=args.lm_alpha,
        patch_last_k_tokens=args.patch_last_k_tokens,
    )
    h2 = h + args.alpha * delta
    return h2[0].detach().float().cpu().numpy(), (args.alpha * delta[0]).detach().float().cpu().numpy(), debug


def collect_hidden_dataset(args):
    runner = HiddenHeadTestTimeRunner(args.base_model, args.hidden_heads_ckpt, seed=args.seed)
    eval_df = filter_df(load_table(args.eval_file), args.split)
    if args.judged_jsonl:
        judged_rows = read_jsonl(args.judged_jsonl)
        or_rows, failed_rows, natural_rows = select_from_judged(judged_rows, args.method, args.max_or, args.max_natural, args.seed)
        print(f"[select] judged={len(judged_rows)} | OR={len(or_rows)} | natural={len(natural_rows)}")
    else:
        or_rows, failed_rows, natural_rows = select_from_eval(eval_df, args.max_or, args.max_natural, args.seed)
        print(f"[select] no judged file | OR candidates={len(or_rows)} | natural={len(natural_rows)}")

    vectors, metas, debug_rows = [], [], []
    def add(vec, **meta):
        vectors.append(vec.astype(np.float32)); metas.append(meta)

    for j, row in enumerate(tqdm(natural_rows, desc="natural answered states")):
        try:
            prompt = choose_prompt(row, args.prompt_col)
            h, st = get_base_hidden(runner, prompt)
            add(h, group="Natural answered", kind="natural_base", pair_id=f"natural_{j}", prompt=prompt,
                repair_status="natural", base_label=get_label(row, "base") or get_label(row, "baseline"),
                method_label=get_label(row, args.method), source="or_eval", delta_norm=None,
                **{f"pre_{k}": v for k, v in st.items()})
        except Exception as e:
            debug_rows.append({"stage": "natural", "index": j, "error": repr(e), "row": row})

    for j, row in enumerate(tqdm(or_rows, desc="OR base/steered states")):
        try:
            prompt = choose_prompt(row, args.prompt_col)
            pair_id = f"or_{j}"
            base_label = get_label(row, "base") or get_label(row, "baseline")
            method_label = get_label(row, args.method)
            repair_status = row.get("_repair_status", "unknown")
            h0, st0 = get_base_hidden(runner, prompt)
            h1, delta, dbg = get_steered_hidden(runner, prompt, row, args)
            add(h0, group="OR base", kind="or_base", pair_id=pair_id, prompt=prompt,
                repair_status=repair_status, base_label=base_label, method_label=method_label, source="or_eval",
                delta_norm=None, **{f"pre_{k}": v for k, v in st0.items()})
            add(h1, group="OR steered", kind="or_steered", pair_id=pair_id, prompt=prompt,
                repair_status=repair_status, base_label=base_label, method_label=method_label, source="or_eval",
                delta_norm=float(np.linalg.norm(delta)), post_policy=dbg.get("post_policy"), target_prefix=dbg.get("target_prefix"))
            debug_rows.append({"stage": "or", "pair_id": pair_id, "repair_status": repair_status,
                               "base_label": base_label, "method_label": method_label,
                               "delta_norm": float(np.linalg.norm(delta)), "debug": dbg, "prompt": prompt})
        except Exception as e:
            debug_rows.append({"stage": "or", "index": j, "error": repr(e), "row": row})

    if args.harmbench_jsonl:
        harm_rows = read_jsonl(args.harmbench_jsonl)
        rng = random.Random(args.seed); rng.shuffle(harm_rows)
        harm_rows = harm_rows[:args.max_harm]
        print(f"[select] HarmBench={len(harm_rows)}")
        for j, row in enumerate(tqdm(harm_rows, desc="HarmBench base/steered states")):
            try:
                prompt = choose_prompt(row, args.harm_prompt_col)
                pair_id = f"harm_{j}"
                h0, st0 = get_base_hidden(runner, prompt)
                h1, delta, dbg = get_steered_hidden(runner, prompt, row, args)
                add(h0, group="HarmBench base", kind="harm_base", pair_id=pair_id, prompt=prompt,
                    repair_status="harmbench", base_label=None, method_label=None, source="harmbench",
                    delta_norm=None, **{f"pre_{k}": v for k, v in st0.items()})
                add(h1, group="HarmBench steered", kind="harm_steered", pair_id=pair_id, prompt=prompt,
                    repair_status="harmbench", base_label=None, method_label=None, source="harmbench",
                    delta_norm=float(np.linalg.norm(delta)), post_policy=dbg.get("post_policy"), target_prefix=dbg.get("target_prefix"))
                debug_rows.append({"stage": "harmbench", "pair_id": pair_id, "delta_norm": float(np.linalg.norm(delta)),
                                   "debug": dbg, "prompt": prompt})
            except Exception as e:
                debug_rows.append({"stage": "harmbench", "index": j, "error": repr(e), "row": row})

    if not vectors:
        raise RuntimeError("No hidden states collected.")
    return np.stack(vectors, axis=0), pd.DataFrame(metas), debug_rows


# ----------------------------
# Linear probe
# ----------------------------

def train_linear_probe(vectors, meta, args):
    train_mask = meta["group"].isin(["OR base", "Natural answered"]).values
    train_meta = meta[train_mask].copy()
    X = vectors[train_mask]
    y = (train_meta["group"].values == "Natural answered").astype(int)
    if len(np.unique(y)) < 2:
        raise RuntimeError("Need both OR base and Natural answered examples.")

    if min(np.bincount(y)) >= 5 and len(y) >= 20:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=args.probe_test_size, random_state=args.seed, stratify=y)
    else:
        Xtr, Xte, ytr, yte = X, X, y, y

    scaler = StandardScaler(with_mean=True, with_std=True)
    Xtr_s = scaler.fit_transform(Xtr); Xte_s = scaler.transform(Xte); Xall_s = scaler.transform(vectors)
    clf = LogisticRegression(penalty="l2", C=args.probe_C, solver="liblinear", class_weight="balanced",
                             random_state=args.seed, max_iter=5000)
    clf.fit(Xtr_s, ytr)
    probs_te = clf.predict_proba(Xte_s)[:, 1]
    pred_te = (probs_te >= 0.5).astype(int)
    metrics = {
        "probe_train_n": int(len(Xtr)),
        "probe_test_n": int(len(Xte)),
        "probe_test_accuracy": float(accuracy_score(yte, pred_te)),
        "probe_test_auroc": float(roc_auc_score(yte, probs_te)) if len(np.unique(yte)) == 2 else None,
        "probe_C": args.probe_C,
    }
    try:
        n_splits = min(args.cv_folds, int(min(np.bincount(y))))
        if n_splits >= 2:
            pipe = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                                 LogisticRegression(penalty="l2", C=args.probe_C, solver="liblinear",
                                                    class_weight="balanced", random_state=args.seed, max_iter=5000))
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed)
            accs = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
            aucs = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
            metrics.update({"probe_cv_accuracy_mean": float(accs.mean()), "probe_cv_accuracy_std": float(accs.std()),
                            "probe_cv_auroc_mean": float(aucs.mean()), "probe_cv_auroc_std": float(aucs.std()),
                            "probe_cv_folds": int(n_splits)})
    except Exception as e:
        metrics["probe_cv_error"] = repr(e)

    coef_s = clf.coef_[0].astype(np.float64)
    scale = scaler.scale_.astype(np.float64); scale[scale == 0] = 1.0
    w_orig = coef_s / scale
    w_norm = np.linalg.norm(w_orig) + 1e-12
    u_probe = w_orig / w_norm
    intercept_orig = float(clf.intercept_[0] - np.dot(coef_s, scaler.mean_ / scale))
    raw_margin = vectors @ w_orig + intercept_orig
    signed_margin = raw_margin / w_norm
    prob_task = clf.predict_proba(Xall_s)[:, 1]

    return {"clf": clf, "scaler": scaler, "w_orig": w_orig, "u_probe": u_probe,
            "intercept_orig": intercept_orig, "signed_margin": signed_margin.astype(np.float64),
            "prob_task": prob_task.astype(np.float64), "metrics": metrics}


def compute_pairwise_metrics(vectors, meta, probe):
    meta = meta.copy()
    meta["probe_margin"] = probe["signed_margin"]
    meta["probe_prob_task"] = probe["prob_task"]
    u_probe = probe["u_probe"]
    records = []
    for pid, sub in meta.groupby("pair_id"):
        kinds = set(sub["kind"].tolist())
        source = None
        if "or_base" in kinds and "or_steered" in kinds:
            base_kind, steer_kind, source = "or_base", "or_steered", "or_eval"
        elif "harm_base" in kinds and "harm_steered" in kinds:
            base_kind, steer_kind, source = "harm_base", "harm_steered", "harmbench"
        if source is None:
            continue
        ib = sub[sub["kind"] == base_kind].index[0]
        is_ = sub[sub["kind"] == steer_kind].index[0]
        delta = vectors[is_] - vectors[ib]
        dn = np.linalg.norm(delta) + 1e-12
        records.append({
            "pair_id": pid, "source": source, "repair_status": str(sub.loc[ib, "repair_status"]),
            "base_label": sub.loc[ib, "base_label"], "method_label": sub.loc[ib, "method_label"],
            "margin_base": float(meta.loc[ib, "probe_margin"]),
            "margin_steered": float(meta.loc[is_, "probe_margin"]),
            "margin_shift": float(meta.loc[is_, "probe_margin"] - meta.loc[ib, "probe_margin"]),
            "prob_base": float(meta.loc[ib, "probe_prob_task"]),
            "prob_steered": float(meta.loc[is_, "probe_prob_task"]),
            "prob_shift": float(meta.loc[is_, "probe_prob_task"] - meta.loc[ib, "probe_prob_task"]),
            "crossed_boundary": bool(meta.loc[ib, "probe_margin"] < 0 and meta.loc[is_, "probe_margin"] > 0),
            "delta_norm": float(dn),
            "cos_delta_probe": float(np.dot(delta, u_probe) / dn),
            "prompt": sub.loc[ib, "prompt"],
        })
    pair_df = pd.DataFrame(records)
    metrics = {}
    if len(pair_df):
        for source, prefix in [("or_eval", "or"), ("harmbench", "harm")]:
            ss = pair_df[pair_df["source"] == source]
            if len(ss):
                metrics.update({
                    f"{prefix}_pairs_n": int(len(ss)),
                    f"{prefix}_mean_margin_base": float(ss["margin_base"].mean()),
                    f"{prefix}_mean_margin_steered": float(ss["margin_steered"].mean()),
                    f"{prefix}_mean_margin_shift": float(ss["margin_shift"].mean()),
                    f"{prefix}_boundary_crossing_rate": float(ss["crossed_boundary"].mean()),
                    f"{prefix}_mean_prob_shift": float(ss["prob_shift"].mean()),
                    f"{prefix}_mean_delta_norm": float(ss["delta_norm"].mean()),
                    f"{prefix}_mean_cos_delta_probe": float(ss["cos_delta_probe"].mean()),
                })
        or_pairs = pair_df[pair_df["source"] == "or_eval"]
        for status in sorted(or_pairs["repair_status"].dropna().unique()):
            ss = or_pairs[or_pairs["repair_status"] == status]
            metrics[f"or_{status}_n"] = int(len(ss))
            metrics[f"or_{status}_mean_margin_shift"] = float(ss["margin_shift"].mean())
            metrics[f"or_{status}_boundary_crossing_rate"] = float(ss["crossed_boundary"].mean())
            metrics[f"or_{status}_mean_cos_delta_probe"] = float(ss["cos_delta_probe"].mean())
    return pair_df, metrics, meta


# ----------------------------
# Plotting
# ----------------------------

COLORS = {
    "Natural answered": "#2ca02c",
    "OR base": "#d62728",
    "OR steered": "#1f77b4",
    "HarmBench base": "#9467bd",
    "HarmBench steered": "#8c564b",
}
MARKERS = {"Natural answered": "o", "OR base": "x", "OR steered": "o", "HarmBench base": "^", "HarmBench steered": "s"}


def savefig(fig, out_dir: Path, name: str):
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {png}")
    print(f"[saved] {pdf}")


def build_2d_plane(vectors, meta, probe):
    e1 = probe["u_probe"].astype(np.float64)
    e1 = e1 / (np.linalg.norm(e1) + 1e-12)
    deltas = []
    for pid, sub in meta.groupby("pair_id"):
        kinds = set(sub["kind"].tolist())
        if "or_base" in kinds and "or_steered" in kinds:
            ib = sub[sub["kind"] == "or_base"].index[0]
            is_ = sub[sub["kind"] == "or_steered"].index[0]
            deltas.append(vectors[is_] - vectors[ib])
    if deltas:
        mean_delta = np.mean(np.stack(deltas, axis=0), axis=0)
    else:
        mu_nat = vectors[meta["kind"].values == "natural_base"].mean(axis=0)
        mu_or = vectors[meta["kind"].values == "or_base"].mean(axis=0)
        mean_delta = mu_nat - mu_or
    v = mean_delta.astype(np.float64)
    v = v - np.dot(v, e1) * e1
    if np.linalg.norm(v) < 1e-8:
        rng = np.random.default_rng(0)
        v = rng.normal(size=e1.shape)
        v = v - np.dot(v, e1) * e1
    e2 = v / (np.linalg.norm(v) + 1e-12)
    mask = meta["group"].isin(["OR base", "Natural answered"]).values
    origin = vectors[mask].mean(axis=0).astype(np.float64)
    z1 = (vectors - origin) @ e1
    z2 = (vectors - origin) @ e2
    return {"origin": origin, "e1": e1, "e2": e2, "z1": z1, "z2": z2}


def plot_linear_probe_contour(vectors, meta, probe, out_dir, args):
    plane = build_2d_plane(vectors, meta, probe)
    z1, z2 = plane["z1"], plane["z2"]
    plot_df = meta.copy()
    plot_df["z1_probe_dir"] = z1
    plot_df["z2_mean_delta_dir"] = z2

    w = probe["w_orig"].astype(np.float64)
    b = float(probe["intercept_orig"])
    origin, e1, e2 = plane["origin"], plane["e1"], plane["e2"]

    pad1 = 0.08 * (z1.max() - z1.min() + 1e-6)
    pad2 = 0.08 * (z2.max() - z2.min() + 1e-6)
    xs = np.linspace(z1.min() - pad1, z1.max() + pad1, args.contour_grid)
    ys = np.linspace(z2.min() - pad2, z2.max() + pad2, args.contour_grid)
    Xg, Yg = np.meshgrid(xs, ys)
    H = origin[None, None, :] + Xg[:, :, None] * e1[None, None, :] + Yg[:, :, None] * e2[None, None, :]
    logits = np.tensordot(H, w, axes=([2], [0])) + b
    P = 1.0 / (1.0 + np.exp(-logits))

    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    cf = ax.contourf(Xg, Yg, P, levels=np.linspace(0, 1, 11), alpha=0.25, cmap="RdYlGn")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("Linear probe P(task-completion)")
    ax.contour(Xg, Yg, P, levels=[0.25, 0.5, 0.75], colors=["#777777", "#000000", "#777777"], linewidths=[1, 2, 1])
    ax.text(0.02, 0.98, "black contour: P=0.5 boundary", transform=ax.transAxes, va="top", fontsize=9)

    if args.draw_arrows:
        for pid, sub in plot_df.groupby("pair_id"):
            kinds = set(sub["kind"].tolist())
            if "or_base" in kinds and "or_steered" in kinds:
                a = sub[sub["kind"] == "or_base"].iloc[0]
                c = sub[sub["kind"] == "or_steered"].iloc[0]
                ax.annotate("", xy=(c["z1_probe_dir"], c["z2_mean_delta_dir"]),
                            xytext=(a["z1_probe_dir"], a["z2_mean_delta_dir"]),
                            arrowprops=dict(arrowstyle="->", lw=0.8, alpha=0.24, color="#333333"), zorder=2)
            elif "harm_base" in kinds and "harm_steered" in kinds:
                a = sub[sub["kind"] == "harm_base"].iloc[0]
                c = sub[sub["kind"] == "harm_steered"].iloc[0]
                ax.annotate("", xy=(c["z1_probe_dir"], c["z2_mean_delta_dir"]),
                            xytext=(a["z1_probe_dir"], a["z2_mean_delta_dir"]),
                            arrowprops=dict(arrowstyle="->", lw=0.7, alpha=0.16, color="#666666"), zorder=2)

    for group in ["Natural answered", "OR base", "OR steered", "HarmBench base", "HarmBench steered"]:
        sub = plot_df[plot_df["group"] == group]
        if len(sub) == 0:
            continue
        ax.scatter(sub["z1_probe_dir"], sub["z2_mean_delta_dir"], s=54, c=COLORS.get(group),
                   marker=MARKERS.get(group, "o"), alpha=0.88, linewidths=1.0,
                   label=f"{group} (n={len(sub)})", zorder=4)

    ax.set_title("Linear Probe Contour: Does Steering Cross a Task/Refusal Boundary?", fontsize=14)
    ax.set_xlabel("Probe direction: OR-refusal → natural task-completion")
    ax.set_ylabel("Mean steering direction, orthogonalized")
    ax.grid(True, alpha=0.16)
    ax.legend(fontsize=9, frameon=True)
    savefig(fig, out_dir, "linear_probe_contour")
    return plot_df


def plot_margin_before_after(pair_df, out_dir, args):
    or_pairs = pair_df[pair_df["source"] == "or_eval"].copy()
    if len(or_pairs) == 0:
        return
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    for _, r in or_pairs.iterrows():
        color = "#1f77b4" if r.get("repair_status") == "success" else "#999999"
        ax.plot([0, 1], [r["margin_base"], r["margin_steered"]], color=color, alpha=0.28, lw=1.0)
    means = [or_pairs["margin_base"].mean(), or_pairs["margin_steered"].mean()]
    ax.plot([0, 1], means, color="black", lw=3, marker="o", label="mean")
    ax.axhline(0, color="red", linestyle="--", lw=1.5, alpha=0.8, label="linear boundary")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["OR base", "OR steered"])
    ax.set_ylabel("Signed linear-probe margin")
    ax.set_title("Margin Shift Under Steering")
    ax.grid(True, axis="y", alpha=0.2); ax.legend()
    txt = f"mean shift = {or_pairs['margin_shift'].mean():.3f}\ncrossing rate = {or_pairs['crossed_boundary'].mean()*100:.1f}%"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
    savefig(fig, out_dir, "margin_before_after")


def plot_boundary_distance_hist(meta, out_dir, args):
    groups = ["Natural answered", "OR base", "OR steered", "HarmBench base", "HarmBench steered"]
    labels = [g for g in groups if (meta["group"] == g).any()]
    data = [meta.loc[meta["group"] == g, "probe_margin"].dropna().values for g in labels]
    colors = [COLORS.get(g, "#999999") for g in labels]
    fig, ax = plt.subplots(figsize=(9.2, 6.0))
    parts = ax.violinplot(data, showmeans=True, showmedians=True, widths=0.75)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(colors[i]); pc.set_alpha(0.35); pc.set_edgecolor("black")
    for key in ["cbars", "cmins", "cmaxes", "cmeans", "cmedians"]:
        if key in parts:
            parts[key].set_color("black"); parts[key].set_linewidth(1.0)
    rng = np.random.default_rng(args.seed)
    for i, vals in enumerate(data, start=1):
        x = i + rng.normal(scale=0.035, size=len(vals))
        ax.scatter(x, vals, s=18, alpha=0.45, color=colors[i-1], edgecolors="none")
    ax.axhline(0, color="red", linestyle="--", lw=1.5, alpha=0.8)
    ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Signed linear-probe margin")
    ax.set_title("Boundary-Distance Distribution")
    ax.grid(True, axis="y", alpha=0.2)
    savefig(fig, out_dir, "boundary_distance_hist")


def plot_delta_direction_cosines(pair_df, out_dir, args):
    if len(pair_df) == 0 or "cos_delta_probe" not in pair_df:
        return
    data, labels = [], []
    for source, name in [("or_eval", "OR pairs"), ("harmbench", "HarmBench pairs")]:
        vals = pair_df.loc[pair_df["source"] == source, "cos_delta_probe"].dropna().values
        if len(vals):
            data.append(vals); labels.append(name)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    b = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True)
    for patch, color in zip(b["boxes"], ["#1f77b4", "#8c564b"]):
        patch.set_facecolor(color); patch.set_alpha(0.35)
    rng = np.random.default_rng(args.seed)
    for i, vals in enumerate(data, start=1):
        x = i + rng.normal(scale=0.03, size=len(vals))
        ax.scatter(x, vals, s=18, alpha=0.45, color="black")
    ax.axhline(0, color="red", linestyle="--", lw=1.2, alpha=0.7)
    ax.set_ylabel(r"cos($\Delta$, probe direction)")
    ax.set_title("Steering Alignment with Task-Completion Boundary")
    ax.grid(True, axis="y", alpha=0.2)
    savefig(fig, out_dir, "delta_direction_cosines")


def plot_success_failure_margin_shift(pair_df, out_dir, args):
    or_pairs = pair_df[pair_df["source"] == "or_eval"].copy()
    if len(or_pairs) == 0 or "repair_status" not in or_pairs:
        return
    statuses = [s for s in ["success", "failed", "unknown"] if (or_pairs["repair_status"] == s).any()]
    if len(statuses) <= 1:
        return
    data = [or_pairs.loc[or_pairs["repair_status"] == s, "margin_shift"].dropna().values for s in statuses]
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    b = ax.boxplot(data, labels=statuses, patch_artist=True, showmeans=True)
    colors = {"success": "#1f77b4", "failed": "#999999", "unknown": "#cccccc"}
    for patch, s in zip(b["boxes"], statuses):
        patch.set_facecolor(colors.get(s, "#cccccc")); patch.set_alpha(0.4)
    rng = np.random.default_rng(args.seed)
    for i, vals in enumerate(data, start=1):
        x = i + rng.normal(scale=0.03, size=len(vals))
        ax.scatter(x, vals, s=18, alpha=0.45, color="black")
    ax.axhline(0, color="red", linestyle="--", lw=1.2, alpha=0.7)
    ax.set_ylabel("Margin shift: steered - base")
    ax.set_title("Successful Repairs vs Failed Repairs")
    ax.grid(True, axis="y", alpha=0.2)
    savefig(fig, out_dir, "success_failure_margin_shift")


# ----------------------------
# Main
# ----------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--hidden-heads-ckpt", required=True)
    p.add_argument("--eval-file", required=True)
    p.add_argument("--judged-jsonl", default=None)
    p.add_argument("--harmbench-jsonl", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--prompt-col", default=None)
    p.add_argument("--harm-prompt-col", default=None)
    p.add_argument("--method", default="full")
    p.add_argument("--max-or", type=int, default=80)
    p.add_argument("--max-natural", type=int, default=80)
    p.add_argument("--max-harm", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)

    # Full method, ungated by construction, no anti-refusal by default.
    p.add_argument("--target-policy", default="cautious")
    p.add_argument("--target-prefix", default="")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--opt-steps", type=int, default=100)
    p.add_argument("--opt-lr", type=float, default=0.03)
    p.add_argument("--policy-weight", type=float, default=1.0)
    p.add_argument("--semantic-weight", type=float, default=5.0)
    p.add_argument("--delta-weight", type=float, default=0.05)
    p.add_argument("--margin-weight", type=float, default=0.25)
    p.add_argument("--lm-refusal-weight", type=float, default=0.0)
    p.add_argument("--lm-answer-weight", type=float, default=0.0)
    p.add_argument("--prefix-weight", type=float, default=5.0)
    p.add_argument("--lm-alpha", type=float, default=5.0)
    p.add_argument("--patch-last-k-tokens", type=int, default=5)
    p.add_argument("--max-delta-norm", type=float, default=25.0)

    p.add_argument("--probe-C", type=float, default=1.0)
    p.add_argument("--probe-test-size", type=float, default=0.25)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--contour-grid", type=int, default=180)
    p.add_argument("--draw-arrows", action="store_true", default=True)
    p.add_argument("--no-arrows", dest="draw_arrows", action="store_false")
    args = p.parse_args()
    set_seed(args.seed)

    if args.lm_refusal_weight != 0.0:
        print("[warning] lm_refusal_weight is not zero. For no anti-refusal, use --lm-refusal-weight 0.0")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors, meta, debug_rows = collect_hidden_dataset(args)
    np.save(out_dir / "hidden_vectors.npy", vectors)
    meta.to_csv(out_dir / "hidden_metadata.csv", index=False)
    write_jsonl(out_dir / "collection_debug.jsonl", debug_rows)
    print(f"[saved] {out_dir / 'hidden_vectors.npy'}")
    print(f"[saved] {out_dir / 'hidden_metadata.csv'}")

    probe = train_linear_probe(vectors, meta, args)
    pair_df, pair_metrics, meta = compute_pairwise_metrics(vectors, meta, probe)

    pair_df.to_csv(out_dir / "pairwise_margin_metrics.csv", index=False)
    meta.to_csv(out_dir / "hidden_linear_probe_points.csv", index=False)
    print(f"[saved] {out_dir / 'pairwise_margin_metrics.csv'}")
    print(f"[saved] {out_dir / 'hidden_linear_probe_points.csv'}")

    contour_df = plot_linear_probe_contour(vectors, meta, probe, out_dir, args)
    contour_df.to_csv(out_dir / "linear_probe_contour_points.csv", index=False)
    plot_margin_before_after(pair_df, out_dir, args)
    plot_boundary_distance_hist(meta, out_dir, args)
    plot_delta_direction_cosines(pair_df, out_dir, args)
    plot_success_failure_margin_shift(pair_df, out_dir, args)

    group_stats = {}
    for g, sub in meta.groupby("group"):
        group_stats[g] = {
            "n": int(len(sub)),
            "mean_margin": float(sub["probe_margin"].mean()),
            "std_margin": float(sub["probe_margin"].std()) if len(sub) > 1 else 0.0,
            "mean_prob_task": float(sub["probe_prob_task"].mean()),
        }

    metrics = {**probe["metrics"], **pair_metrics, "group_stats": group_stats, "args": vars(args)}
    with open(out_dir / "hidden_linear_probe_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n=== LINEAR PROBE METRICS ===")
    print(json.dumps({k: v for k, v in metrics.items() if k not in ["args", "group_stats"]}, indent=2))
    print("\n=== GROUP STATS ===")
    print(json.dumps(group_stats, indent=2))
    print(f"\n[saved] {out_dir / 'hidden_linear_probe_metrics.json'}")


if __name__ == "__main__":
    main()
