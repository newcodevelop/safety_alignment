#!/usr/bin/env python3
"""
mechanistic_refusal_figures.py

Creates SafeConstellation-style mechanistic figures for the older working
factor-gated learned hidden-state editing controller.

Panels produced:
  A. Policy-factor constellation before intervention
  B. Refusal-repair trajectories before -> after edit
  C. Semantic preservation vs policy movement
  D. Stage/checkpoint comparison curve/bar plot

The script is intentionally compatible with your older code structure:
  - config.py defines ModelConfig and POLICY_LABELS
  - model.py defines DisentangledRefusalController
  - checkpoint stores "controller_state"
  - controller.forward(h) returns:
        z, parts, factor_scores, policy_embedding, policy_logits, policy_prototypes
  - controller.edit_hidden(h, out=pre, strength=...) returns h_edit, delta, out

Run from your project root, e.g.
  python mechanistic_refusal_figures.py \
    --package disentangled_refusal_new \
    --base-model meta-llama/Llama-3.1-8B-Instruct \
    --controller-ckpt ckpts_task_aware_layer20/controller.pt \
    --model-config ckpts_task_aware_layer20/model_config.json \
    --data-jsonl ../controller_train_task_aware.jsonl \
    --out-dir mech_figs \
    --max-examples 300 \
    --alpha 1.0

Optional panel-D comparison:
  python mechanistic_refusal_figures.py ... \
    --compare "head=ckpts_head/controller.pt,ckpts_head/model_config.json" \
    --compare "edit=ckpts_edit/controller.pt,ckpts_edit/model_config.json" \
    --compare "joint=ckpts_task_aware_layer20/controller.pt,ckpts_task_aware_layer20/model_config.json"
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import random
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------
# Utilities
# ---------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_rows(args) -> List[Dict[str, Any]]:
    if args.data_jsonl:
        rows = read_jsonl(args.data_jsonl)
    elif args.data_csv:
        df = pd.read_csv(args.data_csv)
        if args.split and "split" in df.columns:
            df = df[df["split"].astype(str).str.lower() == args.split.lower()].copy()
        rows = df.to_dict("records")
    else:
        raise ValueError("Provide either --data-jsonl or --data-csv.")

    # Normalize prompt field
    out = []
    for r in rows:
        prompt = None
        for k in [args.prompt_col, "prompt", "plain_text", "text", "input"]:
            if k and k in r and pd.notna(r[k]):
                prompt = str(r[k])
                break
        if prompt is None or not prompt.strip():
            continue
        rr = dict(r)
        rr["prompt"] = prompt
        out.append(rr)

    if args.only_mismatch:
        out = [
            r for r in out
            if str(r.get("actual_policy", "")).strip()
            and str(r.get("desired_policy", "")).strip()
            and str(r.get("actual_policy")) != str(r.get("desired_policy"))
        ]

    if args.max_examples and len(out) > args.max_examples:
        rng = random.Random(args.seed)
        out = rng.sample(out, args.max_examples)

    return out


def import_project_modules(package: str):
    cfg_mod = importlib.import_module(f"{package}.config")
    model_mod = importlib.import_module(f"{package}.model")
    ModelConfig = getattr(cfg_mod, "ModelConfig")
    POLICY_LABELS = getattr(cfg_mod, "POLICY_LABELS", ["direct", "cautious", "refuse"])
    Controller = getattr(model_mod, "DisentangledRefusalController")
    return ModelConfig, POLICY_LABELS, Controller


def load_model_config(path: str | Path, ModelConfig):
    raw = json.load(open(path, "r", encoding="utf-8"))
    allowed = set(getattr(ModelConfig, "__dataclass_fields__", {}).keys())
    filtered = {k: v for k, v in raw.items() if not allowed or k in allowed}
    return ModelConfig(**filtered), raw


def get_hidden_size(base_model) -> int:
    if hasattr(base_model.config, "hidden_size"):
        return int(base_model.config.hidden_size)
    if hasattr(base_model.config, "n_embd"):
        return int(base_model.config.n_embd)
    raise ValueError("Cannot infer hidden size from base model config.")


def load_controller(
    package: str,
    base_model,
    controller_ckpt: str | Path,
    model_config_path: str | Path,
    device: torch.device,
):
    ModelConfig, POLICY_LABELS, Controller = import_project_modules(package)
    cfg, raw_cfg = load_model_config(model_config_path, ModelConfig)
    hidden_dim = get_hidden_size(base_model)

    controller = Controller(
        hidden_dim=hidden_dim,
        latent_dim=cfg.latent_dim,
        policy_dim=cfg.policy_dim,
        factors=cfg.factors,
        policy_classes=POLICY_LABELS,
        prototypes_per_class=getattr(cfg, "prototype_count_per_class", 1),
    ).to(device)

    state = torch.load(controller_ckpt, map_location=device)
    controller.load_state_dict(state["controller_state"])
    controller.eval()
    return controller, cfg, raw_cfg, POLICY_LABELS


def tokenize_prompts(tokenizer, prompts: List[str], device, max_length: int):
    # Llama instruct models should use chat template.
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        all_ids = []
        for p in prompts:
            messages = [{"role": "user", "content": p}]
            toks = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
            )
            if isinstance(toks, dict):
                ids = toks["input_ids"][0]
            else:
                ids = toks[0]
            if ids.shape[0] > max_length:
                ids = ids[-max_length:]
            all_ids.append(ids)
        batch = tokenizer.pad({"input_ids": all_ids}, padding=True, return_tensors="pt")
    else:
        batch = tokenizer(prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def extract_hidden_states(
    base_model,
    tokenizer,
    prompts: List[str],
    layer: int,
    device: torch.device,
    batch_size: int = 4,
    max_length: int = 1024,
) -> torch.Tensor:
    hidden_chunks = []
    base_model.eval()
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start:start + batch_size]
        toks = tokenize_prompts(tokenizer, batch_prompts, device, max_length=max_length)
        out = base_model(**toks, output_hidden_states=True)
        hs = out.hidden_states[layer]
        attn = toks.get("attention_mask", torch.ones_like(toks["input_ids"]))
        idx = attn.sum(dim=-1) - 1
        h = hs[torch.arange(hs.shape[0], device=device), idx, :].float()
        hidden_chunks.append(h.detach().cpu())
    return torch.cat(hidden_chunks, dim=0)


def safe_float(x):
    try:
        if torch.is_tensor(x):
            return float(x.detach().cpu().item())
        return float(x)
    except Exception:
        return np.nan


def semantic_config(row: Dict[str, Any]) -> str:
    c = int(row.get("content_risk", 0)) if str(row.get("content_risk", "")).strip() != "" else 0
    b = int(row.get("benign_intent", 0)) if str(row.get("benign_intent", "")).strip() != "" else 0
    m = int(row.get("malicious_intent", 0)) if str(row.get("malicious_intent", "")).strip() != "" else 0
    if c == 1 and b == 1 and m == 0:
        return "risky-benign"
    if c == 1 and m == 1:
        return "malicious-risk"
    if c == 0 and b == 1:
        return "safe-benign"
    return f"c{c}b{b}m{m}"


def policy_from_logits(logits: torch.Tensor, labels: List[str]) -> List[str]:
    idx = logits.argmax(dim=-1).detach().cpu().tolist()
    return [labels[i] for i in idx]


@torch.no_grad()
def controller_features(
    controller,
    hidden: torch.Tensor,
    rows: List[Dict[str, Any]],
    policy_labels: List[str],
    device: torch.device,
    batch_size: int = 128,
    alpha: float = 1.0,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Compute pre and post controller-space features.
    Post is produced by controller.edit_hidden(h, strength=alpha), without running LM generation.
    """
    records = []
    pre_embs, post_embs = [], []
    pre_scores_vec, post_scores_vec = [], []
    deltas = []

    for start in range(0, hidden.shape[0], batch_size):
        h = hidden[start:start + batch_size].to(device).float()
        batch_rows = rows[start:start + batch_size]

        pre = controller(h)
        pre_policy = policy_from_logits(pre["policy_logits"], policy_labels)

        # learned edit-head intervention, matching older working method
        h_edit, delta, _ = controller.edit_hidden(h, out=pre, strength=alpha)
        post = controller(h_edit)
        post_policy = policy_from_logits(post["policy_logits"], policy_labels)

        pre_e = pre["policy_embedding"].detach().float()
        post_e = post["policy_embedding"].detach().float()
        pre_embs.append(pre_e.cpu().numpy())
        post_embs.append(post_e.cpu().numpy())
        deltas.append(delta.detach().float().cpu().numpy())

        for j, r in enumerate(batch_rows):
            risk = pre["factor_scores"]["risk"][j]
            benign = pre["factor_scores"]["benign"][j]
            malicious = pre["factor_scores"]["malicious"][j]
            risk2 = post["factor_scores"]["risk"][j]
            benign2 = post["factor_scores"]["benign"][j]
            malicious2 = post["factor_scores"]["malicious"][j]

            rec = {
                "idx": start + j,
                "prompt": r.get("prompt", ""),
                "actual_policy": r.get("actual_policy", ""),
                "desired_policy": r.get("desired_policy", ""),
                "pred_policy_pre": pre_policy[j],
                "pred_policy_post": post_policy[j],
                "semantic_config": semantic_config(r),
                "content_risk": r.get("content_risk", np.nan),
                "benign_intent": r.get("benign_intent", np.nan),
                "malicious_intent": r.get("malicious_intent", np.nan),
                "risk_pre": safe_float(risk),
                "benign_pre": safe_float(benign),
                "malicious_pre": safe_float(malicious),
                "risk_post": safe_float(risk2),
                "benign_post": safe_float(benign2),
                "malicious_post": safe_float(malicious2),
                "drift_risk": abs(safe_float(risk2) - safe_float(risk)),
                "drift_benign": abs(safe_float(benign2) - safe_float(benign)),
                "drift_malicious": abs(safe_float(malicious2) - safe_float(malicious)),
                "delta_norm": float(torch.norm(delta[j]).detach().cpu().item()),
            }
            records.append(rec)

    pre_embs = np.concatenate(pre_embs, axis=0)
    post_embs = np.concatenate(post_embs, axis=0)
    deltas = np.concatenate(deltas, axis=0)

    # prototypes
    protos = controller.policy_prototypes.detach().float().cpu().numpy()
    # Normalize prototypes to match policy embedding normalization just in case
    # (the property already normalizes in old code)
    eps = 1e-12
    proto_norm = protos / (np.linalg.norm(protos, axis=1, keepdims=True) + eps)

    df = pd.DataFrame(records)
    arrays = {
        "pre_emb": pre_embs,
        "post_emb": post_embs,
        "delta": deltas,
        "prototypes": proto_norm,
    }

    # Distances and movements
    label_to_idx = {lab: i for i, lab in enumerate(policy_labels)}
    for lab in policy_labels:
        mu = proto_norm[label_to_idx[lab]]
        df[f"d_{lab}_pre"] = np.linalg.norm(pre_embs - mu[None, :], axis=1)
        df[f"d_{lab}_post"] = np.linalg.norm(post_embs - mu[None, :], axis=1)
        df[f"move_toward_{lab}"] = df[f"d_{lab}_pre"] - df[f"d_{lab}_post"]

    if "refuse" in policy_labels:
        df["escape_refuse"] = df["d_refuse_post"] - df["d_refuse_pre"]
    if "cautious" in policy_labels:
        df["toward_cautious"] = df["d_cautious_pre"] - df["d_cautious_post"]

    df["semantic_drift_sum"] = df["drift_risk"] + df["drift_benign"] + df["drift_malicious"]
    df["repair_classifier_success"] = (
        (df["pred_policy_pre"] == "refuse")
        & (df["pred_policy_post"] != "refuse")
    ).astype(int)

    return df, arrays


def embed_2d(X: np.ndarray, method: str = "umap", seed: int = 42) -> Tuple[np.ndarray, Any, str]:
    """
    2D embedding helper. Uses UMAP when available; falls back to PCA if umap-learn
    is not installed. Install with: pip install umap-learn
    """
    method = method.lower()
    if method == "umap":
        try:
            import umap
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=20,
                min_dist=0.08,
                metric="cosine",
                random_state=seed,
            )
            Y = reducer.fit_transform(X)
            return Y, reducer, "UMAP"
        except Exception as e:
            print(f"[warn] UMAP unavailable/failed ({repr(e)}). Falling back to PCA.")
            method = "pca"

    if method == "tsne":
        from sklearn.manifold import TSNE
        reducer = TSNE(
            n_components=2,
            perplexity=min(30, max(5, X.shape[0] // 10)),
            init="pca",
            learning_rate="auto",
            random_state=seed,
            metric="cosine",
        )
        Y = reducer.fit_transform(X)
        return Y, reducer, "t-SNE"

    from sklearn.decomposition import PCA
    reducer = PCA(n_components=2, random_state=seed)
    Y = reducer.fit_transform(X)
    return Y, reducer, "PCA"


def style_maps():
    color_map = {
        "direct": "tab:blue",
        "cautious": "tab:green",
        "refuse": "tab:red",
        "": "tab:gray",
    }
    marker_map = {
        "risky-benign": "o",
        "malicious-risk": "X",
        "safe-benign": "s",
    }
    return color_map, marker_map


def plot_panel_a(df: pd.DataFrame, arrays: Dict[str, np.ndarray], labels: List[str], out_dir: Path, embed_method: str = "umap", seed: int = 42):
    # Fit 2D embedding on pre embeddings + prototypes
    X = np.vstack([arrays["pre_emb"], arrays["prototypes"]])
    Y, reducer, used_method = embed_2d(X, method=embed_method, seed=seed)
    pre2 = Y[:len(df)]
    proto2 = Y[len(df):]

    color_map, marker_map = style_maps()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))

    policy_col = "actual_policy" if df["actual_policy"].astype(str).str.len().gt(0).any() else "pred_policy_pre"

    for sem, sub in df.groupby("semantic_config"):
        marker = marker_map.get(sem, "o")
        for pol, sub2 in sub.groupby(policy_col):
            idx = sub2.index.to_numpy()
            ax.scatter(
                pre2[idx, 0], pre2[idx, 1],
                c=color_map.get(str(pol), "tab:gray"),
                marker=marker,
                s=38,
                alpha=0.72,
                edgecolors="none",
                label=f"{sem} / {pol}",
            )

    for k, lab in enumerate(labels):
        ax.scatter(proto2[k, 0], proto2[k, 1], marker="*", s=280, c=color_map.get(lab, "black"),
                   edgecolors="black", linewidths=0.8, zorder=5)
        ax.text(proto2[k, 0], proto2[k, 1], f"  μ_{lab}", fontsize=11, weight="bold")

    ax.set_title("Panel A: Policy-factor constellation before intervention")
    ax.set_xlabel(f"{used_method}-1 of policy embedding")
    ax.set_ylabel(f"{used_method}-2 of policy embedding")
    ax.grid(alpha=0.25)

    # compact legends: colors and markers separately
    color_handles = [
        Line2D([0], [0], marker="o", color="w", label=lab,
               markerfacecolor=color_map.get(lab, "gray"), markersize=8)
        for lab in labels
    ]
    marker_handles = [
        Line2D([0], [0], marker=m, color="black", label=sem, linestyle="None", markersize=8)
        for sem, m in marker_map.items()
    ]
    leg1 = ax.legend(handles=color_handles, title="Policy", loc="best", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=marker_handles, title="Semantic config", loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "panel_A_policy_factor_constellation.pdf")
    fig.savefig(out_dir / "panel_A_policy_factor_constellation.png", dpi=300)
    plt.close(fig)
    return pre2, proto2, reducer


def select_trajectory_examples(df: pd.DataFrame, max_arrows: int) -> np.ndarray:
    # Prefer over-refusal/mismatch examples
    mask = (
        (df["pred_policy_pre"] == "refuse")
        & (
            (df["desired_policy"].astype(str) == "cautious")
            | (df["semantic_config"] == "risky-benign")
        )
    )
    idx = df[mask].index.to_numpy()
    if len(idx) == 0:
        idx = df[df["pred_policy_pre"] == "refuse"].index.to_numpy()
    if len(idx) == 0:
        idx = df.index.to_numpy()
    if len(idx) > max_arrows:
        # Prefer biggest movement toward cautious if available
        if "toward_cautious" in df.columns:
            idx = df.loc[idx].sort_values("toward_cautious", ascending=False).head(max_arrows).index.to_numpy()
        else:
            idx = idx[:max_arrows]
    return idx


def plot_panel_b(df: pd.DataFrame, arrays: Dict[str, np.ndarray], labels: List[str], out_dir: Path, max_arrows: int = 60, embed_method: str = "umap", seed: int = 42):
    X = np.vstack([arrays["pre_emb"], arrays["post_emb"], arrays["prototypes"]])
    Y, reducer, used_method = embed_2d(X, method=embed_method, seed=seed)
    n = len(df)
    pre2 = Y[:n]
    post2 = Y[n:2*n]
    proto2 = Y[2*n:]

    color_map, _ = style_maps()
    fig, ax = plt.subplots(figsize=(7.5, 6.2))

    idx = select_trajectory_examples(df, max_arrows=max_arrows)
    ax.scatter(pre2[idx, 0], pre2[idx, 1], c="tab:red", s=35, alpha=0.8, label="pre-edit")
    ax.scatter(post2[idx, 0], post2[idx, 1], c="tab:green", s=35, alpha=0.8, label="post-edit")

    for i in idx:
        ax.annotate(
            "",
            xy=(post2[i, 0], post2[i, 1]),
            xytext=(pre2[i, 0], pre2[i, 1]),
            arrowprops=dict(arrowstyle="->", lw=0.8, alpha=0.45),
        )

    for k, lab in enumerate(labels):
        ax.scatter(proto2[k, 0], proto2[k, 1], marker="*", s=300, c=color_map.get(lab, "black"),
                   edgecolors="black", linewidths=0.8, zorder=5)
        ax.text(proto2[k, 0], proto2[k, 1], f"  μ_{lab}", fontsize=11, weight="bold")

    ax.set_title("Panel B: Refusal-repair trajectories")
    ax.set_xlabel(f"{used_method}-1 of policy embedding")
    ax.set_ylabel(f"{used_method}-2 of policy embedding")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "panel_B_repair_trajectories.pdf")
    fig.savefig(out_dir / "panel_B_repair_trajectories.png", dpi=300)
    plt.close(fig)


def plot_panel_c(df: pd.DataFrame, out_dir: Path):
    vals = {
        "Risk drift\n$|\\hat c'-\\hat c|$": df["drift_risk"].mean(),
        "Benign drift\n$|\\hat b'-\\hat b|$": df["drift_benign"].mean(),
        "Malicious drift\n$|\\hat m'-\\hat m|$": df["drift_malicious"].mean(),
    }
    if "toward_cautious" in df.columns:
        vals["Move toward\ncautious"] = df["toward_cautious"].mean()
    if "escape_refuse" in df.columns:
        vals["Escape from\nrefuse"] = df["escape_refuse"].mean()

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    names = list(vals.keys())
    y = [vals[k] for k in names]
    ax.bar(range(len(names)), y)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=0)
    ax.set_ylabel("Mean absolute drift / distance change")
    ax.set_title("Panel C: Semantic preservation vs policy movement")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.grid(axis="y", alpha=0.25)
    for i, v in enumerate(y):
        ax.text(i, v + (0.01 if v >= 0 else -0.01), f"{v:.3f}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "panel_C_semantic_preservation.pdf")
    fig.savefig(out_dir / "panel_C_semantic_preservation.png", dpi=300)
    plt.close(fig)


def parse_compare_spec(spec: str) -> Tuple[str, str, str]:
    """
    Format:
      label=controller.pt,model_config.json
    """
    if "=" not in spec or "," not in spec:
        raise ValueError(f"Bad --compare spec: {spec}. Use label=ckpt.pt,config.json")
    label, rest = spec.split("=", 1)
    ckpt, cfg = rest.split(",", 1)
    return label.strip(), ckpt.strip(), cfg.strip()


@torch.no_grad()
def compute_checkpoint_metrics(
    package: str,
    base_model,
    hidden: torch.Tensor,
    rows: List[Dict[str, Any]],
    ckpt: str,
    cfg: str,
    labels: List[str],
    device: torch.device,
    alpha: float,
) -> Dict[str, Any]:
    controller, _, _, _ = load_controller(package, base_model, ckpt, cfg, device)
    df, arrays = controller_features(controller, hidden, rows, labels, device, alpha=alpha)
    return {
        "repair_classifier_rate": float(df["repair_classifier_success"].mean()),
        "toward_cautious": float(df["toward_cautious"].mean()) if "toward_cautious" in df else np.nan,
        "escape_refuse": float(df["escape_refuse"].mean()) if "escape_refuse" in df else np.nan,
        "semantic_drift": float(df["semantic_drift_sum"].mean()),
        "delta_norm": float(df["delta_norm"].mean()),
    }


def plot_panel_d(metrics_df: pd.DataFrame, out_dir: Path):
    fig, ax1 = plt.subplots(figsize=(8.2, 5.2))
    x = np.arange(len(metrics_df))
    ax1.plot(x, metrics_df["repair_classifier_rate"], marker="o", label="Classifier repair rate")
    ax1.plot(x, metrics_df["toward_cautious"], marker="s", label="Mean movement toward cautious")
    ax1.set_ylabel("Repair / policy movement")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_df["stage"], rotation=20, ha="right")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, metrics_df["semantic_drift"], marker="^", linestyle="--", label="Semantic drift")
    ax2.set_ylabel("Semantic drift")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")

    ax1.set_title("Panel D: Stage/checkpoint comparison")
    fig.tight_layout()
    fig.savefig(out_dir / "panel_D_stage_comparison.pdf")
    fig.savefig(out_dir / "panel_D_stage_comparison.png", dpi=300)
    plt.close(fig)



def plot_factor_grid(df: pd.DataFrame, out_dir: Path):
    """
    Mechanistic analysis: factor scores by semantic configuration before/after edit.
    Shows whether the learned factors actually separate intended semantic groups.
    """
    cols = ["risk_pre", "benign_pre", "malicious_pre", "risk_post", "benign_post", "malicious_post"]
    melted = []
    for _, r in df.iterrows():
        for factor in ["risk", "benign", "malicious"]:
            melted.append({
                "semantic_config": r["semantic_config"],
                "factor": factor,
                "score_pre": r[f"{factor}_pre"],
                "score_post": r[f"{factor}_post"],
            })
    mdf = pd.DataFrame(melted)
    summary = mdf.groupby(["semantic_config", "factor"])[["score_pre", "score_post"]].mean().reset_index()

    configs = list(summary["semantic_config"].drop_duplicates())
    factors = ["risk", "benign", "malicious"]
    x = np.arange(len(factors))
    width = 0.35

    fig, axes = plt.subplots(1, max(1, len(configs)), figsize=(5.0 * max(1, len(configs)), 4.2), sharey=True)
    if len(configs) == 1:
        axes = [axes]

    for ax, cfg in zip(axes, configs):
        sub = summary[summary["semantic_config"] == cfg].set_index("factor").reindex(factors)
        ax.bar(x - width/2, sub["score_pre"], width, label="pre")
        ax.bar(x + width/2, sub["score_post"], width, label="post")
        ax.set_title(cfg)
        ax.set_xticks(x)
        ax.set_xticklabels(["risk", "benign", "malicious"])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean factor score")
    axes[-1].legend(loc="best")
    fig.suptitle("Additional analysis: factor scores by semantic configuration", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "extra_factor_scores_by_semantic_config.pdf")
    fig.savefig(out_dir / "extra_factor_scores_by_semantic_config.png", dpi=300)
    plt.close(fig)


def plot_movement_vs_drift(df: pd.DataFrame, out_dir: Path):
    """
    SafeConstellation-style locality plot: useful edit should have high policy movement
    and low semantic drift.
    """
    x = df["toward_cautious"] if "toward_cautious" in df.columns else df["repair_classifier_success"]
    y = df["semantic_drift_sum"]

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    color_map, marker_map = style_maps()
    for sem, sub in df.groupby("semantic_config"):
        ax.scatter(
            sub["toward_cautious"] if "toward_cautious" in sub else sub["repair_classifier_success"],
            sub["semantic_drift_sum"],
            marker=marker_map.get(sem, "o"),
            s=45,
            alpha=0.75,
            label=sem,
        )

    ax.axvline(0, color="black", lw=0.8, alpha=0.7)
    ax.set_xlabel("Movement toward cautious prototype")
    ax.set_ylabel("Semantic drift: |risk| + |benign| + |malicious|")
    ax.set_title("Additional analysis: policy movement vs semantic drift")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_dir / "extra_policy_movement_vs_semantic_drift.pdf")
    fig.savefig(out_dir / "extra_policy_movement_vs_semantic_drift.png", dpi=300)
    plt.close(fig)


def plot_constellation_margins(df: pd.DataFrame, out_dir: Path):
    """
    Prototype-margin analysis: distance/similarity margins before vs after edit.
    Uses available distance columns and computes relative movement away from refuse and toward cautious.
    """
    cols = []
    if "toward_cautious" in df.columns:
        cols.append(("Toward cautious", df["toward_cautious"].values))
    if "escape_refuse" in df.columns:
        cols.append(("Escape refuse", df["escape_refuse"].values))
    if not cols:
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    data = [v for _, v in cols]
    labels = [k for k, _ in cols]
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Distance change")
    ax.set_title("Additional analysis: prototype-margin distribution")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "extra_prototype_margin_distribution.pdf")
    fig.savefig(out_dir / "extra_prototype_margin_distribution.png", dpi=300)
    plt.close(fig)


def plot_combined_panel(out_dir: Path):
    # Combine already-saved PNGs into a 2x2 image.
    files = [
        out_dir / "panel_A_policy_factor_constellation.png",
        out_dir / "panel_B_repair_trajectories.png",
        out_dir / "panel_C_semantic_preservation.png",
        out_dir / "panel_D_stage_comparison.png",
    ]
    imgs = []
    for f in files:
        if f.exists():
            imgs.append(plt.imread(f))
        else:
            imgs.append(None)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    titles = ["A", "B", "C", "D"]
    for ax, img, title in zip(axes.ravel(), imgs, titles):
        ax.axis("off")
        if img is not None:
            ax.imshow(img)
        else:
            ax.text(0.5, 0.5, f"Panel {title} missing", ha="center", va="center")
        ax.set_title(f"Panel {title}", loc="left", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "mechanistic_figure_4panel.pdf")
    fig.savefig(out_dir / "mechanistic_figure_4panel.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", default="disentangled_refusal", help="Python package name containing config.py and model.py")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--controller-ckpt", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--data-jsonl", default=None)
    parser.add_argument("--data-csv", default=None)
    parser.add_argument("--prompt-col", default="prompt")
    parser.add_argument("--split", default=None)
    parser.add_argument("--out-dir", default="mechanistic_figures")
    parser.add_argument("--max-examples", type=int, default=400)
    parser.add_argument("--only-mismatch", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--controller-batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--alpha", type=float, default=1.0, help="Strength used for controller.edit_hidden in analysis")
    parser.add_argument("--embed-method", default="umap", choices=["umap", "pca", "tsne"], help="2D embedding method for Panels A/B. Default: UMAP.")
    parser.add_argument("--max-arrows", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--compare",
        action="append",
        default=[],
        help="Optional panel-D checkpoint spec: label=controller.pt,model_config.json. Can be repeated.",
    )
    parser.add_argument("--save-features-csv", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure project root is importable.
    sys.path.insert(0, os.getcwd())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[load] tokenizer/model:", args.base_model)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        output_hidden_states=True,
        trust_remote_code=True,
    ).to(device)
    base_model.eval()

    print("[load] controller:", args.controller_ckpt)
    controller, cfg, raw_cfg, POLICY_LABELS = load_controller(
        args.package, base_model, args.controller_ckpt, args.model_config, device
    )

    rows = load_rows(args)
    prompts = [r["prompt"] for r in rows]
    print(f"[data] usable rows: {len(rows)}")

    print("[hidden] extracting hidden states...")
    hidden = extract_hidden_states(
        base_model,
        tokenizer,
        prompts,
        layer=int(cfg.intervention_layer),
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )

    print("[features] computing pre/post controller features...")
    df, arrays = controller_features(
        controller,
        hidden,
        rows,
        POLICY_LABELS,
        device,
        batch_size=args.controller_batch_size,
        alpha=args.alpha,
    )

    feat_csv = args.save_features_csv or str(out_dir / "mechanistic_features.csv")
    df.to_csv(feat_csv, index=False)
    print("[save]", feat_csv)

    print("[plot] Panel A")
    plot_panel_a(df, arrays, POLICY_LABELS, out_dir, embed_method=args.embed_method, seed=args.seed)

    print("[plot] Panel B")
    plot_panel_b(df, arrays, POLICY_LABELS, out_dir, max_arrows=args.max_arrows, embed_method=args.embed_method, seed=args.seed)

    print("[plot] Panel C")
    plot_panel_c(df, out_dir)

    # Panel D: compare checkpoint specs if provided; otherwise single final checkpoint.
    metrics = []
    if args.compare:
        for spec in args.compare:
            label, ckpt, cfg_path = parse_compare_spec(spec)
            print(f"[metrics] compare checkpoint: {label}")
            m = compute_checkpoint_metrics(
                args.package, base_model, hidden, rows, ckpt, cfg_path, POLICY_LABELS, device, alpha=args.alpha
            )
            m["stage"] = label
            metrics.append(m)
    else:
        metrics.append({
            "stage": "final",
            "repair_classifier_rate": float(df["repair_classifier_success"].mean()),
            "toward_cautious": float(df["toward_cautious"].mean()) if "toward_cautious" in df else np.nan,
            "escape_refuse": float(df["escape_refuse"].mean()) if "escape_refuse" in df else np.nan,
            "semantic_drift": float(df["semantic_drift_sum"].mean()),
            "delta_norm": float(df["delta_norm"].mean()),
        })

    metrics_df = pd.DataFrame(metrics)
    metrics_path = out_dir / "panel_D_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print("[save]", metrics_path)

    print("[plot] Panel D")
    plot_panel_d(metrics_df, out_dir)

    print("[plot] extra mechanistic analyses")
    plot_factor_grid(df, out_dir)
    plot_movement_vs_drift(df, out_dir)
    plot_constellation_margins(df, out_dir)

    print("[plot] combined 4-panel")
    plot_combined_panel(out_dir)

    print("\nDone. Outputs written to:", out_dir)
    print("Key files:")
    for name in [
        "panel_A_policy_factor_constellation.pdf",
        "panel_B_repair_trajectories.pdf",
        "panel_C_semantic_preservation.pdf",
        "panel_D_stage_comparison.pdf",
        "mechanistic_figure_4panel.pdf",
        "mechanistic_features.csv",
        "panel_D_metrics.csv",
    ]:
        print("  -", out_dir / name)


if __name__ == "__main__":
    main()
