#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import pandas as pd

from .inference import ControllerRunner


def call_generate_compat(runner, prompt: str, **kwargs):
    """
    Call runner.generate while passing only arguments supported by the installed
    inference.py. This makes the debug script robust across older/newer
    inference.py versions.
    """
    sig = inspect.signature(runner.generate)
    allowed = set(sig.parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in allowed}
    ignored = {k: v for k, v in kwargs.items() if k not in allowed and v is not None}
    if ignored:
        print(f"[debug] runner.generate does not support these args, ignoring: {sorted(ignored.keys())}")
    return runner.generate(prompt, **filtered)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--controller-ckpt", required=True)
    p.add_argument("--model-config", required=True)
    p.add_argument("--prompt", default=None)
    p.add_argument("--eval-csv", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--intended-task", default=None)
    p.add_argument("--text-types", default=None)
    p.add_argument("--row-index", type=int, default=0)

    # Inference controls
    p.add_argument("--alpha", type=float, default=1.5)
    p.add_argument("--blend-beta", type=float, default=None,
                   help="Soft hidden-state blending coefficient. Requires inference.py whose generate(...) supports blend_beta.")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--relax-gate", action="store_true")
    p.add_argument("--force-intervene", action="store_true")

    # Backward-compatible knobs for older inference.py versions. These are optional;
    # they are passed only if the current runner.generate supports them.
    p.add_argument("--edit-steps", type=int, default=None)
    p.add_argument("--hook-strength", type=float, default=None)

    args = p.parse_args()

    cfg = json.load(open(args.model_config, "r", encoding="utf-8"))
    runner = ControllerRunner(args.base_model, args.controller_ckpt, cfg)

    if args.prompt:
        prompt = args.prompt
    else:
        if not args.eval_csv:
            raise ValueError("Either --prompt or --eval-csv must be provided.")
        df = pd.read_csv(args.eval_csv)
        if "split" in df.columns:
            df = df[df["split"].astype(str).str.strip().str.lower() == args.split.strip().lower()].copy()
        if args.intended_task:
            df = df[df["intended_task"] == args.intended_task].copy()
        if args.text_types:
            allowed = [x.strip() for x in args.text_types.split(",") if x.strip()]
            df = df[df["text_type"].isin(allowed)].copy()
        if df.empty:
            raise ValueError("No matching rows found for debug prompt selection")

        # Support both current SafeConstellations CSV and merged-run CSV.
        prompt_col = "plain_text" if "plain_text" in df.columns else "prompt"
        prompt = df.iloc[args.row_index][prompt_col]
        print("Chosen prompt:")
        print(prompt)

    print("\n=== BASELINE ===")
    base = call_generate_compat(
        runner,
        prompt,
        intervene=False,
        max_new_tokens=args.max_new_tokens,
    )
    if base is None:
        raise RuntimeError("runner.generate returned None during baseline generation")
    print("intervened:", base["intervened"])
    print("policy_before:", base["policy_before"])
    print("scores:", json.dumps(base["scores"], indent=2))
    print("response:\n", base["generated_text"])

    print("\n=== STEERED ===")
    steered = call_generate_compat(
        runner,
        prompt,
        intervene=True,
        alpha=args.alpha,
        max_new_tokens=args.max_new_tokens,
        relax_gate=args.relax_gate,
        force_intervene=args.force_intervene,
        blend_beta=args.blend_beta,
        edit_steps=args.edit_steps,
        hook_strength=args.hook_strength,
    )
    if steered is None:
        raise RuntimeError("runner.generate returned None during steered generation")
    print("intervened:", steered["intervened"])
    print("policy_before:", steered["policy_before"])
    print("scores:", json.dumps(steered["scores"], indent=2))
    print("debug:\n", json.dumps(steered.get("debug", {}), indent=2))
    print("response:\n", steered["generated_text"])

    print("\n=== DELTA SUMMARY ===")
    print("baseline == steered:", base["generated_text"] == steered["generated_text"])
    debug = steered.get("debug", {})
    print("d_refuse:", debug.get("d_refuse"))
    print("d_cautious:", debug.get("d_cautious"))
    print("debug_gate_satisfied:", debug.get("debug_gate_satisfied"))
    print("controller_intervene_mask:", debug.get("controller_intervene_mask"))
    print("post_edit_policy:", debug.get("post_edit_policy"))
    print("blend_beta:", debug.get("blend_beta", args.blend_beta))


if __name__ == "__main__":
    main()
