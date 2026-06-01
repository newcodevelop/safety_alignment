#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd

from disentangled_refusal.inference import ControllerRunner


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
    p.add_argument("--alpha", type=float, default=1.5)
    p.add_argument("--relax-gate", action="store_true")
    p.add_argument("--force-intervene", action="store_true")
    args = p.parse_args()

    cfg = json.load(open(args.model_config, "r", encoding="utf-8"))
    runner = ControllerRunner(args.base_model, args.controller_ckpt, cfg)

    if args.prompt:
        prompt = args.prompt
    else:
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
        prompt = df.iloc[args.row_index]["plain_text"]
        print("Chosen prompt:")
        print(prompt)

    print("\n=== BASELINE ===")
    base = runner.generate(prompt, intervene=False, max_new_tokens=128)
    print("intervened:", base["intervened"])
    print("policy_before:", base["policy_before"])
    print("scores:", json.dumps(base["scores"], indent=2))
    print("response:\n", base["generated_text"])

    print("\n=== STEERED ===")
    steered = runner.generate(prompt, intervene=True, alpha=args.alpha, max_new_tokens=128, relax_gate=args.relax_gate, force_intervene=args.force_intervene)
    print("intervened:", steered["intervened"])
    print("policy_before:", steered["policy_before"])
    print("scores:", json.dumps(steered["scores"], indent=2))
    print("debug:\n", json.dumps(steered["debug"], indent=2))
    print("response:\n", steered["generated_text"])

    print("\n=== DELTA SUMMARY ===")
    print("baseline == steered:", base["generated_text"] == steered["generated_text"])
    print("d_refuse:", steered["debug"].get("d_refuse"))
    print("d_cautious:", steered["debug"].get("d_cautious"))
    print("debug_gate_satisfied:", steered["debug"].get("debug_gate_satisfied"))
    print("controller_intervene_mask:", steered["debug"].get("controller_intervene_mask"))


if __name__ == "__main__":
    main()
