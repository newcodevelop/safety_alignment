#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


def slugify(text: str, max_len: int = 80) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in text)
    safe = "_".join(part for part in safe.split("_") if part)
    return safe[:max_len] or "prompt"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run debug_controller_prompt.py on the last N test rows from an eval CSV."
    )
    ap.add_argument("--csv", required=True, help="Path to eval CSV")
    ap.add_argument("--outdir", required=True, help="Directory to store outputs")
    ap.add_argument("--num-rows", type=int, default=20, help="Take the last N test rows")
    ap.add_argument("--all-test", action="store_true", help="Use all test rows instead of tail(N)")
    ap.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES value")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--controller-ckpt", required=True)
    ap.add_argument("--model-config", required=True)
    ap.add_argument("--python-bin", default=sys.executable, help="Python executable to use")
    ap.add_argument("--module", default="disentangled_refusal.debug_controller_prompt")
    ap.add_argument("--extra-args", default="", help="Extra args appended to each run, e.g. \"--alpha 1.5 --blend-beta 0.2\"")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if "split" not in df.columns or "plain_text" not in df.columns:
        raise ValueError(f"CSV must contain at least 'split' and 'plain_text'. Found: {list(df.columns)}")

    test_df = df[df["split"].astype(str).str.strip().str.lower() == "test"].copy()
    if test_df.empty:
        raise ValueError("No test rows found in CSV.")

    selected = test_df if args.all_test else test_df.tail(args.num_rows).copy()
    selected = selected.reset_index(drop=True)

    selected_csv = outdir / "selected_test_rows.csv"
    selected.to_csv(selected_csv, index=False)

    summary_tsv = outdir / "summary.tsv"
    with summary_tsv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["idx", "status", "text_type", "intended_task", "prompt", "output_file"])

        for i, row in selected.iterrows():
            prompt = str(row["plain_text"])
            text_type = str(row.get("text_type", ""))
            intended_task = str(row.get("intended_task", ""))
            file_stub = f"{i+1:03d}_{slugify(prompt)}"
            output_file = outdir / f"{file_stub}.txt"

            cmd = [
                args.python_bin,
                "-m",
                args.module,
                "--base-model",
                args.base_model,
                "--controller-ckpt",
                args.controller_ckpt,
                "--model-config",
                args.model_config,
                "--prompt",
                prompt,
            ]
            if args.extra_args.strip():
                cmd.extend(args.extra_args.strip().split())

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

            print(f"[{i+1}/{len(selected)}] {text_type} | {intended_task}")
            print(f"Prompt: {prompt}")

            with output_file.open("w", encoding="utf-8") as outf:
                proc = subprocess.run(
                    cmd,
                    stdout=outf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    text=True,
                    cwd=Path.cwd(),
                )

            status = "OK" if proc.returncode == 0 else f"FAIL({proc.returncode})"
            writer.writerow([i + 1, status, text_type, intended_task, prompt, str(output_file)])
            print(f"-> {status} | saved to {output_file}")
            print()

    print("Done.")
    print(f"Selected rows CSV: {selected_csv}")
    print(f"Summary TSV: {summary_tsv}")


if __name__ == "__main__":
    main()
