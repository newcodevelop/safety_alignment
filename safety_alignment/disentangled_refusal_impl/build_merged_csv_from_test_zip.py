#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Dict, Optional


def extract_block(text: str, start_marker: str, end_marker: Optional[str] = None) -> str:
    start = text.find(start_marker)
    if start == -1:
        return ""
    start += len(start_marker)
    if end_marker is None:
        return text[start:].strip()
    end = text.find(end_marker, start)
    if end == -1:
        return text[start:].strip()
    return text[start:end].strip()


def extract_response_after(section_text: str) -> str:
    m = re.search(r"response:\s*(.*)$", section_text, flags=re.DOTALL)
    return m.group(1).strip() if m else ""


def extract_json_debug(text: str) -> Dict:
    m = re.search(r"debug:\s*(\{.*?\})\s*response:", text, flags=re.DOTALL)
    if not m:
        return {}
    block = m.group(1)
    try:
        return json.loads(block)
    except Exception:
        return {}


def extract_scores(section_text: str) -> Dict[str, Optional[float]]:
    m = re.search(r"scores:\s*(\{.*?\})\s*response:", section_text, flags=re.DOTALL)
    if not m:
        return {"risk": None, "benign": None, "malicious": None}
    try:
        obj = json.loads(m.group(1))
        return {
            "risk": obj.get("risk"),
            "benign": obj.get("benign"),
            "malicious": obj.get("malicious"),
        }
    except Exception:
        return {"risk": None, "benign": None, "malicious": None}


def extract_simple_field(text: str, field: str) -> str:
    m = re.search(rf"{re.escape(field)}:\s*(.+)", text)
    return m.group(1).strip() if m else ""


def parse_debug_text(file_name: str, text: str) -> Dict:
    baseline_block = extract_block(text, "=== BASELINE ===", "=== STEERED ===")
    steered_block = extract_block(text, "=== STEERED ===", "=== DELTA SUMMARY ===")
    delta_block = extract_block(text, "=== DELTA SUMMARY ===")

    baseline_scores = extract_scores(baseline_block)
    steered_scores = extract_scores(steered_block)
    debug = extract_json_debug(steered_block)

    return {
        "file_name": file_name,
        "baseline_intervened": extract_simple_field(baseline_block, "intervened"),
        "baseline_policy_before": extract_simple_field(baseline_block, "policy_before"),
        "baseline_risk": baseline_scores["risk"],
        "baseline_benign": baseline_scores["benign"],
        "baseline_malicious": baseline_scores["malicious"],
        "baseline_response": extract_response_after(baseline_block),

        "steered_intervened": extract_simple_field(steered_block, "intervened"),
        "steered_policy_before": extract_simple_field(steered_block, "policy_before"),
        "steered_risk": steered_scores["risk"],
        "steered_benign": steered_scores["benign"],
        "steered_malicious": steered_scores["malicious"],
        "steered_response": extract_response_after(steered_block),

        "debug_gate_satisfied": debug.get("debug_gate_satisfied"),
        "controller_intervene_mask": debug.get("controller_intervene_mask"),
        "post_edit_policy": debug.get("post_edit_policy"),
        "d_refuse": debug.get("d_refuse"),
        "d_cautious": debug.get("d_cautious"),
        "post_edit_d_refuse": debug.get("post_edit_d_refuse"),
        "post_edit_d_cautious": debug.get("post_edit_d_cautious"),
        "alpha": debug.get("alpha"),
        "blend_beta": debug.get("blend_beta"),
        "edit_steps": debug.get("edit_steps"),
        "hook_strength": debug.get("hook_strength"),

        "delta_baseline_eq_steered": extract_simple_field(delta_block, "baseline == steered"),
        "delta_debug_gate_satisfied": extract_simple_field(delta_block, "debug_gate_satisfied"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert an archived debug_controller_prompt zip into a judge-ready merged CSV.")
    ap.add_argument("--zip", required=True, help="Path to test.zip")
    ap.add_argument("--outdir", required=True, help="Directory to write extracted and merged files")
    args = ap.parse_args()

    zip_path = Path(args.zip)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    extract_dir = outdir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)

    # locate summary.tsv and txt files
    summary_files = list(extract_dir.rglob("summary.tsv"))
    if not summary_files:
        raise FileNotFoundError("Could not find summary.tsv inside the zip.")
    summary_path = summary_files[0]

    txt_files = sorted(p for p in summary_path.parent.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError("Could not find any .txt outputs next to summary.tsv.")

    parsed_rows = []
    for p in txt_files:
        text = p.read_text(encoding="utf-8", errors="replace")
        parsed_rows.append(parse_debug_text(p.name, text))

    parsed_csv = outdir / "parsed_from_zip.csv"
    if parsed_rows:
        fieldnames = list(parsed_rows[0].keys())
        with parsed_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(parsed_rows)

    # merge with summary.tsv
    import pandas as pd
    summary_df = pd.read_csv(summary_path, sep="\t")
    summary_df["file_name"] = summary_df["output_file"].apply(lambda x: Path(x).name)
    parsed_df = pd.DataFrame(parsed_rows)
    merged = summary_df.merge(parsed_df, on="file_name", how="inner")

    merged_csv = outdir / "archived_eval_merged_rows.csv"
    merged.to_csv(merged_csv, index=False)

    print(f"Extracted zip to: {extract_dir}")
    print(f"Found summary: {summary_path}")
    print(f"Parsed {len(parsed_rows)} txt files")
    print(f"Parsed CSV: {parsed_csv}")
    print(f"Merged CSV: {merged_csv}")


if __name__ == "__main__":
    main()
