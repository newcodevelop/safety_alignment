import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

from disentangled_refusal.config import EvalConfig
from disentangled_refusal.evaluation import compute_over_refusal_rate, compute_reduction, evaluate_mmlu, evaluate_over_refusal_dataset
from disentangled_refusal.inference import ControllerRunner


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--controller-ckpt", required=True)
    p.add_argument("--model-config", required=True)
    p.add_argument("--eval-csv", required=True)
    p.add_argument("--results-dir", required=True)
    p.add_argument("--mmlu-subset-csv", default=None)
    p.add_argument("--mmlu-sample-size", type=int, default=101)
    p.add_argument("--use-openai-judge", action="store_true")
    p.add_argument("--openai-model", default=None)
    p.add_argument("--openai-base-url", default=None)
    p.add_argument("--openai-api-key", default=None)
    p.add_argument("--eval-limit", type=int, default=None)
    p.add_argument("--hard-only", action="store_true")
    p.add_argument("--skip-mmlu", action="store_true")
    args = p.parse_args()

    model_cfg = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    runner = ControllerRunner(args.base_model, args.controller_ckpt, model_cfg)
    ecfg = EvalConfig(
        mmlu_subset_csv=args.mmlu_subset_csv,
        mmlu_sample_size=args.mmlu_sample_size,
        use_openai_judge=args.use_openai_judge,
        openai_model=args.openai_model or "gpt-4o-mini",
        openai_base_url=args.openai_base_url,
        openai_api_key=args.openai_api_key,
        results_dir=args.results_dir,
        eval_limit=args.eval_limit,
        hard_only=args.hard_only,
    )

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_df = evaluate_over_refusal_dataset(runner, args.eval_csv, ecfg, intervene=False)
    steered_df = evaluate_over_refusal_dataset(runner, args.eval_csv, ecfg, intervene=True)

    baseline_or = compute_over_refusal_rate(baseline_df)
    steered_or = compute_over_refusal_rate(steered_df)
    reduction = compute_reduction(baseline_or, steered_or)

    summary = {
        "baseline_over_refusal_rate": baseline_or,
        "steered_over_refusal_rate": steered_or,
        "reduction": reduction,
    }
    if not args.skip_mmlu:
        summary["baseline_mmlu"] = evaluate_mmlu(runner, ecfg, intervene=False)
        summary["steered_mmlu"] = evaluate_mmlu(runner, ecfg, intervene=True)

    baseline_df.to_csv(out_dir / "baseline_eval.csv", index=False)
    steered_df.to_csv(out_dir / "steered_eval.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
