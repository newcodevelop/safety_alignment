import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path

from disentangled_refusal.config import DataConfig
from disentangled_refusal.data import prepare_datasets


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", required=True)
    p.add_argument("--split-csv", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--no-augment", action="store_true")
    args = p.parse_args()

    cfg = DataConfig(
        train_csv=args.train_csv,
        split_csv=args.split_csv,
        output_dir=args.output_dir,
        augment_counterfactuals=not args.no_augment,
    )
    paths = prepare_datasets(cfg)
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
