import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

from disentangled_refusal.config import ModelConfig, TrainConfig
from disentangled_refusal.trainer import ControllerTrainer

# from disentangled_refusal_new.config import ModelConfig, TrainConfig
# from disentangled_refusal_new.trainer import ControllerTrainer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--base-model", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--layer", type=int, default=20)
    p.add_argument("--latent-dim", type=int, default=512)
    p.add_argument("--policy-dim", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-train-steps", type=int, default=None)
    p.add_argument("--max-length", type=int, default=1024)
    args = p.parse_args()

    mcfg = ModelConfig(
        base_model_name=args.base_model,
        intervention_layer=args.layer,
        latent_dim=args.latent_dim,
        policy_dim=args.policy_dim,
    )
    tcfg = TrainConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        save_dir=args.save_dir,
        max_train_steps=args.max_train_steps,
        max_length=args.max_length,
    )

    trainer = ControllerTrainer(mcfg, tcfg)
    ckpt = trainer.fit(args.train_jsonl)
    (Path(args.save_dir) / "model_config.json").write_text(json.dumps(trainer.model_cfg.__dict__, indent=2), encoding="utf-8")
    print(f"saved checkpoint: {ckpt}")


if __name__ == "__main__":
    main()
