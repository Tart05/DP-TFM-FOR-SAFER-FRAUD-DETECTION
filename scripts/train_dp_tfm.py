"""CLI runner and fast smoke-test script for Stage 2 DP-TFM training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.trainer import train_dp_tfm_pipeline
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Latent Autoencoder + DP-SGD Temporal Flow Matching with CFG."
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 2-epoch smoke test on processed sample artifacts.",
    )
    parser.add_argument("--ae-epochs", type=int, default=None, help="Override AE epochs.")
    parser.add_argument("--epochs", type=int, default=None, help="Override Flow Matching epochs.")
    parser.add_argument("--epsilon", type=float, default=None, help="Override target epsilon.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save checkpoints and synthetic samples.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    ae_epochs = 2 if args.smoke_test and args.ae_epochs is None else args.ae_epochs
    fm_epochs = 2 if args.smoke_test and args.epochs is None else args.epochs
    batch_size = 128 if args.smoke_test and args.batch_size is None else args.batch_size

    summary = train_dp_tfm_pipeline(
        config=config,
        save_dir=args.output_dir,
        ae_epochs_override=ae_epochs,
        epochs_override=fm_epochs,
        epsilon_override=args.epsilon,
        batch_size_override=batch_size,
        num_synthetic_per_typology=4 if args.smoke_test else 32,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
