"""CLI entry point for Stage 1 Sparkov preprocessing and sequence windowing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import run_preprocessing_pipeline
from src.utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 1 Sparkov preprocessing and chronological sequence windowing."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Enable sample_mode subsetting from config.yaml for fast smoke testing.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run pipeline without writing processed artifacts to disk.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    sample_mode = True if args.sample else None
    _, _, metadata = run_preprocessing_pipeline(
        config=config,
        sample_mode=sample_mode,
        save=not args.no_save,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
