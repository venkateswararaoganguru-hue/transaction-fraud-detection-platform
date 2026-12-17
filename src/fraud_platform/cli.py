"""Command-line entry point: train on synthetic data and report metrics.

Example:
    python -m fraud_platform.cli train --rows 20000 --seed 42 --output metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fraud_platform.model import train_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fraud-platform")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser(
        "train", help="Train on synthetic data and print evaluation metrics"
    )
    train_parser.add_argument("--rows", type=int, default=20_000)
    train_parser.add_argument("--fraud-rate", type=float, default=0.01)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument(
        "--output", type=Path, default=None,
        help="Optional path to also write the metrics JSON to",
    )

    args = parser.parse_args(argv)

    if args.command == "train":
        model = train_model(n_rows=args.rows, fraud_rate=args.fraud_rate, seed=args.seed)
        payload = json.dumps(model.metrics, indent=2)
        print(payload)
        if args.output is not None:
            args.output.write_text(payload + "\n", encoding="utf-8")
            print(f"metrics written to {args.output}", file=sys.stderr)
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
