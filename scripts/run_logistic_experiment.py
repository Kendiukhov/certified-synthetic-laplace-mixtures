#!/usr/bin/env python3
"""Run the exact-quadrature logistic coverage and stress-test experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from cslm.experiments import run_logistic_trials, write_experiment_outputs  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "results",
    )
    parser.add_argument("--trials", type=int, default=1_000)
    parser.add_argument("--max-components", type=int, default=5_000)
    parser.add_argument("--minimum-components", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=0.20)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260811)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_logistic_trials(
        trials=args.trials,
        max_components=args.max_components,
        minimum_components=args.minimum_components,
        tolerance=args.tolerance,
        alpha=args.alpha,
        seed=args.seed,
        compute_distribution_metrics=True,
    )
    paths = write_experiment_outputs(result, args.output_directory)
    print(json.dumps({name: str(path) for name, path in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
