#!/usr/bin/env python3
"""Build deterministic publication figures from committed experiment outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from cslm.figures import build_all_figures  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-directory",
        type=Path,
        default=REPOSITORY_ROOT / "artifacts" / "results",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=REPOSITORY_ROOT / "paper" / "figures",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = build_all_figures(args.results_directory, args.output_directory)
    printable = {
        figure: {kind: str(path) for kind, path in paths.items()}
        for figure, paths in outputs.items()
    }
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
