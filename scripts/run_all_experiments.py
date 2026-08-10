#!/usr/bin/env python3
"""Run both benchmark families and write raw, deterministic result files."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from cslm.experiments import (  # noqa: E402
    run_gaussian_trials,
    run_logistic_trials,
    write_experiment_outputs,
)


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
    parser.add_argument("--gaussian-tolerance", type=float, default=0.10)
    parser.add_argument("--logistic-tolerance", type=float, default=0.20)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260810)
    return parser.parse_args()


def _git_provenance() -> dict[str, str | bool | None]:
    """Capture the source revision and tracked-file state before a run."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"commit": None, "tracked_files_dirty": True}
    return {"commit": revision, "tracked_files_dirty": bool(status.strip())}


def _blas_metadata() -> dict[str, str | bool | None]:
    """Return path-free NumPy BLAS metadata for numerical reproducibility."""
    configuration = getattr(np.__config__, "CONFIG", {})
    dependencies = configuration.get("Build Dependencies", {})
    blas = dependencies.get("blas", {})
    return {
        "name": blas.get("name"),
        "version": blas.get("version"),
        "found": blas.get("found"),
        "configuration": blas.get("openblas configuration"),
    }


def _recorded_command(args: argparse.Namespace) -> list[str]:
    """Render a machine-independent command equivalent to this invocation."""
    try:
        output_directory = args.output_directory.resolve().relative_to(
            REPOSITORY_ROOT.resolve()
        )
    except ValueError:
        output_directory = Path(args.output_directory.name)
    return [
        "python",
        "scripts/run_all_experiments.py",
        "--output-directory",
        output_directory.as_posix(),
        "--trials",
        str(args.trials),
        "--max-components",
        str(args.max_components),
        "--minimum-components",
        str(args.minimum_components),
        "--gaussian-tolerance",
        str(args.gaussian_tolerance),
        "--logistic-tolerance",
        str(args.logistic_tolerance),
        "--alpha",
        str(args.alpha),
        "--seed",
        str(args.seed),
    ]


def main() -> None:
    args = parse_args()
    run_context = {
        "command": _recorded_command(args),
        "source": _git_provenance(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_implementation": platform.python_implementation(),
        },
        "blas": _blas_metadata(),
        "requirements_lock_sha256": hashlib.sha256(
            (REPOSITORY_ROOT / "requirements-lock.txt").read_bytes()
        ).hexdigest(),
    }
    gaussian = run_gaussian_trials(
        trials=args.trials,
        max_components=args.max_components,
        minimum_components=args.minimum_components,
        tolerance=args.gaussian_tolerance,
        alpha=args.alpha,
        seed=args.seed,
        compute_distribution_metrics=True,
    )
    logistic = run_logistic_trials(
        trials=args.trials,
        max_components=args.max_components,
        minimum_components=args.minimum_components,
        tolerance=args.logistic_tolerance,
        alpha=args.alpha,
        seed=args.seed + 1,
        compute_distribution_metrics=True,
    )
    paths = {
        "gaussian": write_experiment_outputs(
            gaussian, args.output_directory, prefix="gaussian"
        ),
        "logistic": write_experiment_outputs(
            logistic, args.output_directory, prefix="logistic"
        ),
    }
    printable = {
        family: {name: str(path) for name, path in family_paths.items()}
        for family, family_paths in paths.items()
    }
    tracked_outputs = sorted(
        path for family_paths in paths.values() for path in family_paths.values()
    )
    manifest = {
        "schema_version": 1,
        "python_version": sys.version.split()[0],
        "packages": {
            package: importlib.metadata.version(package)
            for package in ("matplotlib", "numpy", "pandas", "scipy")
        },
        "parameters": {
            "trials": args.trials,
            "max_components": args.max_components,
            "minimum_components": args.minimum_components,
            "gaussian_tolerance": args.gaussian_tolerance,
            "logistic_tolerance": args.logistic_tolerance,
            "alpha": args.alpha,
            "gaussian_seed": args.seed,
            "logistic_seed": args.seed + 1,
        },
        "run_context": run_context,
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in tracked_outputs
        },
    }
    manifest_path = args.output_directory / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    printable["manifest"] = str(manifest_path)
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
