"""Deterministic publication figures from committed raw experiment outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .mmd import gaussian_location_tv_mixture_radius


_SCENARIO_ORDER = [
    "nominal",
    "informative_prior",
    "too_small_synthetic_n",
    "incompatible_generator",
    "weak_curvature",
]
_SCENARIO_LABELS = {
    "nominal": "Nominal",
    "informative_prior": "Informative prior",
    "too_small_synthetic_n": "Small $N$",
    "incompatible_generator": "Incompatible",
    "weak_curvature": "Weak curvature",
}
_FAMILY_LABELS = {"gaussian": "Gaussian", "logistic": "Logistic"}
_COLORS = {
    "synthetic": "#4477AA",
    "mixture": "#EE6677",
    "laplace": "#228833",
    "total": "#222222",
    "actual": "#777777",
    "provider": "#AA3377",
    "oracle": "#66CCEE",
}
_HATCHES = {
    "synthetic": "///",
    "mixture": "\\\\\\",
    "laplace": "xxx",
    "adaptive": "///",
    "oracle": "\\\\\\",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "axes.linewidth": 0.7,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "lines.linewidth": 1.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
        }
    )


def _save_figure(figure: plt.Figure, output_stem: Path) -> dict[str, Path]:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    figure.savefig(
        pdf_path,
        metadata={
            "Title": output_stem.stem.replace("_", " ").title(),
            "Author": "Ihor Kendiukhov",
            "Creator": "Matplotlib",
            "CreationDate": None,
        },
    )
    figure.savefig(
        png_path,
        dpi=300,
        metadata={"Software": "Matplotlib"},
    )
    plt.close(figure)
    return {"pdf": pdf_path, "png": png_path}


def _read_inputs(results_directory: Path) -> dict[str, dict[str, Any]]:
    inputs: dict[str, dict[str, Any]] = {}
    for family in ("gaussian", "logistic"):
        summary_path = results_directory / f"{family}_summary.json"
        trials_path = results_directory / f"{family}_trials.csv"
        trajectories_path = results_directory / f"{family}_trajectories.csv"
        missing = [
            path
            for path in (summary_path, trials_path, trajectories_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(f"missing result files: {missing}")
        inputs[family] = {
            "summary": json.loads(summary_path.read_text(encoding="utf-8")),
            "trials": pd.read_csv(trials_path),
            "trajectories": pd.read_csv(trajectories_path),
        }
    return inputs


def _ordered_scenarios(present: set[str]) -> list[str]:
    known = [scenario for scenario in _SCENARIO_ORDER if scenario in present]
    unknown = sorted(present.difference(known))
    return known + unknown


def _plot_certificate_trajectories(
    inputs: dict[str, dict[str, Any]], output_directory: Path
) -> dict[str, Path]:
    families = ("gaussian", "logistic")
    scenario_lists = {
        family: _ordered_scenarios(
            set(inputs[family]["trajectories"]["scenario"])
        )
        for family in families
    }
    grid_columns = math.lcm(
        *(len(scenarios) for scenarios in scenario_lists.values())
    )
    figure = plt.figure(figsize=(7.4, 4.25), constrained_layout=True)
    grid = figure.add_gridspec(2, grid_columns)
    axes_by_family: dict[str, list[plt.Axes]] = {}
    shared_axis: plt.Axes | None = None
    for row, family in enumerate(families):
        scenarios = scenario_lists[family]
        column_span = grid_columns // len(scenarios)
        family_axes: list[plt.Axes] = []
        for column in range(len(scenarios)):
            axis = figure.add_subplot(
                grid[row, column * column_span : (column + 1) * column_span],
                sharex=shared_axis,
                sharey=shared_axis,
            )
            if shared_axis is None:
                shared_axis = axis
            family_axes.append(axis)
        axes_by_family[family] = family_axes

    for row, family in enumerate(families):
        trajectories = inputs[family]["trajectories"]
        scenarios = scenario_lists[family]
        tolerance = float(inputs[family]["summary"]["settings"]["tolerance"])
        for column, (axis, scenario) in enumerate(
            zip(axes_by_family[family], scenarios, strict=True)
        ):
            frame = trajectories.loc[
                trajectories["scenario"] == scenario
            ].sort_values("sample_count")
            sample_count = frame["sample_count"].to_numpy(dtype=float)
            terms = [
                frame["external_synthetic_bound"].to_numpy(dtype=float),
                frame["external_mixture_bound"].to_numpy(dtype=float),
                frame["component_bound"].to_numpy(dtype=float),
            ]
            stacked_areas = axis.stackplot(
                sample_count,
                terms,
                colors=[
                    _COLORS["synthetic"],
                    _COLORS["mixture"],
                    _COLORS["laplace"],
                ],
                alpha=0.72,
                edgecolor="#333333",
                linewidth=0.25,
            )
            for area, hatch in zip(
                stacked_areas,
                (
                    _HATCHES["synthetic"],
                    _HATCHES["mixture"],
                    _HATCHES["laplace"],
                ),
                strict=True,
            ):
                area.set_hatch(hatch)
            axis.plot(
                sample_count,
                frame["external_certificate"],
                color=_COLORS["total"],
                label="Certificate",
            )
            axis.plot(
                sample_count,
                frame["actual_total_error"],
                color=_COLORS["actual"],
                linestyle=":",
                label="Actual error",
            )
            axis.axhline(
                tolerance,
                color=_COLORS["total"],
                linestyle="--",
                linewidth=0.9,
            )
            axis.set_xscale("log", base=2)
            axis.set_title(_SCENARIO_LABELS.get(scenario, scenario.replace("_", " ")))
            axis.grid(axis="y", color="#D7D7D7", linewidth=0.5)
            axis.tick_params(labelleft=column == 0, labelbottom=row == 1)
            if column == 0:
                axis.set_ylabel(
                    f"{_FAMILY_LABELS[family]}\nobservable error bound"
                )
    figure.supxlabel("Mixture components $M$")
    legend_handles = [
        Patch(
            facecolor=_COLORS["synthetic"],
            edgecolor="#333333",
            hatch=_HATCHES["synthetic"],
            alpha=0.72,
            label="Synthetic bias",
        ),
        Patch(
            facecolor=_COLORS["mixture"],
            edgecolor="#333333",
            hatch=_HATCHES["mixture"],
            alpha=0.72,
            label="Finite mixture",
        ),
        Patch(
            facecolor=_COLORS["laplace"],
            edgecolor="#333333",
            hatch=_HATCHES["laplace"],
            alpha=0.72,
            label="Laplace",
        ),
        Line2D([], [], color=_COLORS["total"], label="Total certificate"),
        Line2D(
            [], [], color=_COLORS["actual"], linestyle=":", label="Actual error"
        ),
        Line2D([], [], color=_COLORS["total"], linestyle="--", label="Tolerance"),
    ]
    figure.legend(
        handles=legend_handles,
        loc="outside upper center",
        ncol=6,
        frameon=False,
    )
    return _save_figure(figure, output_directory / "certificate_trajectories")


def _plot_coverage(
    inputs: dict[str, dict[str, Any]], output_directory: Path
) -> dict[str, Path]:
    labels: list[str] = []
    external_rates: list[float] = []
    external_intervals: list[list[float]] = []
    provider_rates: list[float] = []
    provider_intervals: list[list[float]] = []
    for family in ("gaussian", "logistic"):
        summaries = inputs[family]["summary"]["scenarios"]
        for scenario in _ordered_scenarios(set(summaries)):
            summary = summaries[scenario]
            labels.append(
                f"{_FAMILY_LABELS[family]}\n{_SCENARIO_LABELS.get(scenario, scenario)}"
            )
            external_rates.append(float(summary["coverage_rate"]))
            external_intervals.append(summary["coverage_wilson_95"])
            provider_rates.append(float(summary["provider_coverage_rate"]))
            provider_intervals.append(summary["provider_coverage_wilson_95"])
    positions = np.arange(len(labels), dtype=float)
    figure, axis = plt.subplots(figsize=(7.2, 2.9), constrained_layout=True)
    for offset, rates, intervals, color, marker, label in (
        (
            -0.11,
            external_rates,
            external_intervals,
            _COLORS["synthetic"],
            "o",
            "External bias bound",
        ),
        (
            0.11,
            provider_rates,
            provider_intervals,
            _COLORS["provider"],
            "D",
            "Provider audit (target gap = 0)",
        ),
    ):
        rates_array = np.asarray(rates)
        intervals_array = np.asarray(intervals)
        y_error = np.vstack(
            [rates_array - intervals_array[:, 0], intervals_array[:, 1] - rates_array]
        )
        axis.errorbar(
            positions + offset,
            rates_array,
            yerr=y_error,
            fmt=marker,
            color=color,
            capsize=2.5,
            markersize=4.5,
            label=label,
        )
    axis.axhline(0.95, color=_COLORS["total"], linestyle="--", linewidth=0.9)
    axis.text(
        len(labels) - 0.55,
        0.951,
        "Nominal 95%",
        ha="right",
        va="bottom",
        fontsize=7,
    )
    axis.set_xticks(
        positions,
        labels,
        rotation=16,
        ha="right",
        rotation_mode="anchor",
        fontsize=6.3,
    )
    axis.set_ylim(0.93, 1.005)
    axis.set_ylabel("Empirical coverage (Wilson 95% CI)")
    axis.grid(axis="y", color="#D7D7D7", linewidth=0.5)
    axis.legend(frameon=False, ncol=2, loc="lower left")
    return _save_figure(figure, output_directory / "coverage_wilson")


def _plot_budget_comparison(
    inputs: dict[str, dict[str, Any]], output_directory: Path
) -> dict[str, Path]:
    figure, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.8), constrained_layout=True, sharey=True
    )
    for axis, family in zip(axes, ("gaussian", "logistic"), strict=True):
        summaries = inputs[family]["summary"]["scenarios"]
        scenarios = _ordered_scenarios(set(summaries))
        positions = np.arange(len(scenarios), dtype=float)
        adaptive = [float(summaries[name]["mean_sample_count"]) for name in scenarios]
        oracle = [
            float(summaries[name]["oracle_mean_sample_count"]) for name in scenarios
        ]
        width = 0.34
        axis.bar(
            positions - width / 2,
            adaptive,
            width,
            color=_COLORS["synthetic"],
            edgecolor="#333333",
            linewidth=0.4,
            hatch=_HATCHES["adaptive"],
            label="Certified adaptive",
        )
        axis.bar(
            positions + width / 2,
            oracle,
            width,
            color=_COLORS["oracle"],
            edgecolor="#444444",
            linewidth=0.4,
            hatch=_HATCHES["oracle"],
            label="Oracle first crossing",
        )
        fixed_budget = float(inputs[family]["summary"]["settings"]["max_components"])
        axis.axhline(
            fixed_budget,
            color=_COLORS["total"],
            linestyle="--",
            linewidth=0.9,
            label="Fixed budget",
        )
        for position, scenario in zip(positions, scenarios, strict=True):
            stop_rate = 100.0 * float(summaries[scenario]["stop_rate"])
            oracle_stop_rate = 100.0 * float(
                summaries[scenario]["oracle_stop_rate"]
            )
            axis.text(
                position,
                11.5,
                f"{stop_rate:.0f}/{oracle_stop_rate:.0f}%",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
        axis.set_yscale("log")
        axis.set_ylim(8, fixed_budget * 1.7)
        axis.set_xticks(
            positions,
            [_SCENARIO_LABELS.get(name, name) for name in scenarios],
            rotation=18,
            ha="right",
        )
        axis.set_title(_FAMILY_LABELS[family])
        axis.set_xlabel("Scenario (labels: certified/oracle stop rate)")
        axis.grid(axis="y", color="#D7D7D7", linewidth=0.5)
    axes[0].set_ylabel("Mean mixture components (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    return _save_figure(figure, output_directory / "adaptive_budget_comparison")


def _required_fixed_time_components(
    *,
    dimension: int,
    variance_ratio: float,
    tolerance: float,
    alpha: float,
) -> int:
    lower = 1
    upper = 1
    while gaussian_location_tv_mixture_radius(
        upper,
        component_variance=1.0,
        mean_variance=variance_ratio,
        dimension=dimension,
        alpha=alpha,
        adaptive=False,
    ) > tolerance:
        upper *= 2
    while lower < upper:
        middle = (lower + upper) // 2
        radius = gaussian_location_tv_mixture_radius(
            middle,
            component_variance=1.0,
            mean_variance=variance_ratio,
            dimension=dimension,
            alpha=alpha,
            adaptive=False,
        )
        if radius <= tolerance:
            upper = middle
        else:
            lower = middle + 1
    return lower


def _plot_tv_dimension_scaling(output_directory: Path) -> dict[str, Path]:
    dimensions = np.arange(1, 21)
    tolerance = 0.20
    alpha = 0.05
    figure, axis = plt.subplots(figsize=(4.0, 2.8), constrained_layout=True)
    for variance_ratio, color, marker in (
        (0.25, _COLORS["synthetic"], "o"),
        (1.0, _COLORS["laplace"], "s"),
        (4.0, _COLORS["mixture"], "^"),
    ):
        required = [
            _required_fixed_time_components(
                dimension=int(dimension),
                variance_ratio=variance_ratio,
                tolerance=tolerance,
                alpha=alpha,
            )
            for dimension in dimensions
        ]
        axis.plot(
            dimensions,
            required,
            color=color,
            marker=marker,
            markersize=3.2,
            label=rf"$a^2/v={variance_ratio:g}$",
        )
    axis.set_yscale("log")
    axis.set_xlabel("Parameter dimension $d$")
    axis.set_ylabel(
        "Required $M$ for finite-mixture TV radius\n"
        r"$\leq 0.20$ (log scale)"
    )
    axis.set_xticks([1, 5, 10, 15, 20])
    axis.grid(color="#D7D7D7", linewidth=0.5)
    axis.legend(
        frameon=False,
        title=r"Mean/component variance ratio",
        title_fontsize=7,
        loc="upper left",
    )
    return _save_figure(figure, output_directory / "gaussian_tv_dimension_scaling")


def build_all_figures(
    results_directory: str | Path, output_directory: str | Path
) -> dict[str, dict[str, Path]]:
    """Build every paper figure from raw CSV/JSON files."""
    _configure_style()
    results_path = Path(results_directory)
    output_path = Path(output_directory)
    inputs = _read_inputs(results_path)
    return {
        "certificate_trajectories": _plot_certificate_trajectories(
            inputs, output_path
        ),
        "coverage_wilson": _plot_coverage(inputs, output_path),
        "adaptive_budget_comparison": _plot_budget_comparison(inputs, output_path),
        "gaussian_tv_dimension_scaling": _plot_tv_dimension_scaling(output_path),
    }
