"""
Visualize experiment results from experiments/results/<name>/<timestamp>/index.json.

Usage:
    # Latest run of an experiment
    python experiments/analyze.py --experiment ablation
    python experiments/analyze.py --experiment noise_robustness
    python experiments/analyze.py --experiment demo_feedback_noise_grid
    python experiments/analyze.py --experiment feedback_frequency_sweep
    python experiments/analyze.py --experiment bootstrap_demo_count_sweep

    # Specific run
    python experiments/analyze.py --experiment ablation --timestamp 20260421_180723
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "outputs" / "experiments"

LEGACY_NOISE_ORDER = ["clean", "low", "medium", "high"]
LEVEL_ORDER = ["low", "medium", "high"]
GRID_LEVEL_ORDER = ["clean", "low", "medium", "high"]
FEEDBACK_PROB_ORDER = [0.25, 0.50, 0.75, 1.00]
FEEDBACK_PROB_LABEL_VALUES = {
    "p025": 0.25,
    "p050": 0.50,
    "p075": 0.75,
    "p100": 1.00,
}
DEMO_COUNT_ORDER = [1, 3, 5, 10]
METRICS = [
    ("autonomous_success_rate", "Success Rate"),
    ("autonomous_return_mean",  "Mean Return"),
    ("total_expert_steps",      "Total Expert Steps"),
]
METHOD_ORDER = [
    "BC",
    "ThriftyDAgger",
    "Consistency-IL_similarity_only",
    "Consistency-IL_no_requery",
    "Consistency-IL_full",
    "Consistency-IL",
]
METHOD_COLORS = {
    "BC":                           "#7f7f7f",
    "ThriftyDAgger":                "#1f77b4",
    "Consistency-IL":               "#d62728",
    "Consistency-IL_similarity_only": "#ff7f0e",
    "Consistency-IL_no_requery":    "#2ca02c",
    "Consistency-IL_full":          "#d62728",
}
METHOD_DISPLAY_LABELS = {
    "BC": "BC",
    "ThriftyDAgger": "ThriftyDAgger",
    "Consistency-IL": "Consistency-IL",
    "Consistency-IL_similarity_only": "Similarity only",
    "Consistency-IL_no_requery": "No requery",
    "Consistency-IL_full": "Full",
}


# ── Data loading ──────────────────────────────────────────────────────────────

def list_available(experiment: str) -> list[Path]:
    exp_dir = RESULTS_DIR / experiment
    if not exp_dir.exists():
        return []
    return sorted(p for p in exp_dir.iterdir() if (p / "index.json").exists())


def load_index(experiment: str, timestamp: str | None) -> tuple[dict, Path]:
    exp_dir = RESULTS_DIR / experiment
    if not exp_dir.exists():
        raise FileNotFoundError(f"No results for experiment '{experiment}' at {exp_dir}")

    available = list_available(experiment)
    if not available:
        raise FileNotFoundError(f"No completed runs found under {exp_dir}")

    if timestamp:
        target = exp_dir / timestamp
        if not (target / "index.json").exists():
            raise FileNotFoundError(f"No index.json at {target}")
    elif len(available) == 1:
        target = available[0]
    else:
        print(f"Multiple runs found for '{experiment}'. Specify --timestamp:\n")
        for p in available:
            idx_path = p / "index.json"
            with idx_path.open() as f:
                idx = json.load(f)
            done = sum(1 for r in idx.get("runs", []) if r["status"] == "done")
            total = idx.get("total_runs", "?")
            print(f"  {p.name}  ({done}/{total} done)")
        sys.exit(1)

    with (target / "index.json").open() as f:
        return json.load(f), target


def load_summaries(index: dict) -> pd.DataFrame:
    records = []
    missing_summaries = []
    method_mismatches = []
    for run in index["runs"]:
        if run["status"] != "done" or not run["run_dir"]:
            continue
        summary_path = _summary_path_for_run(run)
        if not summary_path.exists():
            missing_summaries.append((run["label"], summary_path))
            continue
        with summary_path.open() as f:
            s = json.load(f)
        # Trust the experiment index label over the summary payload. Older runs
        # can contain stale method_variant values if two runs reused a timestamped
        # output directory.
        label_method_variant = _parse_method_variant(run["label"])
        label_method_family = _method_family(label_method_variant)
        summary_method = s.get("method")
        if summary_method is not None and summary_method != label_method_family:
            method_mismatches.append((run["label"], summary_path, summary_method))
            continue

        s["label"] = run["label"]
        s["method_variant"] = label_method_variant
        s["method_family"] = _method_family(s["method_variant"])
        s["method"] = s["method_family"]
        s["elapsed_min"] = run.get("elapsed_min")
        s.update(_parse_noise_axes(run["label"]))
        if "noise_prob" not in s and "feedback_prob_level" in s:
            prob = FEEDBACK_PROB_LABEL_VALUES.get(str(s["feedback_prob_level"]))
            if prob is not None:
                s["noise_prob"] = prob
        if "demo_count" not in s and str(s.get("demo_level", "")).startswith("n"):
            s["demo_count"] = int(str(s["demo_level"]).removeprefix("n"))
        records.append(s)
    if not records:
        _print_load_warnings(missing_summaries, method_mismatches)
        raise ValueError(
            "No readable completed summaries found. "
            "Check that outputs/runs was copied with the experiment index."
        )
    _print_load_warnings(missing_summaries, method_mismatches)
    return pd.DataFrame(records)


def _summary_path_for_run(run: dict) -> Path:
    run_dir = Path(run["run_dir"])
    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        return summary_path

    relocated = _relocate_outputs_path(run_dir)
    if relocated is not None and (relocated / "summary.json").exists():
        return relocated / "summary.json"
    return summary_path


def _relocate_outputs_path(path: Path) -> Path | None:
    try:
        outputs_idx = path.parts.index("outputs")
    except ValueError:
        return None
    return PROJECT_ROOT / "outputs" / Path(*path.parts[outputs_idx + 1 :])


def _print_load_warnings(
    missing_summaries: list[tuple[str, Path]],
    method_mismatches: list[tuple[str, Path, str]],
) -> None:
    for label, summary_path, summary_method in method_mismatches:
        print(
            "  WARNING: skipping method mismatch: "
            f"{label} points to {summary_path} "
            f"(summary method={summary_method!r})"
        )
    if missing_summaries:
        print(f"  WARNING: missing {len(missing_summaries)} summary.json files")
        for label, summary_path in missing_summaries[:5]:
            print(f"    {label}: {summary_path}")
        if len(missing_summaries) > 5:
            print(f"    ... {len(missing_summaries) - 5} more")


def _parse_method_variant(label: str) -> str:
    return label.split("__", 1)[0]


def _method_family(method_variant: str) -> str:
    if method_variant.startswith("Consistency-IL"):
        return "Consistency-IL"
    return method_variant


def _parse_noise_axes(label: str) -> dict:
    parts = label.split("__")
    parsed: dict[str, str] = {}

    if len(parts) >= 2 and parts[1] in LEGACY_NOISE_ORDER:
        parsed["noise_schema"] = "legacy"
        parsed["noise_level"] = parts[1]
        return parsed

    for token in parts[1:-1]:
        if token.startswith("demo_n"):
            parsed["demo_count"] = int(token.removeprefix("demo_n"))
            parsed["demo_level"] = token.removeprefix("demo_")
        elif token.startswith("demo_"):
            parsed["demo_level"] = token.removeprefix("demo_")
        elif token.startswith("fb_noise_"):
            parsed["feedback_noise_level"] = token.removeprefix("fb_noise_")
        elif token.startswith("fb_prob_"):
            parsed["feedback_prob_level"] = token.removeprefix("fb_prob_")
        elif token.startswith("fb_"):
            parsed["feedback_level"] = token.removeprefix("fb_")

    if parsed:
        parsed["noise_schema"] = "factored"

    return parsed


# ── Plot helpers ──────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: Path, title: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


def _method_order(methods: list[str]) -> list[str]:
    known = [m for m in METHOD_ORDER if m in methods]
    extra = [m for m in methods if m not in METHOD_ORDER]
    return known + extra


def _method_label(method: str) -> str:
    return METHOD_DISPLAY_LABELS.get(method, method)


def _format_axis_number(value: float) -> str:
    return f"{value:g}"


def _plot_metric_lines(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    x_col: str,
    x_values: list,
    x_label: str,
    prefix: str,
    title_prefix: str,
) -> None:
    envs = sorted(df["env"].unique())
    methods = _method_order(df["method"].unique().tolist())

    for metric_key, metric_label in METRICS:
        if metric_key not in df.columns or x_col not in df.columns:
            continue

        fig, axes = plt.subplots(1, len(envs), figsize=(5.8 * len(envs), 4), sharey=False)
        if len(envs) == 1:
            axes = [axes]

        for ax, env in zip(axes, envs):
            sub = df[df["env"] == env]
            for method in methods:
                msub = sub[sub["method"] == method]
                if msub.empty:
                    continue
                means, stds = [], []
                for x in x_values:
                    vals = msub[msub[x_col] == x][metric_key].dropna()
                    means.append(vals.mean() if not vals.empty else np.nan)
                    stds.append(vals.std() if len(vals) > 1 else 0.0)
                means = np.asarray(means, dtype=float)
                stds = np.asarray(stds, dtype=float)
                color = METHOD_COLORS.get(method, "#aaaaaa")
                ax.plot(x_values, means, marker="o", label=_method_label(method), color=color)
                ax.fill_between(x_values, means - stds, means + stds, alpha=0.15, color=color)

            ax.set_xticks(x_values)
            ax.set_xticklabels([_format_axis_number(x) for x in x_values])
            ax.set_title(env.replace("_", " "), fontsize=10)
            ax.set_xlabel(x_label)
            ax.set_ylabel(metric_label)
            if metric_key == "autonomous_success_rate":
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.legend(fontsize=8)
            ax.grid(linestyle="--", alpha=0.4)

        fig.suptitle(f"{title_prefix} — {metric_label}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        _save(fig, out_dir / f"{prefix}_{metric_key}.png", metric_label)


# ── Ablation plots ────────────────────────────────────────────────────────────

def plot_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    print("\n[Ablation] Generating plots...")
    envs    = sorted(df["env"].unique())
    method_col = "method_variant" if "method_variant" in df.columns else "method"
    methods = _method_order(df[method_col].unique().tolist())
    metrics = [
        ("autonomous_success_rate", "Success Rate"),
        ("autonomous_return_mean",  "Mean Return"),
        ("total_expert_steps",      "Total Expert Steps"),
    ]

    for metric_key, metric_label in metrics:
        if metric_key not in df.columns:
            continue
        fig, axes = plt.subplots(1, len(envs), figsize=(5 * len(envs), 4), sharey=False)
        if len(envs) == 1:
            axes = [axes]

        for ax, env in zip(axes, envs):
            sub = df[df["env"] == env]
            means, stds, labels, colors = [], [], [], []
            for m in methods:
                vals = sub[sub[method_col] == m][metric_key].dropna()
                if vals.empty:
                    continue
                means.append(vals.mean())
                stds.append(vals.std())
                labels.append(_method_label(m))
                colors.append(METHOD_COLORS.get(m, "#aaaaaa"))

            x = np.arange(len(labels))
            bars = ax.bar(x, means, yerr=stds, capsize=4,
                          color=colors, alpha=0.85, error_kw={"elinewidth": 1.2})
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
            ax.set_title(env.replace("_", " "), fontsize=10)
            ax.set_ylabel(metric_label)
            if metric_key == "autonomous_success_rate":
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.grid(axis="y", linestyle="--", alpha=0.4)

        fig.suptitle(f"Ablation — {metric_label}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        _save(fig, out_dir / f"ablation_{metric_key}.png", metric_label)

    _plot_segment_stats(df, out_dir, prefix="ablation", method_col=method_col)


def _plot_segment_stats(df: pd.DataFrame, out_dir: Path, prefix: str, method_col: str = "method") -> None:
    stat_cols = ["final_segments_accepted", "final_segments_discarded",
                 "final_segments_corrected", "final_segments_relabeled"]
    present = [c for c in stat_cols if c in df.columns]
    if not present:
        return

    envs    = sorted(df["env"].unique())
    methods = _method_order(df[method_col].unique().tolist())
    fig, axes = plt.subplots(1, len(envs), figsize=(6 * len(envs), 4), sharey=False)
    if len(envs) == 1:
        axes = [axes]

    bar_labels = [c.replace("final_segments_", "") for c in present]
    bar_colors = ["#2ca02c", "#d62728", "#ff7f0e", "#9467bd"]

    for ax, env in zip(axes, envs):
        sub = df[df["env"] == env]
        env_methods = [m for m in methods if not sub[sub[method_col] == m].empty]
        x = np.arange(len(env_methods))
        width = 0.8 / len(present)
        for i, (col, label, color) in enumerate(zip(present, bar_labels, bar_colors)):
            vals = [sub[sub[method_col] == m][col].mean() for m in env_methods]
            offset = (i - len(present) / 2 + 0.5) * width
            ax.bar(x + offset, vals, width=width * 0.9, label=label, color=color, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([_method_label(m) for m in env_methods], rotation=25, ha="right", fontsize=8)
        ax.set_title(env.replace("_", " "), fontsize=10)
        ax.set_ylabel("Segment count")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Segment Filter Statistics", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, out_dir / f"{prefix}_segment_stats.png", "Segment Stats")


# ── Noise robustness plots ────────────────────────────────────────────────────

def plot_noise_robustness(df: pd.DataFrame, out_dir: Path) -> None:
    print("\n[Noise Robustness] Generating plots...")
    schema = df.get("noise_schema")
    if schema is None:
        print("  WARNING: noise metadata not found in data, skipping.")
        return

    if "factored" in schema.dropna().unique():
        _plot_noise_robustness_factored(df, out_dir)
    elif "legacy" in schema.dropna().unique():
        _plot_noise_robustness_legacy(df, out_dir)
    else:
        print("  WARNING: unrecognized noise metadata, skipping.")


def _plot_noise_robustness_legacy(df: pd.DataFrame, out_dir: Path) -> None:
    if "noise_level" not in df.columns:
        print("  WARNING: noise_level not found in data, skipping.")
        return

    envs    = sorted(df["env"].unique())
    methods = _method_order(df["method"].unique().tolist())
    noise_levels = [n for n in LEGACY_NOISE_ORDER if n in df["noise_level"].unique()]

    metrics = [
        ("autonomous_success_rate", "Success Rate"),
        ("autonomous_return_mean",  "Mean Return"),
        ("total_expert_steps",      "Total Expert Steps"),
    ]

    for metric_key, metric_label in metrics:
        if metric_key not in df.columns:
            continue
        fig, axes = plt.subplots(1, len(envs), figsize=(5 * len(envs), 4), sharey=False)
        if len(envs) == 1:
            axes = [axes]

        for ax, env in zip(axes, envs):
            sub = df[df["env"] == env]
            for method in methods:
                msub = sub[sub["method"] == method]
                means, stds = [], []
                for nl in noise_levels:
                    vals = msub[msub["noise_level"] == nl][metric_key].dropna()
                    means.append(vals.mean() if not vals.empty else np.nan)
                    stds.append(vals.std() if not vals.empty else 0.0)
                means, stds = np.array(means), np.array(stds)
                x = np.arange(len(noise_levels))
                color = METHOD_COLORS.get(method, "#aaaaaa")
                ax.plot(x, means, marker="o", label=method, color=color)
                ax.fill_between(x, means - stds, means + stds, alpha=0.15, color=color)

            ax.set_xticks(np.arange(len(noise_levels)))
            ax.set_xticklabels(noise_levels)
            ax.set_title(env.replace("_", " "), fontsize=10)
            ax.set_xlabel("Noise Level")
            ax.set_ylabel(metric_label)
            if metric_key == "autonomous_success_rate":
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.legend(fontsize=8)
            ax.grid(linestyle="--", alpha=0.4)

        fig.suptitle(f"Noise Robustness — {metric_label}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        _save(fig, out_dir / f"noise_robustness_{metric_key}.png", metric_label)

    _plot_segment_stats(df, out_dir, prefix="noise_robustness")


def _plot_noise_robustness_factored(df: pd.DataFrame, out_dir: Path) -> None:
    if "demo_level" not in df.columns:
        print("  WARNING: demo_level not found in data, skipping.")
        return

    envs = sorted(df["env"].unique())
    methods = _method_order(df["method"].unique().tolist())
    demo_levels = [level for level in LEVEL_ORDER if level in df["demo_level"].dropna().unique()]
    feedback_noise_levels = LEVEL_ORDER
    feedback_prob_levels = LEVEL_ORDER

    metrics = [
        ("autonomous_success_rate", "Success Rate"),
        ("autonomous_return_mean",  "Mean Return"),
        ("total_expert_steps",      "Total Expert Steps"),
    ]

    for env in envs:
        env_df = df[df["env"] == env]
        env_tag = env.replace("-", "_")

        for metric_key, metric_label in metrics:
            if metric_key not in env_df.columns:
                continue

            fig, axes = plt.subplots(
                len(demo_levels),
                len(methods),
                figsize=(4.2 * len(methods), 3.3 * len(demo_levels)),
                squeeze=False,
            )

            grids = []
            for demo_level in demo_levels:
                for method in methods:
                    grids.append(
                        _build_factored_metric_grid(
                            env_df,
                            method=method,
                            demo_level=demo_level,
                            metric_key=metric_key,
                            feedback_noise_levels=feedback_noise_levels,
                            feedback_prob_levels=feedback_prob_levels,
                        )
                    )

            valid_arrays = [g[~np.isnan(g)] for g in grids if np.any(~np.isnan(g))]
            valid_values = np.concatenate(valid_arrays) if valid_arrays else np.array([])
            if metric_key == "autonomous_success_rate":
                vmin, vmax = 0.0, 1.0
            elif valid_values.size:
                vmin = float(valid_values.min())
                vmax = float(valid_values.max())
                if np.isclose(vmin, vmax):
                    vmax = vmin + 1e-6
            else:
                vmin, vmax = 0.0, 1.0

            image = None
            for row, demo_level in enumerate(demo_levels):
                for col, method in enumerate(methods):
                    ax = axes[row][col]
                    grid = _build_factored_metric_grid(
                        env_df,
                        method=method,
                        demo_level=demo_level,
                        metric_key=metric_key,
                        feedback_noise_levels=feedback_noise_levels,
                        feedback_prob_levels=feedback_prob_levels,
                    )
                    image = ax.imshow(grid, aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
                    _annotate_heatmap(ax, grid, metric_key, vmin=vmin, vmax=vmax)
                    ax.set_xticks(np.arange(len(feedback_prob_levels)))
                    ax.set_xticklabels(feedback_prob_levels)
                    ax.set_yticks(np.arange(len(feedback_noise_levels)))
                    ax.set_yticklabels(feedback_noise_levels)
                    if row == 0:
                        ax.set_title(method, fontsize=10)
                    if col == 0:
                        ax.set_ylabel(f"Demo: {demo_level}\nFeedback noise")
                    if row == len(demo_levels) - 1:
                        ax.set_xlabel("Feedback prob")

            fig.suptitle(
                f"Noise Robustness — {metric_label} — {env.replace('_', ' ')}",
                fontsize=12,
                fontweight="bold",
            )
            if image is not None:
                fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.9)
            fig.tight_layout()
            _save(fig, out_dir / f"noise_robustness_{metric_key}_{env_tag}.png", metric_label)

    _plot_segment_stats(df, out_dir, prefix="noise_robustness")


def plot_demo_feedback_noise_grid(df: pd.DataFrame, out_dir: Path) -> None:
    print("\n[Demo x Feedback Noise Grid] Generating plots...")
    required = {"demo_level", "feedback_level"}
    if not required.issubset(df.columns):
        print("  WARNING: demo/feedback metadata not found in data, skipping.")
        return

    envs = sorted(df["env"].unique())
    methods = _method_order(df["method"].unique().tolist())
    demo_levels = [level for level in GRID_LEVEL_ORDER if level in df["demo_level"].dropna().unique()]
    feedback_levels = [level for level in GRID_LEVEL_ORDER if level in df["feedback_level"].dropna().unique()]

    for env in envs:
        env_df = df[df["env"] == env]
        env_tag = env.replace("-", "_")

        for metric_key, metric_label in METRICS:
            if metric_key not in env_df.columns:
                continue

            grids = [
                _build_demo_feedback_grid(
                    env_df,
                    method=method,
                    metric_key=metric_key,
                    demo_levels=demo_levels,
                    feedback_levels=feedback_levels,
                )
                for method in methods
            ]
            vmin, vmax = _metric_color_limits(metric_key, grids)

            fig, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.8), squeeze=False)
            image = None
            for col, (method, grid) in enumerate(zip(methods, grids)):
                ax = axes[0][col]
                image = ax.imshow(grid, aspect="auto", vmin=vmin, vmax=vmax, cmap="viridis")
                _annotate_heatmap(ax, grid, metric_key, vmin=vmin, vmax=vmax)
                ax.set_xticks(np.arange(len(feedback_levels)))
                ax.set_xticklabels(feedback_levels)
                ax.set_yticks(np.arange(len(demo_levels)))
                ax.set_yticklabels(demo_levels)
                ax.set_title(_method_label(method), fontsize=10)
                ax.set_xlabel("Feedback noise")
                if col == 0:
                    ax.set_ylabel("Demo noise")

            fig.suptitle(
                f"Demo x Feedback Noise — {metric_label} — {env.replace('_', ' ')}",
                fontsize=12,
                fontweight="bold",
            )
            if image is not None:
                fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.9)
            fig.tight_layout()
            _save(fig, out_dir / f"demo_feedback_noise_grid_{metric_key}_{env_tag}.png", metric_label)

    _plot_segment_stats(df, out_dir, prefix="demo_feedback_noise_grid")
    plot_training_curves(df, out_dir, "demo_feedback_noise_grid")


def _build_demo_feedback_grid(
    df: pd.DataFrame,
    *,
    method: str,
    metric_key: str,
    demo_levels: list[str],
    feedback_levels: list[str],
) -> np.ndarray:
    grid = np.full((len(demo_levels), len(feedback_levels)), np.nan, dtype=float)
    subset = df[df["method"] == method]

    for row, demo_level in enumerate(demo_levels):
        demo_subset = subset[subset["demo_level"] == demo_level]
        if demo_subset.empty:
            continue

        if method == "BC":
            vals = demo_subset[metric_key].dropna()
            if not vals.empty:
                grid[row, :] = float(vals.mean())
            continue

        for col, feedback_level in enumerate(feedback_levels):
            vals = demo_subset[demo_subset["feedback_level"] == feedback_level][metric_key].dropna()
            if not vals.empty:
                grid[row, col] = float(vals.mean())

    return grid


def plot_feedback_frequency_sweep(df: pd.DataFrame, out_dir: Path) -> None:
    print("\n[Feedback Frequency Sweep] Generating plots...")
    if "noise_prob" not in df.columns and "feedback_prob_level" in df.columns:
        df = df.copy()
        df["noise_prob"] = df["feedback_prob_level"].map(FEEDBACK_PROB_LABEL_VALUES)
    if "noise_prob" not in df.columns or "demo_level" not in df.columns:
        print("  WARNING: feedback frequency metadata not found in data, skipping.")
        return

    df = df.copy()
    df["noise_prob"] = pd.to_numeric(df["noise_prob"], errors="coerce")
    demo_levels = [level for level in GRID_LEVEL_ORDER if level in df["demo_level"].dropna().unique()]
    if not demo_levels:
        demo_levels = sorted(df["demo_level"].dropna().unique().tolist())

    envs = sorted(df["env"].unique())
    methods = _method_order(df["method"].unique().tolist())

    for metric_key, metric_label in METRICS:
        if metric_key not in df.columns:
            continue

        fig, axes = plt.subplots(
            len(envs),
            len(demo_levels),
            figsize=(5.2 * len(demo_levels), 3.8 * len(envs)),
            squeeze=False,
            sharex=True,
            sharey=False,
        )

        for row, env in enumerate(envs):
            for col, demo_level in enumerate(demo_levels):
                ax = axes[row][col]
                sub = df[(df["env"] == env) & (df["demo_level"] == demo_level)]

                for method in methods:
                    msub = sub[sub["method"] == method]
                    if msub.empty:
                        continue
                    color = METHOD_COLORS.get(method, "#aaaaaa")

                    if method == "BC":
                        vals = msub[metric_key].dropna()
                        if vals.empty:
                            continue
                        baseline = float(vals.mean())
                        ax.axhline(
                            baseline,
                            color=color,
                            linestyle="--",
                            linewidth=1.5,
                            label=_method_label(method),
                        )
                        continue

                    means, stds = [], []
                    for prob in FEEDBACK_PROB_ORDER:
                        vals = msub[np.isclose(msub["noise_prob"], prob)][metric_key].dropna()
                        means.append(vals.mean() if not vals.empty else np.nan)
                        stds.append(vals.std() if len(vals) > 1 else 0.0)
                    means = np.asarray(means, dtype=float)
                    stds = np.asarray(stds, dtype=float)
                    ax.plot(FEEDBACK_PROB_ORDER, means, marker="o", label=_method_label(method), color=color)
                    ax.fill_between(FEEDBACK_PROB_ORDER, means - stds, means + stds, alpha=0.15, color=color)

                ax.set_title(f"{env.replace('_', ' ')} | demo: {demo_level}", fontsize=10)
                ax.set_xticks(FEEDBACK_PROB_ORDER)
                ax.set_xticklabels([_format_axis_number(x) for x in FEEDBACK_PROB_ORDER])
                ax.set_xlabel("Feedback noise probability")
                ax.set_ylabel(metric_label)
                if metric_key == "autonomous_success_rate":
                    ax.set_ylim(0, 1)
                    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
                ax.legend(fontsize=8)
                ax.grid(linestyle="--", alpha=0.4)

        fig.suptitle(f"Feedback Frequency Sweep — {metric_label}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        _save(fig, out_dir / f"feedback_frequency_sweep_{metric_key}.png", metric_label)

    _plot_segment_stats(df, out_dir, prefix="feedback_frequency_sweep")
    plot_training_curves(df, out_dir, "feedback_frequency_sweep")


def plot_bootstrap_demo_count_sweep(df: pd.DataFrame, out_dir: Path) -> None:
    print("\n[Bootstrap Demo Count Sweep] Generating plots...")
    if "demo_count" not in df.columns:
        if "bootstrap_episodes" not in df.columns:
            print("  WARNING: demo count metadata not found in data, skipping.")
            return
        df = df.copy()
        df["demo_count"] = df["bootstrap_episodes"]

    df = df.copy()
    df["demo_count"] = pd.to_numeric(df["demo_count"], errors="coerce")
    demo_counts = [count for count in DEMO_COUNT_ORDER if count in set(df["demo_count"].dropna().astype(int))]
    if not demo_counts:
        demo_counts = sorted(df["demo_count"].dropna().astype(int).unique().tolist())

    _plot_metric_lines(
        df,
        out_dir,
        x_col="demo_count",
        x_values=demo_counts,
        x_label="Bootstrap demo episodes",
        prefix="bootstrap_demo_count_sweep",
        title_prefix="Bootstrap Demo Count Sweep",
    )
    _plot_segment_stats(df, out_dir, prefix="bootstrap_demo_count_sweep")
    plot_training_curves(df, out_dir, "bootstrap_demo_count_sweep")


def _metric_color_limits(metric_key: str, grids: list[np.ndarray]) -> tuple[float, float]:
    valid_arrays = [grid[~np.isnan(grid)] for grid in grids if np.any(~np.isnan(grid))]
    valid_values = np.concatenate(valid_arrays) if valid_arrays else np.array([])
    if metric_key == "autonomous_success_rate":
        return 0.0, 1.0
    if valid_values.size:
        vmin = float(valid_values.min())
        vmax = float(valid_values.max())
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        return vmin, vmax
    return 0.0, 1.0


def _build_factored_metric_grid(
    df: pd.DataFrame,
    *,
    method: str,
    demo_level: str,
    metric_key: str,
    feedback_noise_levels: list[str],
    feedback_prob_levels: list[str],
) -> np.ndarray:
    grid = np.full((len(feedback_noise_levels), len(feedback_prob_levels)), np.nan, dtype=float)
    subset = df[(df["method"] == method) & (df["demo_level"] == demo_level)]

    if subset.empty:
        return grid

    if method == "BC":
        vals = subset[metric_key].dropna()
        if not vals.empty:
            grid[:] = float(vals.mean())
        return grid

    for row, feedback_noise_level in enumerate(feedback_noise_levels):
        for col, feedback_prob_level in enumerate(feedback_prob_levels):
            vals = subset[
                (subset["feedback_noise_level"] == feedback_noise_level)
                & (subset["feedback_prob_level"] == feedback_prob_level)
            ][metric_key].dropna()
            if not vals.empty:
                grid[row, col] = float(vals.mean())

    return grid


def _annotate_heatmap(
    ax,
    grid: np.ndarray,
    metric_key: str,
    *,
    vmin: float,
    vmax: float,
) -> None:
    midpoint = (vmin + vmax) / 2.0
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            value = grid[row, col]
            if np.isnan(value):
                label = "-"
                color = "black"
            else:
                label = _format_heatmap_value(metric_key, value)
                color = "white" if value >= midpoint else "black"
            ax.text(col, row, label, ha="center", va="center", fontsize=8, color=color)


def _format_heatmap_value(metric_key: str, value: float) -> str:
    if metric_key == "autonomous_success_rate":
        return f"{value:.2f}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


# ── Training curve plots ──────────────────────────────────────────────────────

def plot_training_curves(df: pd.DataFrame, out_dir: Path, experiment: str) -> None:
    print("\n[Training Curves] Generating plots...")
    envs    = sorted(df["env"].unique())
    method_col = "method_variant" if experiment == "ablation" and "method_variant" in df.columns else "method"
    # BC has no online training loop so exclude it from training curves
    methods = _method_order([m for m in df[method_col].unique() if m != "BC"])

    for env in envs:
        sub = df[df["env"] == env]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        for metric_key, ax, ylabel in [
            ("success_rates",  axes[0], "Success Rate"),
            ("returns",        axes[1], "Mean Return"),
        ]:
            for method in methods:
                msub = sub[sub[method_col] == method]
                curves = [row["history"][metric_key]
                          for _, row in msub.iterrows()
                          if isinstance(row.get("history"), dict) and metric_key in row["history"]]
                if not curves:
                    continue
                max_len = max(len(c) for c in curves)
                padded = np.array([c + [np.nan] * (max_len - len(c)) for c in curves])
                mean = np.nanmean(padded, axis=0)
                std  = np.nanstd(padded, axis=0)
                x    = np.arange(1, len(mean) + 1)
                color = METHOD_COLORS.get(method, "#aaaaaa")
                ax.plot(x, mean, label=_method_label(method), color=color)
                ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)

            ax.set_xlabel("Iteration")
            ax.set_ylabel(ylabel)
            if metric_key == "success_rates":
                ax.set_ylim(0, 1)
                ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
            ax.legend(fontsize=8)
            ax.grid(linestyle="--", alpha=0.4)

        fig.suptitle(f"Training Curves — {env.replace('_', ' ')}", fontsize=12, fontweight="bold")
        fig.tight_layout()
        env_tag = env.replace("-", "_")
        _save(fig, out_dir / f"training_curves_{env_tag}.png", "Training Curves")


# ── Entry point ───────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description="Visualize experiment results")
    parser.add_argument(
        "--experiment",
        choices=[
            "ablation",
            "noise_robustness",
            "demo_feedback_noise_grid",
            "feedback_frequency_sweep",
            "bootstrap_demo_count_sweep",
        ],
        required=True,
    )
    parser.add_argument("--timestamp", type=str, default=None,
                        help="Result timestamp to analyze (required when multiple runs exist)")
    args = parser.parse_args(argv)

    index, result_dir = load_index(args.experiment, args.timestamp)
    print(f"Loading results from {result_dir}")
    print(f"  {index['total_runs']} total runs, "
          f"{sum(1 for r in index['runs'] if r['status'] == 'done')} completed")

    df = load_summaries(index)
    print(f"  Loaded {len(df)} summaries\n")

    if args.experiment == "ablation":
        plot_ablation(df, result_dir)
        plot_training_curves(df, result_dir, args.experiment)
    elif args.experiment == "noise_robustness":
        plot_noise_robustness(df, result_dir)
        plot_training_curves(df, result_dir, args.experiment)
    elif args.experiment == "demo_feedback_noise_grid":
        plot_demo_feedback_noise_grid(df, result_dir)
    elif args.experiment == "feedback_frequency_sweep":
        plot_feedback_frequency_sweep(df, result_dir)
    elif args.experiment == "bootstrap_demo_count_sweep":
        plot_bootstrap_demo_count_sweep(df, result_dir)

    print(f"\nAll plots saved to {result_dir}")


if __name__ == "__main__":
    main()
