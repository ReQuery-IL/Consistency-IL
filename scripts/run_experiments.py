"""
Runner for all experiment suites.

Usage:
    python scripts/run_experiments.py --experiment ablation
    python scripts/run_experiments.py --experiment noise_robustness
    python scripts/run_experiments.py --experiment bootstrap_demo_count_sweep
    python scripts/run_experiments.py --experiment demo_feedback_noise_grid
    python scripts/run_experiments.py --experiment feedback_frequency_sweep
    python scripts/run_experiments.py --experiment all
    python scripts/run_experiments.py --experiment ablation --dry_run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import experiments.ablation as ablation
import experiments.bootstrap_demo_count_sweep as bootstrap_demo_count_sweep
import experiments.demo_feedback_noise_grid as demo_feedback_noise_grid
import experiments.feedback_frequency_sweep as feedback_frequency_sweep
import experiments.noise_robustness as noise_robustness
import scripts.train as train
from utils.config import timestamp_string

RESULTS_DIR = PROJECT_ROOT / "outputs" / "experiments"

EXPERIMENT_REGISTRY = {
    "ablation": ablation.get_runs,
    "bootstrap_demo_count_sweep": bootstrap_demo_count_sweep.get_runs,
    "demo_feedback_noise_grid": demo_feedback_noise_grid.get_runs,
    "feedback_frequency_sweep": feedback_frequency_sweep.get_runs,
    "noise_robustness": noise_robustness.get_runs,
}

EXPERIMENT_MODULES = {
    "ablation": ablation,
    "bootstrap_demo_count_sweep": bootstrap_demo_count_sweep,
    "demo_feedback_noise_grid": demo_feedback_noise_grid,
    "feedback_frequency_sweep": feedback_frequency_sweep,
    "noise_robustness": noise_robustness,
}


def build_argv(run: dict, no_render: bool, no_plot: bool) -> list[str]:
    argv = ["--env", run["env"], "--no_render" if no_render else None, "--no_plot" if no_plot else None]
    argv = [a for a in argv if a is not None]
    if run.get("bc_only"):
        argv.append("--bc_only")
    for key, value in run.get("overrides", {}).items():
        argv += ["--set", f"{key}={value}"]
    return argv


def run_experiment(
    name: str,
    runs: list[dict],
    dry_run: bool,
    no_render: bool,
    no_plot: bool,
    resume_index_path: Path | None = None,
) -> None:
    print(f"\n{'='*60}")
    print(f"Experiment: {name}  ({len(runs)} runs)")
    print(f"{'='*60}")

    # Load existing index when resuming, otherwise create a new one
    if resume_index_path:
        with resume_index_path.open() as f:
            index = json.load(f)
        result_dir = resume_index_path.parent
        index_path = resume_index_path
        done_labels = {r["label"] for r in index["runs"] if r["status"] == "done"}
        print(f"Resuming from {index_path}  ({len(done_labels)} already done)")
    else:
        stamp = timestamp_string()
        result_dir = RESULTS_DIR / name / stamp
        result_dir.mkdir(parents=True, exist_ok=True)
        index_path = result_dir / "index.json"
        index = {
            "experiment_name": name,
            "started_at": stamp,
            "total_runs": len(runs),
            "runs": [],
        }
        done_labels = set()
        _write_index(index_path, index)

    prepare_runs = getattr(EXPERIMENT_MODULES[name], "prepare_runs", None)
    if prepare_runs is not None:
        runs = prepare_runs(runs, result_dir=result_dir, dry_run=dry_run)

    for i, run in enumerate(runs, 1):
        label = run["label"]
        if label in done_labels:
            print(f"\n[{i}/{len(runs)}] {label}  (skip — already done)")
            continue

        argv = build_argv(run, no_render=no_render, no_plot=no_plot)
        print(f"\n[{i}/{len(runs)}] {label}")
        print(f"  argv: {' '.join(argv)}")

        if dry_run:
            continue

        t0 = time.time()
        run_dir = None
        status = "error"
        try:
            run_dir = train.main(argv)
            status = "done"
        except Exception as e:
            print(f"  ERROR: {e}")
        elapsed = time.time() - t0

        index["runs"].append({
            "label": label,
            "run_dir": str(run_dir) if run_dir else None,
            "status": status,
            "elapsed_min": round(elapsed / 60, 1),
        })
        _write_index(index_path, index)

        if status == "done":
            print(f"  done in {elapsed/60:.1f} min  →  {run_dir}")

    index["finished_at"] = timestamp_string()
    _write_index(index_path, index)
    print(f"\nExperiment index saved to {index_path}")


def _write_index(path: Path, index: dict) -> None:
    with path.open("w") as f:
        json.dump(index, f, indent=2)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv

    parser = argparse.ArgumentParser(description="Run experiment suites")
    parser.add_argument(
        "--experiment",
        choices=[*EXPERIMENT_REGISTRY.keys(), "all"],
        default=None,
    )
    parser.add_argument("--dry_run", action="store_true", default=False)
    parser.add_argument("--no_render", action="store_true", default=True)
    parser.add_argument("--no_plot", action="store_true", default=False)
    parser.add_argument("--resume", type=str, default=None, metavar="INDEX_PATH",
                        help="Path to an existing index.json to resume from")
    args = parser.parse_args(argv)

    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"index.json not found: {resume_path}")
        with resume_path.open() as f:
            resume_index = json.load(f)
        name = resume_index["experiment_name"]
        runs = EXPERIMENT_REGISTRY[name]()
        run_experiment(name, runs, dry_run=args.dry_run, no_render=args.no_render,
                       no_plot=args.no_plot, resume_index_path=resume_path)
    else:
        if not args.experiment:
            parser.error("--experiment is required when not using --resume")
        names = list(EXPERIMENT_REGISTRY.keys()) if args.experiment == "all" else [args.experiment]
        for name in names:
            runs = EXPERIMENT_REGISTRY[name]()
            run_experiment(name, runs, dry_run=args.dry_run, no_render=args.no_render, no_plot=args.no_plot)

    print("\nAll experiments finished.")


if __name__ == "__main__":
    main()
