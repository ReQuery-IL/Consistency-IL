"""
Experiment: Bootstrap Demo Count Sweep

Measures how many initial bootstrap demonstration episodes are needed before
online learning starts.

Bootstrap demos are generated fresh at experiment start under the experiment
result directory. This is important because train.py loads the whole demo_path
file, so changing bootstrap_episodes alone would not change the loaded demo
count.

Fixed conditions:
  demo noise      : clean, action_noise=0.0
  feedback noise  : auto_feedback_noise=0.3, noise_prob=1.0 for online methods

Sweep:
  bootstrap demo episodes = 1 / 3 / 5 / 10
"""
from __future__ import annotations

from pathlib import Path

ENVS = ["lunar_lander", "panda_pick_and_place"]
SEEDS = [42, 123, 999]
DEMO_COUNTS = [1, 3, 5, 10]

DEMO_ACTION_NOISE = 0.0
DEMO_NOISE_PROB = 1.0
FEEDBACK_NOISE = 0.3
FEEDBACK_NOISE_PROB = 1.0

METHOD_CONFIGS = [
    {
        "label": "BC",
        "bc_only": True,
        "overrides": {},
    },
    {
        "label": "ThriftyDAgger",
        "bc_only": False,
        "overrides": {"consistency_mode": "off", "requery_mode": "off"},
    },
    {
        "label": "Consistency-IL_full",
        "bc_only": False,
        "overrides": {"consistency_mode": "full", "requery_mode": "auto"},
    },
]


def _generated_demo_path(result_dir: Path, env: str, demo_count: int, seed: int) -> Path:
    return result_dir / "generated_demos" / env / f"demo_n{demo_count}_seed{seed}.pt"


def _demo_overrides(demo_count: int) -> dict:
    return {
        "bootstrap_episodes": demo_count,
        "demo_action_noise": DEMO_ACTION_NOISE,
    }


def _clean_feedback_overrides() -> dict:
    return {
        "feedback_mode": "auto",
        "auto_feedback_noise": 0.0,
        "noise_prob": 1.0,
    }


def _noisy_feedback_overrides() -> dict:
    return {
        "feedback_mode": "auto_noisy",
        "auto_feedback_noise": FEEDBACK_NOISE,
        "noise_prob": FEEDBACK_NOISE_PROB,
    }


def get_runs() -> list[dict]:
    runs = []

    for env in ENVS:
        for demo_count in DEMO_COUNTS:
            for cfg in METHOD_CONFIGS:
                for seed in SEEDS:
                    feedback_overrides = (
                        _clean_feedback_overrides()
                        if cfg["bc_only"]
                        else _noisy_feedback_overrides()
                    )
                    runs.append({
                        "label": f"{cfg['label']}__demo_n{demo_count}__{env}__seed{seed}",
                        "env": env,
                        "bc_only": cfg["bc_only"],
                        "demo_count": demo_count,
                        "seed": seed,
                        "overrides": {
                            **cfg["overrides"],
                            **_demo_overrides(demo_count),
                            **feedback_overrides,
                            "seed": seed,
                        },
                    })

    return runs


def prepare_runs(runs: list[dict], *, result_dir: Path, dry_run: bool = False) -> list[dict]:
    """Generate count-specific demo files and attach their paths."""
    prepared_runs = []
    demo_jobs = {}

    for run in runs:
        prepared = {**run, "overrides": dict(run.get("overrides", {}))}
        env = prepared["env"]
        demo_count = int(prepared["demo_count"])
        seed = int(prepared["seed"])
        demo_path = _generated_demo_path(result_dir, env, demo_count, seed)

        prepared["overrides"]["demo_path"] = str(demo_path)
        prepared_runs.append(prepared)
        demo_jobs[(env, demo_count, seed)] = demo_path

    demo_root = result_dir / "generated_demos"
    if dry_run:
        print(f"Dry run: would generate {len(demo_jobs)} demo files under {demo_root}")
        return prepared_runs

    print(f"\nPreparing {len(demo_jobs)} generated demo files under {demo_root}")
    for index, ((env, demo_count, seed), demo_path) in enumerate(sorted(demo_jobs.items()), 1):
        if demo_path.exists():
            print(f"  [{index}/{len(demo_jobs)}] exists: {demo_path}")
            continue

        print(
            f"  [{index}/{len(demo_jobs)}] collecting {env} demo_count={demo_count} "
            f"seed={seed} -> {demo_path}"
        )
        _collect_demo_file(env, demo_count=demo_count, seed=seed, out_path=demo_path)

    return prepared_runs


def _collect_demo_file(env_key: str, *, demo_count: int, seed: int, out_path: Path) -> None:
    import random

    import numpy as np
    import torch

    from envs import make_env
    from utils.expert_demos import collect_expert_demos, save_expert_demo

    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    env = make_env(env_key)
    try:
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(seed)
        try:
            env.reset(seed=seed)
        except TypeError:
            env.reset()

        train_values = dict(env.train_values)
        summary = collect_expert_demos(
            env,
            expert_fn=env.expert_fn,
            n_episodes=demo_count,
            success_threshold=train_values.get("success_threshold"),
            action_noise=DEMO_ACTION_NOISE,
            noise_prob=DEMO_NOISE_PROB,
        )
        if summary["episodes"] == 0:
            raise RuntimeError(f"no expert demo episodes collected for {env_key} n={demo_count}")

        save_expert_demo(
            summary["transitions"],
            env_id=train_values["env"],
            path=out_path,
            episode_summaries=summary["episode_summaries"],
            metadata={
                "collector": "generated_bootstrap_demo_count_sweep_v1",
                "experiment": "bootstrap_demo_count_sweep",
                "demo_count": demo_count,
                "seed": seed,
                "action_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1).tolist(),
                "action_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1).tolist(),
                "action_noise": float(DEMO_ACTION_NOISE),
                "noise_prob": float(DEMO_NOISE_PROB),
            },
        )
    finally:
        env.close()
