"""
Experiment: Demo x Feedback Noise Grid

Separates bootstrap demonstration noise from online takeover feedback noise.

Demo files are generated at experiment start under the experiment result
directory, instead of trusting pre-existing files in outputs/demos/.

Feedback levels are applied during online takeover. For this grid, noise_prob is
fixed at 1.0 so low/medium/high differ only by noise magnitude.

Per environment and seed:
  BC: 4 demo levels
  ThriftyDAgger: 4 demo levels x 4 feedback levels
  Consistency-IL_full: 4 demo levels x 4 feedback levels
"""
from __future__ import annotations

from pathlib import Path

ENVS = ["lunar_lander", "panda_pick_and_place"]
SEEDS = [42, 123, 999]

DEMO_LEVELS = [
    {"label": "clean", "demo_action_noise": 0.0, "demo_noise_prob": 1.0},
    {"label": "low", "demo_action_noise": 0.1, "demo_noise_prob": 1.0},
    {"label": "medium", "demo_action_noise": 0.3, "demo_noise_prob": 1.0},
    {"label": "high", "demo_action_noise": 0.5, "demo_noise_prob": 1.0},
]

FEEDBACK_LEVELS = [
    {"label": "clean", "feedback_mode": "auto", "auto_feedback_noise": 0.0, "noise_prob": 1.0},
    {"label": "low", "feedback_mode": "auto_noisy", "auto_feedback_noise": 0.1, "noise_prob": 1.0},
    {"label": "medium", "feedback_mode": "auto_noisy", "auto_feedback_noise": 0.3, "noise_prob": 1.0},
    {"label": "high", "feedback_mode": "auto_noisy", "auto_feedback_noise": 0.5, "noise_prob": 1.0},
]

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


DEMO_BY_LABEL = {demo["label"]: demo for demo in DEMO_LEVELS}


def _generated_demo_path(result_dir: Path, env: str, demo_label: str, seed: int) -> Path:
    return result_dir / "generated_demos" / env / f"demo_{demo_label}_seed{seed}.pt"


def _demo_overrides(demo: dict) -> dict:
    return {
        "demo_action_noise": demo["demo_action_noise"],
    }


def _feedback_overrides(feedback: dict) -> dict:
    return {
        "feedback_mode": feedback["feedback_mode"],
        "auto_feedback_noise": feedback["auto_feedback_noise"],
        "noise_prob": feedback["noise_prob"],
    }


def get_runs() -> list[dict]:
    runs = []
    clean_feedback = FEEDBACK_LEVELS[0]

    for env in ENVS:
        for demo in DEMO_LEVELS:
            for cfg in METHOD_CONFIGS:
                if cfg["bc_only"]:
                    for seed in SEEDS:
                        runs.append({
                            "label": f"{cfg['label']}__demo_{demo['label']}__{env}__seed{seed}",
                            "env": env,
                            "bc_only": cfg["bc_only"],
                            "demo_level": demo["label"],
                            "feedback_level": clean_feedback["label"],
                            "seed": seed,
                            "overrides": {
                                **cfg["overrides"],
                                **_demo_overrides(demo),
                                **_feedback_overrides(clean_feedback),
                                "seed": seed,
                            },
                        })
                    continue

                for feedback in FEEDBACK_LEVELS:
                    feedback_overrides = _feedback_overrides(feedback)
                    for seed in SEEDS:
                        runs.append({
                            "label": (
                                f"{cfg['label']}__demo_{demo['label']}"
                                f"__fb_{feedback['label']}__{env}__seed{seed}"
                            ),
                            "env": env,
                            "bc_only": cfg["bc_only"],
                            "demo_level": demo["label"],
                            "feedback_level": feedback["label"],
                            "seed": seed,
                            "overrides": {
                                **cfg["overrides"],
                                **_demo_overrides(demo),
                                **feedback_overrides,
                                "seed": seed,
                            },
                        })

    return runs


def prepare_runs(runs: list[dict], *, result_dir: Path, dry_run: bool = False) -> list[dict]:
    """Generate fresh demo files for this experiment and attach their paths."""
    prepared_runs = []
    demo_jobs = {}

    for run in runs:
        prepared = {**run, "overrides": dict(run.get("overrides", {}))}
        env = prepared["env"]
        demo_label = prepared["demo_level"]
        seed = int(prepared["seed"])
        demo_path = _generated_demo_path(result_dir, env, demo_label, seed)

        prepared["overrides"]["demo_path"] = str(demo_path)
        prepared_runs.append(prepared)
        demo_jobs[(env, demo_label, seed)] = demo_path

    demo_root = result_dir / "generated_demos"
    if dry_run:
        print(f"Dry run: would generate {len(demo_jobs)} demo files under {demo_root}")
        return prepared_runs

    print(f"\nPreparing {len(demo_jobs)} generated demo files under {demo_root}")
    for index, ((env, demo_label, seed), demo_path) in enumerate(sorted(demo_jobs.items()), 1):
        demo_cfg = DEMO_BY_LABEL[demo_label]
        if demo_path.exists():
            print(f"  [{index}/{len(demo_jobs)}] exists: {demo_path}")
            continue

        print(
            f"  [{index}/{len(demo_jobs)}] collecting {env} demo={demo_label} "
            f"seed={seed} -> {demo_path}"
        )
        _collect_demo_file(env, demo_cfg, seed=seed, out_path=demo_path)

    return prepared_runs


def _collect_demo_file(env_key: str, demo_cfg: dict, *, seed: int, out_path: Path) -> None:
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
        n_episodes = int(train_values.get("bootstrap_episodes", 5))
        summary = collect_expert_demos(
            env,
            expert_fn=env.expert_fn,
            n_episodes=n_episodes,
            success_threshold=train_values.get("success_threshold"),
            action_noise=demo_cfg["demo_action_noise"],
            noise_prob=demo_cfg["demo_noise_prob"],
        )
        if summary["episodes"] == 0:
            raise RuntimeError(f"no expert demo episodes collected for {env_key} {demo_cfg['label']}")

        save_expert_demo(
            summary["transitions"],
            env_id=train_values["env"],
            path=out_path,
            episode_summaries=summary["episode_summaries"],
            metadata={
                "collector": "generated_expert_demo_grid_v1",
                "experiment": "demo_feedback_noise_grid",
                "demo_level": demo_cfg["label"],
                "seed": seed,
                "action_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1).tolist(),
                "action_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1).tolist(),
                "action_noise": float(demo_cfg["demo_action_noise"]),
                "noise_prob": float(demo_cfg["demo_noise_prob"]),
            },
        )
    finally:
        env.close()
