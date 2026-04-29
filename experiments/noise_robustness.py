"""
Experiment 2: Noise Robustness
Compares BC, ThriftyDAgger, and Consistency-IL (full) across factored demo and
feedback noise settings.

Bootstrap demos are generated once at experiment start for each environment and
demo noise level, then reused by every run with the same demo setting. This keeps
the experiment reproducible without relying on pre-existing files in outputs/demos.

Online methods additionally sweep takeover noise magnitude and noise application
probability independently. Seeds are intentionally omitted to keep the run count
manageable.
"""
from __future__ import annotations

from pathlib import Path

ENVS = ["lunar_lander", "panda_pick_and_place"]
DEMO_SEED = 42

DEMO_LEVELS = [
    {"label": "low", "demo_action_noise": 0.1, "demo_noise_prob": 1.0},
    {"label": "medium", "demo_action_noise": 0.3, "demo_noise_prob": 1.0},
    {"label": "high", "demo_action_noise": 0.5, "demo_noise_prob": 1.0},
]

FEEDBACK_NOISE_LEVELS = [
    {"label": "low", "auto_feedback_noise": 0.1},
    {"label": "medium", "auto_feedback_noise": 0.3},
    {"label": "high", "auto_feedback_noise": 0.5},
]

FEEDBACK_PROB_LEVELS = [
    {"label": "low", "noise_prob": 0.5},
    {"label": "medium", "noise_prob": 0.7},
    {"label": "high", "noise_prob": 1.0},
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


def _generated_demo_path(result_dir: Path, env: str, demo_label: str) -> Path:
    return result_dir / "generated_demos" / env / f"noise_expert_demo_{demo_label}.pt"


def get_runs() -> list[dict]:
    runs = []
    for env in ENVS:
        for demo in DEMO_LEVELS:
            demo_overrides = {
                "demo_action_noise": demo["demo_action_noise"],
            }
            for cfg in METHOD_CONFIGS:
                if cfg["bc_only"]:
                    # BC never enters the online takeover loop, so feedback noise
                    # settings would be redundant duplicate runs.
                    runs.append({
                        "label": f"{cfg['label']}__demo_{demo['label']}__{env}",
                        "env": env,
                        "bc_only": cfg["bc_only"],
                        "demo_level": demo["label"],
                        "overrides": {
                            **cfg["overrides"],
                            **demo_overrides,
                            "feedback_mode": "auto",
                            "auto_feedback_noise": 0.0,
                            "noise_prob": 1.0,
                        },
                    })
                    continue

                for feedback_noise in FEEDBACK_NOISE_LEVELS:
                    for feedback_prob in FEEDBACK_PROB_LEVELS:
                        noise_overrides = {
                            "feedback_mode": "auto_noisy",
                            "auto_feedback_noise": feedback_noise["auto_feedback_noise"],
                            "noise_prob": feedback_prob["noise_prob"],
                        }
                        runs.append({
                            "label": (
                                f"{cfg['label']}__demo_{demo['label']}"
                                f"__fb_noise_{feedback_noise['label']}"
                                f"__fb_prob_{feedback_prob['label']}__{env}"
                            ),
                            "env": env,
                            "bc_only": cfg["bc_only"],
                            "demo_level": demo["label"],
                            "overrides": {**cfg["overrides"], **demo_overrides, **noise_overrides},
                        })
    return runs


def prepare_runs(runs: list[dict], *, result_dir: Path, dry_run: bool = False) -> list[dict]:
    """Generate each noisy bootstrap demo once and attach shared paths."""
    prepared_runs = []
    demo_jobs = {}

    for run in runs:
        prepared = {**run, "overrides": dict(run.get("overrides", {}))}
        env = prepared["env"]
        demo_label = prepared["demo_level"]
        demo_path = _generated_demo_path(result_dir, env, demo_label)

        prepared["overrides"]["demo_path"] = str(demo_path)
        prepared_runs.append(prepared)
        demo_jobs[(env, demo_label)] = demo_path

    demo_root = result_dir / "generated_demos"
    if dry_run:
        print(f"Dry run: would generate {len(demo_jobs)} demo files under {demo_root}")
        return prepared_runs

    print(f"\nPreparing {len(demo_jobs)} generated demo files under {demo_root}")
    for index, ((env, demo_label), demo_path) in enumerate(sorted(demo_jobs.items()), 1):
        demo_cfg = DEMO_BY_LABEL[demo_label]
        if demo_path.exists():
            print(f"  [{index}/{len(demo_jobs)}] exists: {demo_path}")
            continue

        print(f"  [{index}/{len(demo_jobs)}] collecting {env} demo={demo_label} -> {demo_path}")
        _collect_demo_file(env, demo_cfg, out_path=demo_path)

    return prepared_runs


def _collect_demo_file(env_key: str, demo_cfg: dict, *, out_path: Path) -> None:
    import random

    import numpy as np
    import torch

    from envs import make_env
    from utils.expert_demos import collect_expert_demos, save_expert_demo

    np.random.seed(DEMO_SEED)
    torch.manual_seed(DEMO_SEED)
    random.seed(DEMO_SEED)

    env = make_env(env_key)
    try:
        if hasattr(env.action_space, "seed"):
            env.action_space.seed(DEMO_SEED)
        try:
            env.reset(seed=DEMO_SEED)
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
                "collector": "generated_noise_robustness_demo_v1",
                "experiment": "noise_robustness",
                "demo_level": demo_cfg["label"],
                "seed": DEMO_SEED,
                "action_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1).tolist(),
                "action_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1).tolist(),
                "action_noise": float(demo_cfg["demo_action_noise"]),
                "noise_prob": float(demo_cfg["demo_noise_prob"]),
            },
        )
    finally:
        env.close()
