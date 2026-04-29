"""
Experiment 1: Ablation
Compares all method variants under fixed medium noise to isolate which
components of Consistency-IL contribute to performance.
"""
from __future__ import annotations

from pathlib import Path

SEEDS = [42, 123, 999]
DEMO_SEED = 42

# Per-environment noise and intervention settings.
# auto_feedback_noise : std dev of Gaussian noise on each expert action during online takeover
# noise_prob          : probability noise is applied on any given step
# intervention_prob   : probability the expert intervenes at all when triggered
ENV_CONFIGS = {
    "lunar_lander": {
        "auto_feedback_noise":  2,
        "noise_prob":           1.0,
        "intervention_prob":    8.0,
    },
    "panda_pick_and_place": {
        "auto_feedback_noise":  0.5,
        "noise_prob":           1.0,
        "intervention_prob":    8.0,
    },
}

METHOD_CONFIGS = [
    {
        "label":   "BC",
        "bc_only": True,
        "overrides": {"feedback_mode": "auto", "auto_feedback_noise": 0.0},
    },
    {
        "label":   "ThriftyDAgger",
        "bc_only": False,
        "overrides": {"consistency_mode": "off", "requery_mode": "off", "feedback_mode": "auto_noisy"},
    },
    {
        "label":   "Consistency-IL_similarity_only",
        "bc_only": False,
        "overrides": {"consistency_mode": "similarity_only", "requery_mode": "off", "feedback_mode": "auto_noisy"},
    },
    {
        "label":   "Consistency-IL_no_requery",
        "bc_only": False,
        "overrides": {"consistency_mode": "full", "requery_mode": "off", "feedback_mode": "auto_noisy"},
    },
    {
        "label":   "Consistency-IL_full",
        "bc_only": False,
        "overrides": {"consistency_mode": "full", "requery_mode": "auto", "feedback_mode": "auto_noisy"},
    },
]


def get_runs() -> list[dict]:
    runs = []
    for env, env_cfg in ENV_CONFIGS.items():
        noise_overrides = {
            "auto_feedback_noise": env_cfg["auto_feedback_noise"],
            "noise_prob":          env_cfg["noise_prob"],
            "intervention_prob":   env_cfg["intervention_prob"],
        }
        for seed in SEEDS:
            for cfg in METHOD_CONFIGS:
                overrides = {
                    **noise_overrides,
                    **cfg["overrides"],
                    "demo_action_noise": 0.0,
                    "seed":      seed,
                }
                # BC runs cleanly — no noise on feedback
                if cfg["bc_only"]:
                    overrides["auto_feedback_noise"] = 0.0
                runs.append({
                    "label":   f"{cfg['label']}__{env}__seed{seed}",
                    "env":     env,
                    "bc_only": cfg["bc_only"],
                    "overrides": overrides,
                })
    return runs


def _generated_demo_path(result_dir: Path, env: str) -> Path:
    return result_dir / "generated_demos" / env / "expert_demo.pt"


def prepare_runs(runs: list[dict], *, result_dir: Path, dry_run: bool = False) -> list[dict]:
    """Generate clean bootstrap demos for ablation and attach their paths."""
    prepared_runs = []
    demo_jobs = {}

    for run in runs:
        prepared = {**run, "overrides": dict(run.get("overrides", {}))}
        env = prepared["env"]
        demo_path = _generated_demo_path(result_dir, env)

        prepared["overrides"]["demo_path"] = str(demo_path)
        prepared_runs.append(prepared)
        demo_jobs[env] = demo_path

    demo_root = result_dir / "generated_demos"
    if dry_run:
        print(f"Dry run: would generate {len(demo_jobs)} demo files under {demo_root}")
        return prepared_runs

    print(f"\nPreparing {len(demo_jobs)} generated demo files under {demo_root}")
    for index, (env, demo_path) in enumerate(sorted(demo_jobs.items()), 1):
        if demo_path.exists():
            print(f"  [{index}/{len(demo_jobs)}] exists: {demo_path}")
            continue

        print(f"  [{index}/{len(demo_jobs)}] collecting {env} clean demo -> {demo_path}")
        _collect_demo_file(env, out_path=demo_path)

    return prepared_runs


def _collect_demo_file(env_key: str, *, out_path: Path) -> None:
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
            action_noise=0.0,
            noise_prob=1.0,
        )
        if summary["episodes"] == 0:
            raise RuntimeError(f"no expert demo episodes collected for {env_key}")

        save_expert_demo(
            summary["transitions"],
            env_id=train_values["env"],
            path=out_path,
            episode_summaries=summary["episode_summaries"],
            metadata={
                "collector": "generated_ablation_clean_demo_v1",
                "experiment": "ablation",
                "seed": DEMO_SEED,
                "action_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1).tolist(),
                "action_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1).tolist(),
                "action_noise": 0.0,
                "noise_prob": 1.0,
            },
        )
    finally:
        env.close()
