from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import get_human_demo_path
from utils.human_controls import HumanController
from utils.human_demos import collect_human_demos, save_human_demo
from envs import make_env

HUMAN_DEMO_FPS = 6


def main(argv: list[str] | None = None):
    """Collect human demos and save them to disk."""
    argv = sys.argv[1:] if argv is None else argv

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    params = {}
    if pre_args.env:
        preview_env = make_env(pre_args.env)
        try:
            params = dict(preview_env.train_values)
        finally:
            preview_env.close()

    parser = argparse.ArgumentParser(
        description="Collect human-controlled demonstration episodes and save them as a replay file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env", type=str, default=pre_args.env)
    parser.add_argument("--n_episodes", type=int, default=5)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--seed", type=int, default=params.get("seed", 42))
    args = parser.parse_args(argv)
    preview_env = make_env(args.env)
    try:
        resolved_env_params = dict(preview_env.train_values)
        args.env = resolved_env_params["env"]
    finally:
        preview_env.close()

    if not args.env:
        parser.error("No env specified. Pass `--env` with an env/profile name.")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    env = make_env(args.env, render_mode="human")
    controller = None
    out_path = Path(args.out) if args.out else get_human_demo_path(args.env)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    controller = HumanController(args.env, env.action_space)

    try:
        summary = collect_human_demos(
            env,
            env_id=args.env,
            n_episodes=args.n_episodes,
            control_scheme=None,
            fps=HUMAN_DEMO_FPS,
            controller=controller,
        )
        if summary["episodes"] == 0:
            print("No finished episodes collected. Nothing was saved.")
            return

        saved_path = save_human_demo(
            summary["transitions"],
            env_id=args.env,
            path=out_path,
            episode_summaries=summary["episode_summaries"],
            metadata={
                "collector": "keyboard_v1",
                "fps": HUMAN_DEMO_FPS,
                "control_scheme": controller.control_scheme,
                "action_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1).tolist(),
                "action_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1).tolist(),
            },
        )
        returns = [episode["return"] for episode in summary["episode_summaries"]]
        print(
            f"\nSaved human demos to {saved_path}\n"
            f"  episodes    : {summary['episodes']}\n"
            f"  transitions : {summary['transitions_count']}\n"
            f"  mean return : {np.mean(returns):.2f} ± {np.std(returns):.2f}"
        )
    finally:
        env.close()
        if controller is not None:
            controller.pygame.quit()


if __name__ == "__main__":
    main()
