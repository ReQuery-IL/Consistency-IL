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

from utils.config import get_expert_demo_path
from utils.expert_demos import collect_expert_demos, save_expert_demo
from envs import make_env

DEFAULT_EXPERT_RENDER_FPS = 24


def main(argv: list[str] | None = None):
    """Collect heuristic expert demos and save them to disk."""
    argv = sys.argv[1:] if argv is None else argv

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    params = {}
    render_fps_default = None
    if pre_args.env:
        preview_env = make_env(pre_args.env)
        try:
            params = dict(preview_env.train_values)
            render_fps_default = preview_env.expert_demo_render_fps
        finally:
            preview_env.close()
    n_episodes_default = int(params.get("bootstrap_episodes", 5))

    parser = argparse.ArgumentParser(
        description="Collect heuristic expert demonstration episodes and save them as a replay file",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--env", type=str, default=pre_args.env)
    parser.add_argument("--n_episodes", type=int, default=n_episodes_default)
    parser.add_argument("--success_threshold", type=float, default=params.get("success_threshold", None))
    parser.add_argument("--action_noise", type=float, default=0.0)
    parser.add_argument("--noise_prob", type=float, default=1.0)
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--render", action="store_true", default=False, help="Render expert collection live")
    parser.add_argument(
        "--render_fps",
        type=float,
        default=render_fps_default,
        help="Use this FPS for live rendering or GIF playback",
    )
    parser.add_argument(
        "--save_gif",
        action="store_true",
        default=None,
        help="Save the collection process as a GIF next to the demo file",
    )
    parser.add_argument("--seed", type=int, default=params.get("seed", 42))
    args = parser.parse_args(argv)
    preview_env = make_env(args.env)
    try:
        resolved_env_params = dict(preview_env.train_values)
        expert_demo_render_fps = preview_env.expert_demo_render_fps
        args.env = resolved_env_params["env"]
    finally:
        preview_env.close()
    if args.success_threshold is None:
        args.success_threshold = resolved_env_params["success_threshold"]
    if args.render_fps is None:
        args.render_fps = (
            expert_demo_render_fps
            if expert_demo_render_fps is not None
            else DEFAULT_EXPERT_RENDER_FPS
        )

    if not args.env:
        parser.error("No env specified. Pass `--env` with an env/profile name.")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    render_mode = "rgb_array" if args.save_gif else "human" if args.render else None
    env = make_env(args.env, render_mode=render_mode)
    out_path = Path(args.out) if args.out else get_expert_demo_path(args.env)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    gif_frames: list[np.ndarray] = []
    if args.save_gif:
        gif_path = out_path.with_suffix(".gif")
        gif_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        gif_path = None
    collect_render_fps = args.render_fps if (args.render or args.save_gif) and args.render_fps and args.render_fps > 0 else None

    try:
        summary = collect_expert_demos(
            env,
            expert_fn=env.expert_fn,
            n_episodes=args.n_episodes,
            success_threshold=args.success_threshold,
            action_noise=args.action_noise,
            noise_prob=args.noise_prob,
            frame_callback=gif_frames.append if gif_path is not None else None,
            render_fps=collect_render_fps,
        )
        if summary["episodes"] == 0:
            print("No expert episodes collected. Nothing was saved.")
            return

        saved_path = save_expert_demo(
            summary["transitions"],
            env_id=args.env,
            path=out_path,
            episode_summaries=summary["episode_summaries"],
            metadata={
                "action_low": np.asarray(env.action_space.low, dtype=np.float32).reshape(-1).tolist(),
                "action_high": np.asarray(env.action_space.high, dtype=np.float32).reshape(-1).tolist(),
                "action_noise": float(args.action_noise),
                "noise_prob": float(args.noise_prob),
            },
        )
        returns = [episode["return"] for episode in summary["episode_summaries"]]
        print(
            f"\nSaved expert demos to {saved_path}\n"
            f"  episodes    : {summary['episodes']}\n"
            f"  transitions : {summary['transitions_count']}\n"
            f"  success     : {summary['successes']}/{summary['episodes']}\n"
            f"  mean return : {np.mean(returns):.2f} ± {np.std(returns):.2f}"
        )
        if gif_path is not None and gif_frames:
            import imageio.v2 as imageio

            if gif_path.suffix.lower() != ".gif":
                gif_path = gif_path.with_suffix(".gif")
            # GIF stores delay in centiseconds; viewers enforce a minimum of
            # 2 centiseconds (20 ms), so cap at 50 fps to avoid slow playback.
            gif_fps = min(args.render_fps, 50.0)
            imageio.mimsave(
                gif_path,
                [np.asarray(f, dtype=np.uint8) for f in gif_frames],
                fps=gif_fps,
                loop=0,
            )
            print(f"  gif         : {gif_path} ({len(gif_frames)} frames @ {args.render_fps:g} fps)")
    finally:
        env.close()


if __name__ == "__main__":
    main()
