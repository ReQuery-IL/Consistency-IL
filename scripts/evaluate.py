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

from core.agent import ThriftyDAgger
from utils.checkpoints import get_checkpoint_train_values, load_checkpoint, restore_agent_checkpoint
from utils.config import METHOD_NAME
from envs import make_env


def main(argv: list[str] | None = None):
    """Load a checkpoint and run evaluation episodes."""
    argv = sys.argv[1:] if argv is None else argv

    parser = argparse.ArgumentParser(
        description=f"Evaluate a saved {METHOD_NAME} checkpoint",
        formatter_class=argparse.HelpFormatter,
    )
    parser.add_argument("checkpoint", type=str)
    parser.add_argument("--n_episodes", type=int, default=5, help=argparse.SUPPRESS)
    parser.add_argument("--switching", action="store_true", default=False)
    parser.add_argument("--trace_switching", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--trace_interval", type=int, default=20, help=argparse.SUPPRESS)
    parser.add_argument("--success_threshold", type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--render", action="store_true", default=False, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=42, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    _, checkpoint = load_checkpoint(args.checkpoint)
    values = get_checkpoint_train_values(checkpoint)
    env_id = values["env"]
    if args.success_threshold is None:
        args.success_threshold = values["success_threshold"]

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    env = make_env(env_id, render_mode="human" if args.render else None)
    agent = ThriftyDAgger(
        env=env,
        expert_fn=env.expert_fn,
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        n_ensemble=values["n_ensemble"],
        hidden_dim=values["hidden_dim"],
        success_threshold=args.success_threshold,
    )
    try:
        restore_agent_checkpoint(agent, checkpoint)
        agent.trace_switching = args.trace_switching
        agent.trace_interval = args.trace_interval
        agent.evaluate(n_episodes=args.n_episodes, use_switching=args.switching)
    finally:
        agent.close_visualizers()
        env.close()


if __name__ == "__main__":
    main()
