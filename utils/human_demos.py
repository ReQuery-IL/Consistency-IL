from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from core.buffer import ReplayBuffer
from .config import get_human_demo_path
from .human_controls import HumanControlAbort, HumanController, print_controls
from .success import transition_success_target


def _normalise_transition(transition) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Convert one transition to the demo storage format."""
    state, action, reward, next_state, done = transition
    return (
        np.asarray(state, dtype=np.float32),
        np.asarray(action, dtype=np.float32),
        float(reward),
        np.asarray(next_state, dtype=np.float32),
        float(done),
    )


def _episode_count(transitions) -> int:
    """Count completed episodes in a flat transition list."""
    return sum(1 for *_, done in transitions if bool(done))


def save_human_demo(
    transitions,
    *,
    env_id: str,
    path: str | Path | None = None,
    episode_summaries: list[dict] | None = None,
    metadata: dict | None = None,
) -> Path:
    """Save collected human demos to disk."""
    save_path = Path(path) if path is not None else get_human_demo_path(env_id)
    normalised = [_normalise_transition(item) for item in transitions]
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "human_demo_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "env": env_id,
        "num_episodes": len(episode_summaries or []) or _episode_count(normalised),
        "transitions": normalised,
        "episode_summaries": episode_summaries or [],
        "metadata": metadata or {},
    }
    torch.save(payload, save_path)
    return save_path


def load_human_demo(path: str | Path) -> dict:
    """Load one saved human demo file."""
    demo_path = Path(path)
    payload = torch.load(demo_path, map_location="cpu", weights_only=False)
    transitions = payload.get("transitions")
    if transitions is None:
        raise ValueError(f"demo file is missing transitions: {demo_path}")

    payload["transitions"] = [_normalise_transition(item) for item in transitions]
    if "num_episodes" not in payload or payload["num_episodes"] in (None, 0):
        payload["num_episodes"] = len(payload.get("episode_summaries", [])) or _episode_count(payload["transitions"])
    return payload


def load_human_demos_into_buffer(
    buffer: ReplayBuffer,
    paths: list[str] | tuple[str, ...],
    *,
    expected_env: str | None = None,
) -> dict:
    """Load saved human demos into a replay buffer."""
    loaded_files: list[Path] = []
    total_episodes = 0
    total_transitions = 0

    for raw_path in paths:
        demo_path = Path(raw_path)
        payload = load_human_demo(raw_path)
        demo_env = payload.get("env")
        if expected_env is not None and demo_env not in (None, "", expected_env):
            raise ValueError(
                f"demo env mismatch for {demo_path}: expected {expected_env}, found {demo_env}"
            )

        for transition in payload["transitions"]:
            buffer.add(*transition)

        loaded_files.append(demo_path)
        total_episodes += int(payload.get("num_episodes", 0))
        total_transitions += len(payload["transitions"])

    return {
        "files": loaded_files,
        "episodes": total_episodes,
        "transitions": total_transitions,
    }


def collect_human_demos(
    env,
    *,
    env_id: str,
    n_episodes: int,
    control_scheme: str | None = None,
    fps: int = 30,
    controller: HumanController | None = None,
) -> dict:
    """Collect human-controlled demonstrations."""
    controller = controller or HumanController(env_id, env.action_space, control_scheme=control_scheme)
    print_controls(env_id, controller.mapper)
    print("  TAB : discard current episode and restart")
    print("  ESC : stop collection and keep only finished episodes\n")
    print(f"  Human demo mode uses continuous control at {fps} FPS.\n")

    transitions = []
    episode_summaries: list[dict] = []
    completed = 0
    stop_requested = False

    try:
        while completed < n_episodes and not stop_requested:
            state, _ = env.reset()
            total_reward = 0.0
            step = 0
            episode_transitions = []
            discard_episode = False
            manual_started = False

            print(f"Episode {completed + 1}/{n_episodes} started.")

            done = False
            while not done:
                stop_requested, discard_episode = controller.collection_flags()
                if discard_episode:
                    break

                if not manual_started:
                    action = controller.wait_for_manual_action(
                        title="HUMAN DEMO",
                        lines=[
                            f"episode {completed + 1}/{n_episodes}",
                            f"step {step} return={total_reward:.1f}",
                            f"Hold an action to start continuous control at {fps} FPS",
                        ],
                        footer_lines=[f"Keys: {instruction}" for instruction in controller.instructions],
                        throttle_fps=fps,
                        state=state,
                    )
                    manual_started = True
                else:
                    action = controller.current_action(
                        caption="HUMAN DEMO",
                        status_lines=[
                            f"step {step} return={total_reward:.1f}",
                            f"continuous control | {fps} FPS",
                        ],
                        throttle_fps=fps,
                        state=state,
                    )
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                success_r = transition_success_target(reward=reward, terminated=terminated, info=info)
                episode_transitions.append((state, action, success_r, next_state, float(done)))
                total_reward += float(reward)
                step += 1
                state = next_state

            if discard_episode:
                if stop_requested:
                    print("Stopped collection. Current unfinished episode was discarded.")
                else:
                    print("Discarded current episode. Restarting the same slot.")
                continue

            transitions.extend(episode_transitions)
            episode_summaries.append(
                {
                    "episode_index": completed + 1,
                    "return": total_reward,
                    "steps": step,
                }
            )
            completed += 1
            print(f"Saved episode {completed}/{n_episodes} | return={total_reward:.2f} | steps={step}")
    except HumanControlAbort:
        print("Human control window closed. Stopping collection.")

    return {
        "transitions": transitions,
        "episode_summaries": episode_summaries,
        "episodes": completed,
        "transitions_count": len(transitions),
        "controller": controller,
    }


def collect_human_demos_into_buffer(
    buffer: ReplayBuffer,
    env,
    *,
    env_id: str,
    n_episodes: int,
    control_scheme: str | None = None,
    fps: int = 30,
    controller: HumanController | None = None,
) -> dict:
    """Collect human demos and append them to a buffer."""
    summary = collect_human_demos(
        env,
        env_id=env_id,
        n_episodes=n_episodes,
        control_scheme=control_scheme,
        fps=fps,
        controller=controller,
    )
    for transition in summary["transitions"]:
        buffer.add(*transition)
    return summary
