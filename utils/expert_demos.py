from __future__ import annotations

from pathlib import Path
import time
from typing import Callable

import numpy as np

from core.buffer import ReplayBuffer
from .human_demos import save_human_demo
from .success import episode_success, extract_success_flag, transition_success_target


def _normalise_action(action, action_space) -> np.ndarray:
    """Clip an action to the environment action space."""
    clipped = np.clip(
        np.asarray(action, dtype=np.float32),
        action_space.low,
        action_space.high,
    )
    return clipped.astype(np.float32)

def collect_expert_demos(
    env,
    *,
    expert_fn,
    n_episodes: int,
    success_threshold: float | None = None,
    action_noise: float = 0.0,
    noise_prob: float = 1.0,
    frame_callback: Callable[[np.ndarray], None] | None = None,
    render_fps: float | None = None,
    step_delay: float = 0.0,
) -> dict:
    """Collect heuristic expert demonstrations."""
    print(f"Collecting {n_episodes} expert demonstration episodes...")

    # render_fps takes priority; fall back to legacy step_delay
    _target_dt: float | None = None
    if render_fps is not None and render_fps > 0:
        _target_dt = 1.0 / render_fps
    elif step_delay > 0:
        _target_dt = step_delay

    transitions = []
    episode_summaries: list[dict] = []
    successes = 0

    def maybe_capture_frame() -> None:
        if frame_callback is None:
            return
        frame = env.render()
        if frame is None:
            return
        frame_callback(np.asarray(frame).copy())

    def adaptive_sleep(t0: float) -> float:
        """Sleep the remainder of the target frame time; return new frame start."""
        if _target_dt is None:
            return time.perf_counter()
        remaining = _target_dt - (time.perf_counter() - t0)
        if remaining > 0:
            time.sleep(remaining)
        return time.perf_counter()

    for episode_idx in range(n_episodes):
        t_frame = time.perf_counter()
        state, _ = env.reset()
        maybe_capture_frame()
        t_frame = adaptive_sleep(t_frame)
        done = False
        total_reward = 0.0
        steps = 0
        success_seen = False
        saw_success_signal = False

        while not done:
            action = np.asarray(expert_fn(state), dtype=np.float32)
            if action_noise > 0 and np.random.random() < noise_prob:
                action = action + np.random.normal(0.0, action_noise, size=action.shape)
            action = _normalise_action(action, env.action_space)

            next_state, reward, terminated, truncated, info = env.step(action)
            maybe_capture_frame()
            t_frame = adaptive_sleep(t_frame)
            done = terminated or truncated
            success_r = transition_success_target(reward=reward, terminated=terminated, info=info)
            transitions.append((state, action, success_r, next_state, float(done)))
            success_flag = extract_success_flag(info)
            if success_flag is not None:
                saw_success_signal = True
                success_seen = success_seen or success_flag

            total_reward += float(reward)
            steps += 1
            state = next_state

        if episode_success(
            total_reward,
            saw_success_signal=saw_success_signal,
            success_seen=success_seen,
            success_threshold=success_threshold,
        ):
            successes += 1

        episode_summaries.append(
            {
                "episode_index": episode_idx + 1,
                "return": total_reward,
                "steps": steps,
                "success": episode_success(
                    total_reward,
                    saw_success_signal=saw_success_signal,
                    success_seen=success_seen,
                    success_threshold=success_threshold,
                ),
            }
        )

    return {
        "transitions": transitions,
        "episode_summaries": episode_summaries,
        "episodes": n_episodes,
        "transitions_count": len(transitions),
        "successes": successes,
    }


def collect_expert_demos_into_buffer(
    buffer: ReplayBuffer,
    env,
    *,
    expert_fn,
    n_episodes: int,
    success_threshold: float | None = None,
    action_noise: float = 0.0,
    frame_callback: Callable[[np.ndarray], None] | None = None,
    render_fps: float | None = None,
    step_delay: float = 0.0,
) -> dict:
    """Collect expert demos and append them to a buffer."""
    summary = collect_expert_demos(
        env,
        expert_fn=expert_fn,
        n_episodes=n_episodes,
        success_threshold=success_threshold,
        action_noise=action_noise,
        frame_callback=frame_callback,
        render_fps=render_fps,
        step_delay=step_delay,
    )
    for transition in summary["transitions"]:
        buffer.add(*transition)
    return summary


def save_expert_demo(
    transitions,
    *,
    env_id: str,
    path: str | Path | None = None,
    episode_summaries: list[dict] | None = None,
    metadata: dict | None = None,
) -> Path:
    """Save collected expert demos to disk."""
    payload_metadata = dict(metadata or {})
    payload_metadata.setdefault("collector", "heuristic_expert_v1")
    return save_human_demo(
        transitions,
        env_id=env_id,
        path=path,
        episode_summaries=episode_summaries,
        metadata=payload_metadata,
    )
