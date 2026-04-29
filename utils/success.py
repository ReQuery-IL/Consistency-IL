from __future__ import annotations

import numpy as np


def extract_success_flag(info: dict | None) -> bool | None:
    """Read a boolean success flag from an env info dict when available."""
    if not info or "is_success" not in info:
        return None
    value = info.get("is_success")
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    return bool(arr.reshape(-1)[0])


def transition_success_target(*, reward: float, terminated: bool, info: dict | None) -> float:
    """Return the binary success-style target stored in replay buffers."""
    success = extract_success_flag(info)
    if success is not None:
        return 1.0 if success else 0.0
    return 0.0 if (terminated and reward < -1.0) else 1.0


def episode_success(
    total_reward: float,
    *,
    saw_success_signal: bool,
    success_seen: bool,
    success_threshold: float | None = None,
) -> bool:
    """Resolve episode success from env success flags or fallback return thresholds."""
    if saw_success_signal:
        return success_seen
    if success_threshold is None:
        return total_reward > 0
    return total_reward >= success_threshold
