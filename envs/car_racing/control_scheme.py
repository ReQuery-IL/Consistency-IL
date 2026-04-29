from __future__ import annotations

import numpy as np

from envs._control_common import is_pressed, strength_word


SCHEME_NAME = "car_racing"


def get_instructions() -> list[str]:
    """Return display instructions for this control scheme."""
    return [
        "LEFT / RIGHT : steer",
        "UP           : gas",
        "DOWN         : brake",
    ]


def get_action_keys(pygame) -> set[int]:
    """Return the action keys for this control scheme."""
    return {
        pygame.K_LEFT,
        pygame.K_RIGHT,
        pygame.K_UP,
        pygame.K_DOWN,
    }


def get_action(pressed, *, pygame, low, high, state=None) -> np.ndarray:
    """Return one action from the currently pressed keys."""
    del state
    steer = 0.0
    if is_pressed(pressed, pygame.K_LEFT):
        steer -= 1.0
    if is_pressed(pressed, pygame.K_RIGHT):
        steer += 1.0
    gas = 1.0 if is_pressed(pressed, pygame.K_UP) else 0.0
    brake = 0.8 if is_pressed(pressed, pygame.K_DOWN) else 0.0
    action = np.array([steer, gas, brake], dtype=np.float32)
    return np.clip(action, low, high)


def has_manual_input(pressed, *, pygame) -> bool:
    """Return whether this control scheme is receiving input."""
    return bool(
        is_pressed(pressed, pygame.K_LEFT)
        or is_pressed(pressed, pygame.K_RIGHT)
        or is_pressed(pressed, pygame.K_UP)
        or is_pressed(pressed, pygame.K_DOWN)
    )


def get_active_key_labels(pressed, *, pygame) -> list[str]:
    """Return the currently pressed action labels."""
    labels: list[str] = []
    if is_pressed(pressed, pygame.K_LEFT):
        labels.append("LEFT")
    if is_pressed(pressed, pygame.K_RIGHT):
        labels.append("RIGHT")
    if is_pressed(pressed, pygame.K_UP):
        labels.append("UP")
    if is_pressed(pressed, pygame.K_DOWN):
        labels.append("DOWN")
    return labels


def describe_action(action) -> str:
    """Describe one action in human-readable words."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    steer = float(arr[0]) if arr.size > 0 else 0.0
    gas = float(arr[1]) if arr.size > 1 else 0.0
    brake = float(arr[2]) if arr.size > 2 else 0.0

    if abs(steer) <= 0.10:
        steer_desc = "steer center"
        steer_keys = None
    elif steer < 0:
        steer_desc = f"steer left {strength_word(steer)}"
        steer_keys = "LEFT"
    else:
        steer_desc = f"steer right {strength_word(steer)}"
        steer_keys = "RIGHT"

    gas_desc = "gas off" if gas <= 0.10 else f"gas {strength_word(gas)}"
    brake_desc = "brake off" if brake <= 0.10 else f"brake {strength_word(brake)}"
    keys = []
    if steer_keys:
        keys.append(steer_keys)
    if gas > 0.10:
        keys.append("UP")
    if brake > 0.10:
        keys.append("DOWN")
    key_desc = " + ".join(keys) if keys else "no key"
    return f"{steer_desc} | {gas_desc} | {brake_desc} | {key_desc}"
