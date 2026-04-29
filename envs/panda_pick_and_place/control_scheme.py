from __future__ import annotations

import numpy as np

from envs._control_common import is_pressed, strength_word


SCHEME_NAME = "panda_assist"


def get_instructions() -> list[str]:
    """Return display instructions for this control scheme."""
    return [
        "UP / DOWN    : x+ / x- fine move",
        "RIGHT / LEFT : y+ / y- fine move",
        "W / S        : z+ / z- fine move",
        "A / D        : gripper open / close",
    ]


def get_action_keys(pygame) -> set[int]:
    """Return the action keys for this control scheme."""
    return {
        pygame.K_UP,
        pygame.K_DOWN,
        pygame.K_LEFT,
        pygame.K_RIGHT,
        pygame.K_w,
        pygame.K_s,
        pygame.K_a,
        pygame.K_d,
    }


def get_action(pressed, *, pygame, low, high, state=None) -> np.ndarray:
    """Return one action from the currently pressed keys."""
    del state
    dx = 0.0
    dy = 0.0
    dz = 0.0
    grip = 0.0
    if is_pressed(pressed, pygame.K_UP):
        dx += 1.0
    if is_pressed(pressed, pygame.K_DOWN):
        dx -= 1.0
    if is_pressed(pressed, pygame.K_RIGHT):
        dy += 1.0
    if is_pressed(pressed, pygame.K_LEFT):
        dy -= 1.0
    if is_pressed(pressed, pygame.K_w):
        dz += 1.0
    if is_pressed(pressed, pygame.K_s):
        dz -= 1.0
    if is_pressed(pressed, pygame.K_a):
        grip += 1.0
    if is_pressed(pressed, pygame.K_d):
        grip -= 1.0
    action = np.array([dx, dy, dz, grip], dtype=np.float32)
    return np.clip(action, low, high).astype(np.float32)


def has_manual_input(pressed, *, pygame) -> bool:
    """Return whether this control scheme is receiving input."""
    return any(is_pressed(pressed, key) for key in get_action_keys(pygame))


def get_active_key_labels(pressed, *, pygame) -> list[str]:
    """Return the currently pressed action labels."""
    labels: list[str] = []
    if is_pressed(pressed, pygame.K_UP):
        labels.append("X+")
    if is_pressed(pressed, pygame.K_DOWN):
        labels.append("X-")
    if is_pressed(pressed, pygame.K_RIGHT):
        labels.append("Y+")
    if is_pressed(pressed, pygame.K_LEFT):
        labels.append("Y-")
    if is_pressed(pressed, pygame.K_w):
        labels.append("Z+")
    if is_pressed(pressed, pygame.K_s):
        labels.append("Z-")
    if is_pressed(pressed, pygame.K_a):
        labels.append("OPEN")
    if is_pressed(pressed, pygame.K_d):
        labels.append("CLOSE")
    return labels


def describe_action(action) -> str:
    """Describe one action in human-readable words."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    x = float(arr[0]) if arr.size > 0 else 0.0
    y = float(arr[1]) if arr.size > 1 else 0.0
    z = float(arr[2]) if arr.size > 2 else 0.0
    grip = float(arr[3]) if arr.size > 3 else 0.0

    def axis_desc(name: str, value: float) -> str:
        if abs(value) <= 0.10:
            return f"{name} hold"
        direction = "+" if value > 0 else "-"
        return f"{name} {direction} {strength_word(value)}"

    if grip >= 0.25:
        grip_desc = "gripper open"
    elif grip <= -0.25:
        grip_desc = "gripper close"
    else:
        grip_desc = "gripper hold"

    return " | ".join(
        [
            axis_desc("x", x),
            axis_desc("y", y),
            axis_desc("z", z),
            grip_desc,
        ]
    )
