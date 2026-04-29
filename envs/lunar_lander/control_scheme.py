from __future__ import annotations

import numpy as np

from envs._control_common import is_pressed, strength_word


SCHEME_NAME = "lunar_lander"


def get_instructions() -> list[str]:
    """Return display instructions for this control scheme."""
    return [
        "UP / W       : main engine",
        "LEFT / A     : left orientation engine",
        "RIGHT / D    : right orientation engine",
    ]


def get_action_keys(pygame) -> set[int]:
    """Return the action keys for this control scheme."""
    return {
        pygame.K_UP,
        pygame.K_w,
        pygame.K_LEFT,
        pygame.K_a,
        pygame.K_RIGHT,
        pygame.K_d,
    }


def get_action(pressed, *, pygame, low, high, state=None) -> np.ndarray:
    """Return one action from the currently pressed keys."""
    del state
    main = 1.0 if (is_pressed(pressed, pygame.K_UP) or is_pressed(pressed, pygame.K_w)) else 0.0
    lateral = 0.0
    if is_pressed(pressed, pygame.K_LEFT) or is_pressed(pressed, pygame.K_a):
        lateral -= 1.0
    if is_pressed(pressed, pygame.K_RIGHT) or is_pressed(pressed, pygame.K_d):
        lateral += 1.0
    action = np.array([main, lateral], dtype=np.float32)
    return np.clip(action, low, high)


def has_manual_input(pressed, *, pygame) -> bool:
    """Return whether this control scheme is receiving input."""
    return bool(
        is_pressed(pressed, pygame.K_UP)
        or is_pressed(pressed, pygame.K_w)
        or is_pressed(pressed, pygame.K_LEFT)
        or is_pressed(pressed, pygame.K_a)
        or is_pressed(pressed, pygame.K_RIGHT)
        or is_pressed(pressed, pygame.K_d)
    )


def get_active_key_labels(pressed, *, pygame) -> list[str]:
    """Return the currently pressed action labels."""
    labels: list[str] = []
    if is_pressed(pressed, pygame.K_UP) or is_pressed(pressed, pygame.K_w):
        labels.append("UP/W")
    if is_pressed(pressed, pygame.K_LEFT) or is_pressed(pressed, pygame.K_a):
        labels.append("LEFT/A")
    if is_pressed(pressed, pygame.K_RIGHT) or is_pressed(pressed, pygame.K_d):
        labels.append("RIGHT/D")
    return labels


def describe_action(action) -> str:
    """Describe one action in human-readable words."""
    arr = np.asarray(action, dtype=np.float32).reshape(-1)
    main = float(arr[0]) if arr.size > 0 else 0.0
    side = float(arr[1]) if arr.size > 1 else 0.0

    if main <= 0.10:
        main_desc = "main engine off"
        main_keys = None
    else:
        main_desc = f"main engine {strength_word(main)}"
        main_keys = "UP/W"

    if abs(side) <= 0.10:
        side_desc = "side engine off"
        side_keys = None
    elif side < 0:
        side_desc = f"left engine {strength_word(side)}"
        side_keys = "LEFT/A"
    else:
        side_desc = f"right engine {strength_word(side)}"
        side_keys = "RIGHT/D"

    keys = [key for key in (main_keys, side_keys) if key is not None]
    key_desc = " + ".join(keys) if keys else "no key"
    return f"{main_desc} | {side_desc} | {key_desc}"
