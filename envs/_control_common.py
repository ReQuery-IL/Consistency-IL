from __future__ import annotations


def is_pressed(pressed, key: int) -> bool:
    """Return whether *key* is currently held in a pygame key-state array."""
    try:
        return bool(pressed[key])
    except (IndexError, TypeError):
        return False


def strength_word(value: float) -> str:
    """Map a signed action magnitude to a descriptive word."""
    mag = abs(value)
    if mag < 0.25:
        return "light"
    if mag < 0.60:
        return "medium"
    if mag < 0.85:
        return "strong"
    return "max"
