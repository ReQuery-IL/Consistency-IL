from __future__ import annotations

import json
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import gymnasium as gym

from utils.config import TRAIN_KEYS, check_require_train_values


ENV_KEYS = (
    "bipedal_walker",
    "car_racing",
    "inverted_double_pendulum",
    "inverted_pendulum",
    "lunar_lander",
    "mountain_car",
    "panda_pick_and_place",
    "pendulum",
    "reacher",
)

ENVS_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def _get_env_package(env: str):
    """Return the env package for one short env key or Gym env id."""
    if env is None or env == "":
        raise ValueError("env is required")
    if env in ENV_KEYS:
        return import_module(f"envs.{env}")

    for env_key in ENV_KEYS:
        params_path = ENVS_DIR / env_key / "params.json"
        with params_path.open() as f:
            raw = json.load(f)
        if raw.get("env") == env:
            return import_module(f"envs.{env_key}")

    raise ValueError(f"unknown env '{env}'")


def make_env(env: str, *, render_mode: str | None = None):
    """Create one environment and attach all env-specific metadata to it."""
    env_pkg = _get_env_package(env)
    params_path = Path(env_pkg.__file__).resolve().parent / "params.json"
    with params_path.open() as f:
        raw = json.load(f)
    train_values = {key: value for key, value in raw.items() if not key.startswith("_")}
    unknown_keys = sorted(set(train_values) - TRAIN_KEYS)
    if unknown_keys:
        raise ValueError(
            f"unsupported training params in {params_path}: " + ", ".join(unknown_keys)
        )
    check_require_train_values(train_values, str(params_path))

    env_pkg.ensure_registered()
    env_id = train_values["env"]
    if render_mode is None:
        instance = gym.make(env_id)
    else:
        instance = gym.make(env_id, render_mode=render_mode)

    wrapper_cls = getattr(env_pkg, "WRAPPER_CLS", None)
    if wrapper_cls is not None:
        instance = wrapper_cls(instance)

    instance.train_values = dict(train_values)
    instance.expert_demo_render_fps = getattr(env_pkg, "EXPERT_DEMO_RENDER_FPS", None)
    instance.expert_fn = env_pkg.get_expert()
    return instance


def resolve_control_scheme(env: str, requested: str | None) -> str:
    """Return the requested control scheme or the env default."""
    if requested not in {None, "", "auto"}:
        return requested
    env_pkg = _get_env_package(env)
    return getattr(env_pkg, "CONTROL_SCHEME_NAME", None) or "generic"


def _scheme_package(scheme: str):
    """Return the env package that owns one named special control scheme."""
    for env_key in ENV_KEYS:
        env_pkg = _get_env_package(env_key)
        if getattr(env_pkg, "CONTROL_SCHEME_NAME", None) == scheme:
            return env_pkg
    return None


SPECIAL_CONTROL_SCHEMES = tuple(
    scheme
    for scheme in (
        getattr(_get_env_package(env_key), "CONTROL_SCHEME_NAME", None)
        for env_key in ENV_KEYS
    )
    if scheme is not None
)


def get_scheme_instructions(scheme: str) -> list[str] | None:
    """Return the display instructions for one special control scheme."""
    env_pkg = _scheme_package(scheme)
    if env_pkg is None:
        return None
    return env_pkg.get_scheme_instructions()


def get_scheme_action_keys(scheme: str, pygame) -> set[int] | None:
    """Return the action keys for one special control scheme."""
    env_pkg = _scheme_package(scheme)
    if env_pkg is None:
        return None
    return env_pkg.get_scheme_action_keys(pygame)


def get_scheme_action(scheme: str, pressed, *, pygame, low, high, state=None):
    """Return one action for a special control scheme, or None."""
    env_pkg = _scheme_package(scheme)
    if env_pkg is None:
        return None
    return env_pkg.get_scheme_action(pressed, pygame=pygame, low=low, high=high, state=state)


def has_scheme_manual_input(scheme: str, pressed, *, pygame) -> bool | None:
    """Return whether one special control scheme is receiving input."""
    env_pkg = _scheme_package(scheme)
    if env_pkg is None:
        return None
    return env_pkg.has_manual_input(pressed, pygame=pygame)


def get_scheme_active_key_labels(scheme: str, pressed, *, pygame) -> list[str] | None:
    """Return the pressed-key labels for one special control scheme."""
    env_pkg = _scheme_package(scheme)
    if env_pkg is None:
        return None
    return env_pkg.get_scheme_active_key_labels(pressed, pygame=pygame)


def describe_scheme_action(scheme: str, action) -> str | None:
    """Return a human-readable action description for one special scheme."""
    env_pkg = _scheme_package(scheme)
    if env_pkg is None:
        return None
    return env_pkg.describe_scheme_action(action)


__all__ = [
    "SPECIAL_CONTROL_SCHEMES",
    "describe_scheme_action",
    "get_scheme_action",
    "get_scheme_action_keys",
    "get_scheme_active_key_labels",
    "get_scheme_instructions",
    "has_scheme_manual_input",
    "make_env",
    "resolve_control_scheme",
]
