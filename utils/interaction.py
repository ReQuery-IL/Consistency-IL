from __future__ import annotations

from typing import Callable


def announce_requery_pause(*, start_idx: int, block_len: int, similarity: float, reason: str) -> None:
    """Print a short banner when training pauses for requery."""
    banner = "=" * 72
    print(f"\n{banner}", flush=True)
    print("REQUERY REQUIRED | TRAINING PAUSED FOR HUMAN INPUT", flush=True)
    print(
        f"block[{start_idx}:{start_idx + block_len}] | "
        f"similarity={similarity:.3f}",
        flush=True,
    )
    print(f"reason={reason or 'memory conflict detected'}", flush=True)
    print("Check the environment window and choose the current or memory action.", flush=True)
    print(banner, flush=True)


def disabled_requery_prompt(**kwargs):
    """Return no action when requery prompting is disabled."""
    del kwargs
    return None


def make_requery_prompt_adapter(
    *,
    enabled: bool,
    prompt_fn: Callable[..., object] | None,
    env_id: str,
    action_space,
):
    """Wrap a requery prompt callback with environment context."""
    if not enabled or prompt_fn is None:
        return disabled_requery_prompt

    def _prompt(**kwargs):
        """Forward one requery prompt call to the wrapped callback."""
        return prompt_fn(
            env_id=env_id,
            action_space=action_space,
            **kwargs,
        )

    return _prompt


def noop_close_visualizers() -> None:
    """Do nothing when no visualizers are attached."""
    return None
