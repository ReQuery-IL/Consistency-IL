from .control_scheme import (
    SCHEME_NAME as CONTROL_SCHEME_NAME,
    describe_action as describe_scheme_action,
    get_action as get_scheme_action,
    get_action_keys as get_scheme_action_keys,
    get_active_key_labels as get_scheme_active_key_labels,
    get_instructions as get_scheme_instructions,
    has_manual_input as has_scheme_manual_input,
)
from .expert import expert_policy
from .wrapper import PandaPickAndPlaceWrapper


WRAPPER_CLS = PandaPickAndPlaceWrapper
EXPERT_DEMO_RENDER_FPS = 10.0


def ensure_registered() -> None:
    """Import panda-gym so Gymnasium can resolve Panda env IDs."""
    try:
        import panda_gym  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Panda environments require the 'panda-gym' package. Install it and retry."
        ) from exc


def get_expert():
    """Return one expert callable for this env."""
    return expert_policy
