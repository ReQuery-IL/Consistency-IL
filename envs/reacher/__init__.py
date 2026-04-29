from .expert import expert_policy


WRAPPER_CLS = None
CONTROL_SCHEME_NAME = None
EXPERT_DEMO_RENDER_FPS = None


def ensure_registered() -> None:
    """Ensure optional dependencies are available for this env."""
    return None


def get_expert():
    """Return one expert callable for this env."""
    return expert_policy
