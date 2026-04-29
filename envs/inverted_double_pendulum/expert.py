import numpy as np


# LQR gains computed via finite-difference linearisation around the upright equilibrium.
# State order: [x, th1, th2, xdot, th1dot, th2dot].
# Scale factor 0.2 keeps actions within [-1,1] for typical initial perturbations.
_K = np.array([0.316, 5.245, 18.302, 0.678, 2.744, 2.888]) * 0.2


def expert_policy(state: np.ndarray) -> np.ndarray:
    """LQR expert for InvertedDoublePendulum-v5.

    State (9 values):
      0: cart x position
      1: sin(theta1)   — lower pole angle from vertical
      2: sin(theta2)   — upper pole angle relative to lower
      3: cos(theta1)
      4: cos(theta2)
      5: cart x velocity
      6: theta1 dot
      7: theta2 dot
      8: constraint force (unused)

    Action (1 value):
      0: horizontal force on cart  ∈ [-1, 1]
    """
    x      = state[0]
    th1    = np.arctan2(state[1], state[3])
    th2    = np.arctan2(state[2], state[4])
    xdot   = state[5]
    th1dot = state[6]
    th2dot = state[7]

    s     = np.array([x, th1, th2, xdot, th1dot, th2dot])
    force = -float(_K @ s)

    return np.clip(np.array([force], dtype=np.float32), -1.0, 1.0)
