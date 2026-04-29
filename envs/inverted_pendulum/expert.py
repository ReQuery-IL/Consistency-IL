import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """PD expert for InvertedPendulum-v5.

    State (4 values):
      0: cart x position
      1: cart x velocity
      2: pole angle from vertical (rad)
      3: pole angular velocity

    Action (1 value):
      0: horizontal force on cart  ∈ [-3, 3]

    Strategy: PD controller that drives both the pole angle and cart position to zero.
    Pole angle term dominates — position term gently re-centres the cart.
    """
    x, theta, xdot, thetadot = state   # obs = [qpos, qvel] = [x, theta, xdot, thetadot]
    # Actuator gear ratio is 100, so effective force = action * 100 N.
    # Stability requires kp_theta > 1.5; keep kp_theta < 15 so action stays
    # linear (unsaturated) up to the 0.2 rad termination boundary.
    force = theta * 12.0 + thetadot * 2.5 + x * 0.5 + xdot * 1.5
    return np.clip(np.array([force], dtype=np.float32), -3.0, 3.0)
