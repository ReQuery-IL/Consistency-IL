import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """Energy-pumping expert for MountainCarContinuous-v0.

    State (2 values):
      0: position  ∈ [-1.2, 0.6]   (goal is position > 0.45)
      1: velocity  ∈ [-0.07, 0.07]

    Action (1 value):
      0: push  ∈ [-1, 1]  (negative = left, positive = right)

    Strategy: push in the direction of current velocity to build momentum.
    Once enough momentum is built the car crests the right hill naturally.
    Near the goal, always push right to finish quickly.
    """
    pos, vel = state

    if pos > 0.1:
        # Close enough to the goal — commit to pushing right
        push = 1.0
    elif abs(vel) < 1e-3:
        # Nearly stationary — start swinging left to build momentum
        push = -1.0
    else:
        # Pump energy: push in whichever direction we're moving
        push = np.sign(vel)

    return np.array([push], dtype=np.float32)
