import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """PD heuristic expert for LunarLanderContinuous-v3.

    State (8 values): x, y, vx, vy, angle, angular_vel, left_contact, right_contact
    Action (2 values): [main_engine, side_engine], each in [-1, 1]

    Steers the lander toward the pad and fires the main engine to control
    descent rate.  Once a leg touches down, stops steering and just dampens
    vertical velocity.
    """
    x, y, vx, vy, angle, angular_vel, lc, rc = state

    # Target angle: lean toward the pad to correct horizontal drift
    angle_targ = np.clip(x * 0.5 + vx * 1.0, -0.4, 0.4)
    # Target hover height: stay slightly above ground when far from centre
    hover_targ = 0.55 * abs(x)

    angle_todo = (angle_targ - angle) * 0.5 - angular_vel * 1.0
    hover_todo = (hover_targ - y) * 0.5 - vy * 0.5

    if lc or rc:  # a leg is on the ground — stop steering, just damp vertical speed
        angle_todo = 0
        hover_todo = -vy * 0.5

    main = np.clip(hover_todo * 20 - 1, -1, 1)   # main engine throttle
    side = np.clip(-angle_todo * 20, -1, 1)        # side thruster

    return np.array([main, side], dtype=np.float32)
