import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """Jacobian-based expert for Reacher-v5.

    State (10 values):
      0: cos(theta0)   — shoulder joint angle
      1: cos(theta1)   — elbow joint angle
      2: sin(theta0)
      3: sin(theta1)
      4: target x
      5: target y
      6: theta0 dot
      7: theta1 dot
      8: fingertip_x - target_x   (error x)
      9: fingertip_y - target_y   (error y)

    Action (2 values):
      0: torque on shoulder joint  ∈ [-1, 1]
      1: torque on elbow joint     ∈ [-1, 1]

    Strategy: compute the 2-link arm Jacobian from the current joint angles,
    then use the pseudoinverse to find joint velocities that drive the fingertip
    toward the target.  A damping term on joint velocities reduces oscillation.
    """
    th0    = np.arctan2(state[2], state[0])   # shoulder angle
    th1    = np.arctan2(state[3], state[1])   # elbow angle
    th0dot = state[6]
    th1dot = state[7]
    err    = state[8:10]   # fingertip - target (we want this → 0)

    # Jacobian of the 2-link planar arm (L1=0.1, L2=0.11 from MuJoCo body positions)
    L1, L2 = 0.1, 0.11
    J = np.array([
        [-L1 * np.sin(th0) - L2 * np.sin(th0 + th1),  -L2 * np.sin(th0 + th1)],
        [ L1 * np.cos(th0) + L2 * np.cos(th0 + th1),   L2 * np.cos(th0 + th1)],
    ])

    # Desired fingertip velocity: proportional toward target
    desired_vel = -err * 4.0

    # Damped least-squares pseudoinverse — avoids huge torques near singularities.
    # Regular pinv explodes when J is near-singular; damping caps the output magnitude.
    lam = 0.05
    dtheta = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(2), desired_vel)
    dtheta -= np.array([th0dot, th1dot]) * 0.3

    # Scale down so we stay well within ±1 and reduce control cost
    max_torque = np.max(np.abs(dtheta))
    if max_torque > 0.8:
        dtheta = dtheta * 0.8 / max_torque

    return dtheta.astype(np.float32)
