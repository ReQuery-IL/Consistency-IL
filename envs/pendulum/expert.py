import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """Energy-based swing-up + PD stabilisation for Pendulum-v1.

    State (3 values):
      0: cos(theta)       — 1.0 when upright, -1.0 when hanging
      1: sin(theta)       — 0.0 when upright
      2: angular velocity (rad/s, positive = CCW)

    Action (1 value):
      0: torque  ∈ [-2, 2]

    Strategy:
      - Far from upright: pump mechanical energy toward the upright level using
        a Lyapunov-based controller (torque in direction of motion when under-energised,
        opposing motion when over-energised).
      - Near upright (cos_th > 0.95): switch to PD stabilisation.
    """
    cos_th, sin_th, thdot = state
    th = np.arctan2(sin_th, cos_th)   # angle from upright, ∈ [-π, π]

    g, l, m = 10.0, 1.0, 1.0   # Pendulum-v1 constants

    # Gymnasium's Pendulum is a uniform rod (I = ml²/3), NOT a point mass.
    # KE = 0.5 * I * θ̇² = ml²θ̇²/6.  PE = mg*(l/2)*cos(θ) (CoM at midpoint).
    # At upright (θ=0, θ̇=0): E = mg*(l/2) = 5  ← target
    # At hanging  (θ=π, θ̇=0): E = -mg*(l/2) = -5
    E        = m * l**2 / 6 * thdot**2 + m * g * (l / 2) * cos_th
    E_target = m * g * (l / 2)   # 5.0

    if cos_th > 0.95 and abs(thdot) < 3.0:
        # Near upright and not swinging too fast — PD stabilisation
        kp, kd = 6.0, 1.5
        torque = -kp * th - kd * thdot
    else:
        # Swing-up: apply torque in the direction that moves E toward E_target.
        # u = k * (E_target - E) * sign(θ̇)
        # Proof: dE/dt = u*θ̇ = k*(E_target-E)*|θ̇| → V=(E_target-E)² is Lyapunov-decreasing.
        k = 0.5
        sign_thdot = 1.0 if thdot >= 0 else -1.0
        torque = k * (E_target - E) * sign_thdot

    return np.clip(np.array([torque], dtype=np.float32), -2.0, 2.0)
