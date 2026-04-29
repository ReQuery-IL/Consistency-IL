import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """Heuristic driver for CarRacing-v3 (via CarRacingVectorWrapper).

    State (10 values):
      0: forward velocity
      1: lateral velocity  (positive = sliding right)
      2: angular velocity  (positive = turning left)
      3-5: signed angles to next 3 waypoints (rad, negative = track is right)
      6: max curvature in next ~20 track points  (immediate)
      7: max curvature in next ~80 track points  (lookahead)
      8: normalised distance to next sharp corner  (0=in it, 1=far away)
      9: signed curvature at current position

    Strategy:
      - Steer toward waypoints.
      - On a straight (dist_to_corner high, lookahead curvature low) → full gas.
      - Corner approaching (dist_to_corner dropping) → brake early.
      - In corner (immediate curvature high) → slow, steer hard.
    """
    vel_fwd        = state[0]
    ang_vel        = state[2]
    wp             = state[3:6]    # 3 waypoint angles
    curve_imm      = state[6]      # max curvature in immediate window
    curve_ahead    = state[7]      # max curvature in far lookahead window
    dist_to_corner = state[8]      # 0 = in corner, 1 = far from corner

    # ── Steering ─────────────────────────────────────────────────────────────
    target_angle = 0.6 * wp[0] + 0.3 * wp[1] + 0.1 * wp[2]
    # Deadband only on near-straights; scale P gain up for larger angles.
    if abs(target_angle) < 0.08:
        target_angle = 0.0
    steer_gain = 1.0 + 2.0 * min(abs(target_angle) / 0.5, 1.0)  # 1.0 on straights → 3.0 in hard corners
    steer = np.clip(-target_angle * steer_gain + ang_vel * 0.8, -1.0, 1.0)

    # ── Speed planning ───────────────────────────────────────────────────────
    straight_bonus = dist_to_corner * 20.0
    proximity = 1.0 - dist_to_corner           # 0 = far from corner, 1 = in corner
    corner_penalty = curve_imm * 50.0 + curve_ahead * 20.0 * proximity  # lighter speed penalty
    target_vel = np.clip(45.0 + straight_bonus - corner_penalty, 15.0, 65.0)

    speed_err = target_vel - vel_fwd
    gas   = float(np.clip(speed_err * 0.08,  0.0, 1.0))
    # Only brake when meaningfully over target — deadband prevents noise-triggered braking.
    brake = float(np.clip((-speed_err - 5.0) * 0.12, 0.0, 1.0))

    # Always keep a little gas so the car never fully stalls
    gas = max(gas, 0.08)

    return np.array([steer, gas, brake], dtype=np.float32)
