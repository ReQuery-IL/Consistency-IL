import numpy as np


def expert_policy(state: np.ndarray) -> np.ndarray:
    """PD gait controller for BipedalWalker-v3.

    State (24 values):
      0:  hull angle (radians; positive = leaning backward in Box2D CCW convention)
      1:  hull angular velocity
      2:  horizontal velocity (normalized)
      3:  vertical velocity
      4:  hip1 angle  (positive = leg forward)
      5:  hip1 angular speed
      6:  knee1 obs   (= raw_angle + 1.0; 1.0 = fully straight, lower = more bent)
      7:  knee1 angular speed
      8:  leg1 ground contact  (1.0 / 0.0)
      9:  hip2 angle
      10: hip2 angular speed
      11: knee2 obs
      12: knee2 angular speed
      13: leg2 ground contact
      14-23: 10 lidar range readings (not used here)

    Action (4 values): [hip1, knee1, hip2, knee2] torques in [-1, 1].
    """
    hull_angle  = state[0]
    hull_angvel = state[1]
    hip1        = state[4];  hip1_v  = state[5]
    knee1       = state[6];  knee1_v = state[7]
    c1          = state[8]
    hip2        = state[9];  hip2_v  = state[10]
    knee2       = state[11]; knee2_v = state[12]
    c2          = state[13]

    def pd(obs, vel, target, kp=5.0, kd=0.3):
        """Return a clipped PD control signal."""
        return float(np.clip(kp * (target - obs) - kd * vel, -1.0, 1.0))

    # ── Gait targets ─────────────────────────────────────────────────────────
    stance_hip  = -0.3
    swing_hip   =  0.4
    stance_knee =  0.9   # near-full extension for push-off
    swing_knee  =  0.45  # bent to clear ground

    if c1 and c2:
        if hip1 >= hip2:
            h1_tgt, k1_tgt = swing_hip,  swing_knee
            h2_tgt, k2_tgt = stance_hip, stance_knee
        else:
            h1_tgt, k1_tgt = stance_hip, stance_knee
            h2_tgt, k2_tgt = swing_hip,  swing_knee
    elif c1 and not c2:
        h1_tgt, k1_tgt = stance_hip, stance_knee
        h2_tgt, k2_tgt = swing_hip,  swing_knee
    elif c2 and not c1:
        h1_tgt, k1_tgt = swing_hip,  swing_knee
        h2_tgt, k2_tgt = stance_hip, stance_knee
    else:
        h1_tgt, k1_tgt = 0.1, 0.5
        h2_tgt, k2_tgt = 0.1, 0.5

    a_hip1  = pd(hip1,  hip1_v,  h1_tgt)
    a_knee1 = pd(knee1, knee1_v, k1_tgt)
    a_hip2  = pd(hip2,  hip2_v,  h2_tgt)
    a_knee2 = pd(knee2, knee2_v, k2_tgt)

    # ── Direct lean correction added to both hips ─────────────────────────
    # hull_angle > 0 = leaning backward → lean_corr < 0 → both hips pulled
    # backward → feet push body forward, resisting the tip.
    # This is applied as an offset AFTER the gait PD so it doesn't distort targets.
    lean_corr = np.clip(-hull_angle * 6.0 - hull_angvel * 1.5, -1.0, 1.0)
    a_hip1 = float(np.clip(a_hip1 + lean_corr * 0.6, -1.0, 1.0))
    a_hip2 = float(np.clip(a_hip2 + lean_corr * 0.6, -1.0, 1.0))

    return np.array([a_hip1, a_knee1, a_hip2, a_knee2], dtype=np.float32)
