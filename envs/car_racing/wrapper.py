import numpy as np
import gymnasium as gym


class CarRacingVectorWrapper(gym.Wrapper):
    """Converts CarRacing-v3's 96×96 pixel observation into a compact vector.

    Observation (10 values):
      0: forward velocity  (car frame, Box2D m/s)
      1: lateral velocity  (car frame, positive = sliding right)
      2: angular velocity  (rad/s, positive = turning left)
      3-5: signed angle to the next 3 track waypoints relative to car heading
           (rad, negative = waypoint is to the right)
      6: max curvature in the next CURVE_NEAR track points  (immediate corner severity)
      7: max curvature in the next CURVE_FAR  track points  (upcoming corner severity)
      8: distance to next sharp corner in track-points / CURVE_FAR  (0=in it, 1=far away)
      9: signed curvature at nearest point (positive = left bend)

    Curvature is the sine of the turning angle between consecutive track segments,
    so it is ≈0 on straights and ±1 on hairpins.

    Action space is unchanged: [steering ∈ [-1,1], gas ∈ [0,1], brake ∈ [0,1]].
    """

    N_AHEAD       = 3    # steering waypoints
    WP_STRIDE     = 5    # track-point spacing between steering waypoints
    CURVE_NEAR    = 20   # track-points for immediate curvature window
    CURVE_FAR     = 80   # track-points for lookahead curvature window
    SHARP_THRESH  = 0.15 # curvature threshold for "sharp corner"

    OFF_TRACK_LIMIT   = 60
    OFF_TRACK_DIST    = 4.0
    OFF_TRACK_PENALTY = -50.0

    def __init__(self, env: gym.Env):
        """Wrap CarRacing with compact vector observations."""
        super().__init__(env)
        n_obs = 3 + self.N_AHEAD + 4   # vel×3 + waypoints + curvature features×4
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32
        )
        self._track_xy: np.ndarray | None = None
        self._curvature: np.ndarray | None = None   # signed curvature at each track point
        self._fwd_sign: int = 1
        self._off_track_count = 0

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _cache_track(self):
        """Build track array, compute curvature map, detect forward direction."""
        track = self.unwrapped.track
        self._track_xy = np.array([[t[2], t[3]] for t in track], dtype=np.float32)
        n = len(self._track_xy)

        # Signed curvature at each point: cross-product of consecutive segment vectors.
        # Positive = bending left (CCW), negative = bending right.
        xy = self._track_xy
        v1 = xy - np.roll(xy, 1, axis=0)   # segment arriving at each point
        v2 = np.roll(xy, -1, axis=0) - xy  # segment leaving each point
        # Normalize
        l1 = np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8
        l2 = np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8
        v1n, v2n = v1 / l1, v2 / l2
        # Signed curvature = cross product (z-component)
        self._curvature = (v1n[:, 0] * v2n[:, 1] - v1n[:, 1] * v2n[:, 0]).astype(np.float32)

        # Detect forward direction
        car   = self.unwrapped.car
        angle = float(car.hull.angle)
        hull_fwd = np.array([-np.sin(angle), np.cos(angle)], dtype=np.float32)
        pos = np.array([car.hull.position.x, car.hull.position.y], dtype=np.float32)
        nearest = int(np.argmin(np.linalg.norm(self._track_xy - pos, axis=1)))

        dir_next = self._track_xy[(nearest + 1) % n] - pos
        dir_prev = self._track_xy[(nearest - 1) % n] - pos
        dir_next /= np.linalg.norm(dir_next) + 1e-8
        dir_prev /= np.linalg.norm(dir_prev) + 1e-8
        self._fwd_sign = 1 if np.dot(hull_fwd, dir_next) >= np.dot(hull_fwd, dir_prev) else -1

    def _curvature_window(self, nearest: int, n_points: int) -> np.ndarray:
        """Return signed curvatures for the next n_points track points ahead."""
        n = len(self._track_xy)
        idxs = [(nearest + self._fwd_sign * k) % n for k in range(1, n_points + 1)]
        return self._curvature[idxs]

    def _vector_obs(self) -> np.ndarray:
        """Convert the current simulator state into vector features."""
        car   = self.unwrapped.car
        pos   = np.array([car.hull.position.x, car.hull.position.y], dtype=np.float32)
        angle = float(car.hull.angle)
        vel   = car.hull.linearVelocity

        # Velocity in car's local frame
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        vel_fwd = -sin_a * vel.x + cos_a * vel.y
        vel_lat =  cos_a * vel.x + sin_a * vel.y
        ang_vel = float(car.hull.angularVelocity)

        # Find nearest track point
        dists   = np.linalg.norm(self._track_xy - pos, axis=1)
        nearest = int(np.argmin(dists))
        n_track = len(self._track_xy)

        # Steering waypoint angles
        wp_angles = []
        for i in range(1, self.N_AHEAD + 1):
            idx   = (nearest + self._fwd_sign * i * self.WP_STRIDE) % n_track
            delta = self._track_xy[idx] - pos
            world_angle = np.arctan2(delta[1], delta[0])
            rel   = world_angle - (np.pi / 2 + angle)
            rel   = (rel + np.pi) % (2 * np.pi) - np.pi
            wp_angles.append(float(rel))

        # Curvature features
        near_curve = self._curvature_window(nearest, self.CURVE_NEAR)
        far_curve  = self._curvature_window(nearest, self.CURVE_FAR)

        max_curve_near = float(np.max(np.abs(near_curve)))
        max_curve_far  = float(np.max(np.abs(far_curve)))

        # Distance to next sharp corner (normalised to [0, 1])
        sharp_idxs = np.where(np.abs(far_curve) > self.SHARP_THRESH)[0]
        if len(sharp_idxs) > 0:
            dist_to_corner = float(sharp_idxs[0]) / self.CURVE_FAR
        else:
            dist_to_corner = 1.0   # no sharp corner in lookahead window

        cur_curvature = float(self._curvature[nearest])

        return np.array(
            [vel_fwd, vel_lat, ang_vel]
            + wp_angles
            + [max_curve_near, max_curve_far, dist_to_corner, cur_curvature],
            dtype=np.float32,
        )

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(self, **kwargs):
        """Reset the env and rebuild cached track features."""
        obs, info = self.env.reset(**kwargs)
        self._cache_track()
        self._off_track_count = 0
        return self._vector_obs(), info

    def step(self, action):
        """Step the env and apply off-track termination logic."""
        _, reward, terminated, truncated, info = self.env.step(action)
        vec_obs = self._vector_obs()

        car     = self.unwrapped.car
        pos     = np.array([car.hull.position.x, car.hull.position.y], dtype=np.float32)
        min_dist = float(np.min(np.linalg.norm(self._track_xy - pos, axis=1)))
        if min_dist > self.OFF_TRACK_DIST:
            self._off_track_count += 1
        else:
            self._off_track_count = 0

        if self._off_track_count >= self.OFF_TRACK_LIMIT and not terminated:
            terminated = True
            reward    += self.OFF_TRACK_PENALTY
            self._off_track_count = 0

        return vec_obs, reward, terminated, truncated, info
