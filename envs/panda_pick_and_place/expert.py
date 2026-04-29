import numpy as np


# Flat obs layout (25 dims) produced by PandaPickAndPlaceWrapper:
#   [0:3]   ee_pos          end-effector XYZ
#   [3:6]   ee_vel          end-effector velocity
#   [6]     fingers_width   0.0 = open, ~0.08 = closed
#   [7:10]  obj_pos         object XYZ
#   [10:13] obj_vel         object linear velocity
#   [13:16] obj_ang_vel     object angular velocity
#   [16:19] rel_obj_fingers relative object-to-finger vector
#   [19:22] achieved_goal   = obj_pos (redundant but kept for layout)
#   [22:25] desired_goal    target XYZ

_HOVER_Z_OFFSET = 0.15   # height above the object for the hover phase
_CLOSE_THRESH   = 0.06   # fingers_width below this → treat gripper as closed
_OPEN_THRESH    = 0.07   # fingers_width above this → treat gripper as open
_XY_TOL         = 0.04   # XY alignment tolerance before descending
_GRASP_TOL      = 0.02   # ee-to-object distance to trigger closing
_HOLD_TOL       = 0.08   # ee-to-object distance to consider the object held
_GAIN           = 5.0    # proportional gain for Cartesian position control


def expert_policy(state: np.ndarray) -> np.ndarray:
    """Stateless heuristic expert for PandaPickAndPlace-v3.

    State (25 values):
      0:2   end-effector XYZ
      3:5   end-effector velocity
      6     gripper finger width
      7:9   object XYZ
      22:24 desired goal XYZ

    Action (4 values):
      0:2   end-effector delta command  ∈ [-1, 1]
      3     gripper command             ∈ [-1, 1]

    Strategy: keep the gripper open, move to a hover point above the object,
    descend once XY-aligned, close to grasp, then move toward the goal and
    open again when the object is close enough to the target.
    """
    ee_pos        = state[0:3]
    fingers_width = state[6]
    obj_pos       = state[7:10]
    goal_pos      = state[22:25]

    hover_pos = obj_pos + np.array([0.0, 0.0, _HOVER_Z_OFFSET], dtype=np.float32)
    gripper_open = fingers_width > _OPEN_THRESH
    # Treat the object as held when the gripper is closed and the object stays near the ee.
    holding = fingers_width < _CLOSE_THRESH and np.linalg.norm(ee_pos - obj_pos) < _HOLD_TOL

    if holding:
        delta = goal_pos - ee_pos
        at_goal = np.linalg.norm(obj_pos - goal_pos) < 0.05
        gripper_cmd = 1.0 if at_goal else -1.0
        return np.clip(np.array([*(_GAIN * delta), gripper_cmd], dtype=np.float32), -1.0, 1.0)

    if not gripper_open:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    xy_aligned = np.linalg.norm(ee_pos[:2] - obj_pos[:2]) < _XY_TOL
    if not xy_aligned:
        delta = hover_pos - ee_pos
        return np.clip(np.array([*(_GAIN * delta), 1.0], dtype=np.float32), -1.0, 1.0)

    if np.linalg.norm(ee_pos - obj_pos) > _GRASP_TOL:
        delta = obj_pos - ee_pos
        return np.clip(np.array([*(_GAIN * delta), 1.0], dtype=np.float32), -1.0, 1.0)

    return np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
