"""Damped least-squares control targets for the stock Panda arm and hand.

Only the installed URDF, NumPy and SciPy are required. Positions are metres in
the panda_link0 frame. Angles and angular rates use radians.
"""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _description():
    root = os.getenv("ISAAC_PATH") or os.getenv("ISAAC_SIM_ROOT")
    if not root:
        raise RuntimeError("Use Isaac Sim's Python launcher or set ISAAC_SIM_ROOT.")
    package = Path(root) / "exts/isaacsim.asset.importer.urdf/data/urdf/robots/franka_description"
    return ET.parse(package / "robots/panda_arm_hand.urdf").getroot()


def _vector(node, field):
    return np.fromstring(node.get(field, "0 0 0"), sep=" ")


def _chain(robot):
    # Walk up the tree from the hand so XML ordering does not affect the chain.
    by_child = {j.find("child").get("link"): j for j in robot.findall("joint")}
    frames = []
    child = "panda_hand"
    while child != "panda_link0":
        j = by_child[child]
        origin = j.find("origin")
        pose = np.eye(4)
        if origin is not None:
            pose[:3, :3] = Rotation.from_euler("xyz", _vector(origin, "rpy")).as_matrix()
            pose[:3, 3] = _vector(origin, "xyz")
        index = None if j.get("type") == "fixed" else joint_names.index(j.get("name"))
        axis = None if index is None else _vector(j.find("axis"), "xyz")
        frames.append((pose, index, axis))
        child = j.find("parent").get("link")
    return tuple(reversed(frames))


joint_names = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
qhome = np.array([0., -.5, 0., -2.25, 0., 1.75, np.pi/4, .04, .04])
_robot = _description()
_limits = [_robot.find(f"joint[@name='{j}']/limit") for j in joint_names]
low, high, vel = np.array([[float(lim.get(k)) for k in ("lower", "upper", "velocity")]
                           for lim in _limits]).T
_frames = _chain(_robot)
_joint_axes = np.stack([axis for _, index, axis in _frames if index is not None])


def hand_jacobian(q, tip):
    """Return tool position, hand rotation, and the 6×7 world-frame Jacobian."""
    rotations = Rotation.from_rotvec(_joint_axes * q[:7, None]).as_matrix()
    axes = np.empty((7, 3))
    pivots = np.empty_like(axes)
    hand = np.eye(4)
    for origin, index, axis in _frames:
        hand = hand @ origin
        if index is not None:
            pivots[index] = hand[:3, 3]
            axes[index] = hand[:3, :3] @ axis
            hand[:3, :3] = hand[:3, :3] @ rotations[index]
    point = hand[:3, 3] + tip * hand[:3, 2]
    jacobian = np.vstack((np.cross(axes, point - pivots).T, axes.T))
    return point, hand[:3, :3], jacobian


def ik(q, xyz, yaw, tip):
    """Warm-start eight IK iterations. The caller handles tracking and rate limits.

    The tool points down, with its tip offset along the hand's local +Z axis.
    Returns the best effort joint vector with the two finger positions unchanged.
    """
    target = np.asarray(xyz, dtype=float)
    result = np.array(q, dtype=float, copy=True)
    if result.shape != (9,) or target.shape != (3,) or not np.isfinite([*result, *target, yaw, tip]).all():
        raise ValueError("Expected nine finite joints, a 3D target, yaw and tip offset.")
    desired = Rotation.from_euler("z", yaw).as_matrix() @ np.diag([1., -1., -1.])
    for _ in range(8):
        point, rotation, jac = hand_jacobian(result, tip)
        rot_error = Rotation.from_matrix(desired @ rotation.T).as_rotvec()
        error = np.concatenate([target - point, rot_error])
        if np.linalg.norm(error) < 8e-5:
            break
        correction = jac.T @ np.linalg.solve(jac @ jac.T + 1e-6 * np.eye(6), error)
        result[:7] += correction.clip(-.18, .18)
        result[:7] = result[:7].clip(low[:7] + .002, high[:7] - .002)
    return result
