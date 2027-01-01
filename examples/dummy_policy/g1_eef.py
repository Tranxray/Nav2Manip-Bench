"""G1 forward kinematics for the single-frame π0.5 policy."""

import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


URDF_SHA256 = "6cd4e93baf40ca0c173b3af6662eea954b2616d75e4258a6489af7621a42baf0"
# Torso-frame TCP orientations (xyzw) at the navigation rest posture.
# Use the same quaternion hemisphere on every request, including after resets.
REFERENCE = {
    "left": (0.5705761318, 0.4805702483, 0.4655226593, -0.4762181936),
    "right": (0.5284037825, 0.5168509086, 0.4811063542, -0.4713716761),
}
STATE_NAMES = ["base_vx_body", "base_vy_body", "base_vyaw", "torso_lift"]
for side in ("left", "right"):
    STATE_NAMES.extend(f"{side}_eef_{axis}_torso" for axis in ("x", "y", "z", "qx", "qy", "qz", "qw"))
    STATE_NAMES.append(f"{side}_gripper_width")
STATE_NAMES.extend(["head_joint1", "head_joint2"])


def _chain(joints, side):
    link = f"{side}_gripper_tcp_link"
    chain = []
    while link != "torso_base_link":
        joint = joints[link]
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
        rotation = Rotation.from_euler("xyz", rpy)
        axis = None
        if joint.get("type") != "fixed":
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            axis /= np.linalg.norm(axis)
        chain.append((xyz, rotation, axis))
        link = joint.find("parent").get("link")
    return chain[::-1]


class G1State:
    """Convert the two arm slices of a joint22 observation to eef22."""

    def __init__(self, path):
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != URDF_SHA256:
            raise ValueError("Expected galbot_g1.urdf from the benchmark asset bundle")
        joints = {j.find("child").get("link"): j for j in ET.fromstring(raw).findall("joint")}
        self.chains = {side: _chain(joints, side) for side in REFERENCE}

    def __call__(self, state):
        out = np.array(state, dtype=np.float32, copy=True)
        if out.shape != (22,) or not np.isfinite(out).all():
            raise ValueError("Expected a finite joint22 observation")
        for side, start in (("left", 4), ("right", 12)):
            angles = iter(out[start:start + 7])
            position, rotation = np.zeros(3), Rotation.identity()
            for offset, origin, axis in self.chains[side]:
                position += rotation.apply(offset)
                rotation = rotation * origin
                if axis is not None:
                    rotation = rotation * Rotation.from_rotvec(axis * next(angles))
            q = rotation.as_quat()
            out[start:start + 3] = position
            out[start + 3:start + 7] = -q if q @ REFERENCE[side] < 0 else q
        return out
