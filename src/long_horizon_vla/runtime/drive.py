"""G1 MuJoCo drives shared by interactive evaluation and certificate playback."""
from __future__ import annotations

import numpy as np

from . import cylinder


class BaseServo:
    """Track a world-frame target until replaced or settled for half a second."""

    def __init__(self, state):
        from scipy.spatial.transform import Rotation

        self.target = state.position[:2]
        self.rotation = Rotation.from_quat(state.orientation)
        self.integral = np.zeros(3)
        self.previous = np.zeros(3)
        self.inside_since = None

    def velocity(self, data, body, dt):
        from scipy.spatial.transform import Rotation

        # Use the last forward pass's body pose, which can differ from qpos
        # immediately after integration. MuJoCo stores quaternions scalar first.
        measured = Rotation.from_quat(np.roll(data.xquat[body], -1))
        yaw = (self.rotation * measured.inv()).as_euler("xyz")[2]
        error = np.array([*self.target, yaw])
        error[:2] -= data.xpos[body, :2]
        distance = np.linalg.norm(error[:2])
        if max(distance, abs(yaw)) >= 0.01:
            self.inside_since = None
        elif self.inside_since is None:
            self.inside_since = data.time
        elif data.time - self.inside_since >= 0.5:
            delta = abs(distance - np.linalg.norm(self.previous[:2]))
            if max(delta, abs(abs(yaw) - abs(self.previous[2]))) < 0.001:
                return None

        self.integral = np.clip(self.integral + error * dt, -0.5, 0.5)
        rate = (error - self.previous) / dt
        self.previous = error
        command = 50.0 * error + 0.1 * self.integral + 0.2 * rate
        scale = np.clip(np.array([distance, distance, abs(yaw)]) / 0.0002, 0.1, 1)
        return np.clip(command * scale, -2.0, 2.0)


class G1Drive:
    """Resolve actuators once per compiled robot. Positions and velocities use distinct addresses."""

    def __init__(self, model, data, root_body_name):
        import mujoco

        self.mj = mujoco
        self.model, self.data = model, data
        self.servo = None
        root = model.body(root_body_name).id
        if root <= 0:
            raise ValueError("Invalid robot root")
        # MuJoCo orders each parent before its children. Include anonymous
        # collision bodies, but never the scene or the grasped object.
        owned = np.zeros(model.nbody, dtype=bool)
        owned[root] = True
        for body in range(root + 1, model.nbody):
            owned[body] = owned[model.body_parentid[body]]
        self.geoms = np.flatnonzero(owned[model.geom_bodyid])
        if not self.geoms.size:
            raise ValueError("Robot has no geoms")
        self.joints = {}
        for j in np.flatnonzero(owned[model.jnt_bodyid]):
            name = model.joint(int(j)).name.rsplit("/", 1)[-1]
            if name in self.joints:
                raise ValueError(f"Ambiguous robot joint {name}")
            self.joints[name] = int(j)
        self.base = [self.joints[key] for key in cylinder.CHASSIS_JOINTS]
        self.chassis = next(
            int(i) for i in np.flatnonzero(owned)
            if model.body(int(i)).name.rsplit("/", 1)[-1] == cylinder.CHASSIS_BODY
        )
        self.actuator = {
            int(joint): i for i, joint in enumerate(model.actuator_trnid[:, 0])
            if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        }
        self.drive = [self.actuator[j] for j in self.base]

    def _positions(self, ids, values, immediate):
        data = self.data
        touched = []
        for j, value in zip(ids, values, strict=True):
            if np.isnan(value):
                continue
            if immediate:
                data.qpos[self.model.jnt_qposadr[j]] = value
                touched.append(self.model.jnt_dofadr[j])
            if j in self.actuator and j not in self.base:
                data.ctrl[self.actuator[j]] = value
            elif immediate and j in self.base:
                data.ctrl[self.actuator[j]] = 0.0
        if immediate:
            # Forward dynamics can repopulate accelerations and actuator forces.
            fields = (data.qvel, data.qacc, data.qacc_warmstart, data.qfrc_applied, data.qfrc_actuator)
            for array in fields:
                array[touched] = 0
            self.mj.mj_forward(self.model, data)
            for array in fields:
                array[touched] = 0

    def set_velocities(self, ids, values, immediate):
        for j, v in zip(ids, values, strict=True):
            if np.isnan(v):
                continue
            if immediate or j not in self.base:
                self.data.qvel[self.model.jnt_dofadr[j]] = v
            if j in self.base:
                self.data.ctrl[self.actuator[j]] = v
        if immediate:
            self.mj.mj_forward(self.model, self.data)

    def update_servo(self):
        if self.servo is not None:
            velocity = self.servo.velocity(self.data, self.chassis, self.model.opt.timestep)
            if velocity is None:
                self.servo = None
                self.data.ctrl[self.drive] = 0.0
            else:
                self.data.ctrl[self.drive] = velocity
