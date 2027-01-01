"""Apply packaged G1 certificate commands to a native MuJoCo model and data."""

from __future__ import annotations

import numpy as np

from long_horizon_vla.benchmark.runtime import ROBOT_CONTACTS_OFF
from long_horizon_vla.runtime import cylinder
from long_horizon_vla.runtime.drive import BaseServo, G1Drive
from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth


class ControlFailure(RuntimeError):
    """A collision prevented the current command from completing."""


class NativeControl(G1Drive):
    """One instance per episode. Call close() if playback stops during navigation."""

    def __init__(self, model, data, mapping, after_substep=None):
        super().__init__(model, data, mapping["root_body_name"])
        self.after_substep = after_substep
        self.robot = mapping["robot_prim_path"]
        self.target = mapping.get("target_prim_path")
        self.prefix = mapping.get("cylinder")
        self.index = 0
        self._mask = None

    def _contacts(self, enabled):
        model, ids = self.model, self.geoms
        if enabled:
            model.geom_contype[ids], model.geom_conaffinity[ids] = self._mask
            self._mask = None
        else:
            self._mask = model.geom_contype[ids], model.geom_conaffinity[ids]
            model.geom_contype[ids] = model.geom_conaffinity[ids] = 0
        self.mj.mj_forward(model, self.data)

    def close(self):
        if self._mask is not None:
            self._contacts(True)

    def _navigation(self, command, *, online=False):
        stamped = command is not None and command.metadata.get(ROBOT_CONTACTS_OFF)
        prefix = self.prefix
        if stamped and prefix is None:
            raise ValueError("Navigation commands require the packaged cylinder map")
        if online and stamped and prefix.held_targets is None:
            # The closed-loop rule measures the first command against S0.
            # At this boundary the G1 reset info has no measured gripper
            # aperture. PolicySource uses the closed command in that case.
            targets = {name: float(self.data.qpos[self.model.jnt_qposadr[self.joints[name]]])
                       for name in cylinder._targets(command)}
            prefix.hold(targets, {key: 0.0 for key in cylinder._widths(command)})
        if stamped and prefix.switched_at is None and not prefix.moves_other_parts(command):
            if online:
                command = prefix.hold_other_parts(command)
                command.metadata.update(kinematic_chassis_pose=True, lock_non_chassis_joints=True)
            if self._mask is None:
                self._contacts(False)
            xy = self.data.qpos[self.model.jnt_qposadr[self.base[:2]]]
            return prefix.apply(command, xy, self.index)
        if self._mask is not None:
            self._contacts(True)
            prefix.switched_at = self.index
            prefix.switch_overlaps = cylinder.robot_overlaps(
                self.model, self.data, cylinder.body_owners(self.model), self.robot,
                ignore_prims=[self.target], tolerance_m=prefix.rules.switch_overlap_tolerance_m,
            )
            if prefix.switch_overlaps:
                raise ControlFailure("cylinder_switch_overlap")
        if stamped:
            if prefix.switched_at is None:
                prefix.switched_at = self.index
            return cylinder.exact_command(command)
        return command

    def _apply(self, command):
        fields, meta = command.command, command.metadata
        immediate = bool(meta.get("lock_non_chassis_joints"))
        kinematic = bool(meta.get("kinematic_chassis_pose"))
        for state in fields.get("joint_states", []):
            if state.prim_path != self.robot:
                raise ValueError(f"Unexpected certificate joint owner {state.prim_path}")
            ids = [self.joints[name] for name in state.names]
            if state.positions is not None:
                self._positions(ids, state.positions, immediate)
            if state.velocities is not None:
                self.set_velocities(ids, state.velocities, immediate)

        for body in fields.get("rigid_body_states", []):
            if body.prim_path != self.robot or body.name != cylinder.CHASSIS_BODY:
                continue
            if not kinematic:
                self.servo = BaseServo(body)
                continue
            self.servo = None
            x, y, z, w = body.orientation
            yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            self._positions(self.base, [*body.position[:2], yaw], True)

        widths = fields.get("gripper_widths", {})
        for key in ("right_gripper", "left_gripper"):
            width = widths.get(key, fields.get(key + "_width"))
            if width is not None:
                j = self.joints[key + "_joint"]
                self.data.ctrl[self.actuator[j]] = desc_gripper_width_to_angle_depth(max(0.0, width))[0]

        if immediate and meta.get("ghost_substep_joint_lock"):
            ids = [j for j in self.joints.values() if kinematic or j not in self.base]
            q = self.model.jnt_qposadr[ids]
            targets = self.data.qpos[q]
            if not np.isfinite(targets).all():
                raise ValueError("Non-finite ghost joint target")
            return q, self.model.jnt_dofadr[ids], targets
        return None

    def _project(self, lock):
        q, v, pose = lock
        self.data.qpos[q] = pose
        self.data.qvel[v] = self.data.qacc[v] = self.data.qacc_warmstart[v] = 0

    def step(self, command, substeps, *, online=False):
        """Apply one eval_command and advance exactly substeps physics ticks."""
        if substeps < 1:
            raise ValueError("Expected positive substeps")
        command = self._navigation(command, online=online)
        lock = self._apply(command) if command is not None else None
        for _ in range(substeps):
            self.update_servo()
            if lock is not None:
                self._project(lock)
            self.mj.mj_step(self.model, self.data)
            if lock is not None:
                self._project(lock)
                self.mj.mj_forward(self.model, self.data)
            if self.after_substep is not None:
                self.after_substep()
        self.index += 1
        return command
