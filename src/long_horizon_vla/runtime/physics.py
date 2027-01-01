"""Headless MuJoCo runtime for the rigid G1 benchmark scenes."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from long_horizon_vla.common.quaternion import wxyz_to_xyzw, xyzw_to_wxyz
from .snapshot import PhysicsSnapshot, RigidBodyStateIndex


class Model:
    """Keep the named lookups used by the task alongside MuJoCo's numeric arrays."""

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def body_name2id(self, name):
        return self._model.body(name).id

    def body_id2name(self, index):
        return self._model.body(int(index)).name


class Data:
    def __init__(self, model, data):
        self._data = data
        self._model = model

    def __getattr__(self, name):
        return getattr(self._data, name)

    def _mocap(self, name):
        i = int(self._model.body(name).mocapid[0])
        if i < 0:
            raise KeyError(name)
        return i

    def get_mocap_pos(self, name):
        return self._data.mocap_pos[self._mocap(name)]

    def get_mocap_quat(self, name):
        return self._data.mocap_quat[self._mocap(name)]


class Mesh:
    """One scene prim, with a fixed or floating root and optional child bodies."""

    def __init__(self, sim, path):
        import mujoco

        self.sim, self.prim_path = sim, path
        self.model = sim.model
        self.logical_root_body_name = self.root_body_name = path
        self.root = self.model.body_name2id(path)
        self._root_free_joint_qpos = None
        first = int(self.model.body_jntadr[self.root])
        if first >= 0 and self.model.jnt_type[first] == mujoco.mjtJoint.mjJNT_FREE:
            self._root_free_joint_qpos = int(self.model.jnt_qposadr[first])
        self._names = {path: path}
        for i in range(self.root + 1, self.model.nbody):
            if self.model.body_parentid[i] < self.root:
                break
            name = self.model.body(i).name
            if name:
                self._names[name.removeprefix(path + "/")] = name

    def _ensure_bound(self):
        if self.sim.model is not self.model:
            raise RuntimeError("Object belongs to an earlier scene")

    def get_body_names(self):
        return list(self._names)

    def _resolve_prefixed_name(self, name, kind, strict=True):
        if kind != "body":
            raise ValueError(kind)
        return self._names[name] if strict else self._names.get(name)

    def get_world_pose(self):
        d = self.sim.data
        return d.xpos[self.root].copy(), wxyz_to_xyzw(d.xquat[self.root])

    def set_world_pose(self, pose, *, forward=True):
        position, quat = pose[:3], xyzw_to_wxyz(pose[3:])
        offset = self._root_free_joint_qpos
        if offset is None:
            self.model.body_pos[self.root] = position
            self.model.body_quat[self.root] = quat
        else:
            self.sim.data.qpos[offset:offset + 7] = [*position, *quat]
        if forward:
            self.sim.forward()


class MujocoSimulator:
    """One independent model and callback registry per evaluation environment."""

    def __init__(self, config):
        from .mjcf import Scene

        self.config = config
        self.world = Scene(config)
        self._callbacks = {}
        self._objects = {}
        self._robots = {}

    def add_mocap(self, **parameters):
        self.world.add_mocap(**parameters)

    def _compile_mujoco_model(self):
        import mujoco

        return mujoco.MjModel.from_xml_string(self.world.get_xml())

    def initialize(self, key_callback=None):
        import mujoco
        from .robot import G1Robot

        scene = self.config.scene_config
        robot, = scene.robots
        model = self._compile_mujoco_model()
        data = mujoco.MjData(model)
        self.model, self.data = Model(model), Data(model, data)
        self.robot = G1Robot(model, data, robot)
        self._robots = {robot.prim_path: dict(config=robot, instance=self.robot)}
        self._objects = {
            obj.prim_path: dict(config=obj, instance=Mesh(self, obj.prim_path))
            for obj in scene.objects if obj.prim_path in self.world.objects
        }
        # Sealed snapshots use one entry per mesh, followed by the robot
        # base and each named link. The base pose includes the base_link offset.
        paths = list(self._objects)
        ids = [self._objects[key]["instance"].root for key in paths]
        categories = ["mesh"] * len(paths)
        for i in range(1, model.nbody):
            name = model.body(i).name
            if name == robot.prim_path or (name.startswith(robot.prim_path + "/") and "/" not in name[len(robot.prim_path)+1:]):
                paths.append(name)
                ids.append(self.robot._base_link_body_id if name == robot.prim_path else i)
                categories.append("robot")
        self._paths, self._ids, self._categories = paths, np.asarray(ids), categories
        self._hash = PhysicsSnapshot.compute_mapping_hash(paths)
        self._reset_data()

    def _reset_data(self):
        import mujoco

        mujoco.mj_resetData(self.model._model, self.data._data)
        self.robot.servo = None
        self.forward()
        state = self.robot.initial_joint_state
        if state is not None:
            self.robot.set_joint_state(state, immediate=True)
        self.forward()

    def reset(self):
        self._reset_data()

    def _object_stores(self):
        return self._objects, self._robots

    def _get_object_entry(self, path):
        return self._robots.get(path) or self._objects[path]

    def has_object(self, path):
        return path in self._objects or path in self._robots

    def get_robot(self, path):
        return self._robots[path]["instance"]

    def get_object(self, path):
        return self._get_object_entry(path)["instance"]

    def get_simulation_time(self):
        return self.data.time

    def get_physics_snapshot(self):
        rigid = RigidBodyStateIndex(
            prim_paths=self._paths, categories=self._categories,
            positions=self.data.xpos[self._ids],
            orientations=wxyz_to_xyzw(self.data.xquat[self._ids]),
            mapping_hash=self._hash, mapping_hash_algorithm="blake2b-128",
        )
        return PhysicsSnapshot(
            simulation_time=self.data.time, physics_timestep=self.model.opt.timestep,
            rigid_body_state_index=rigid, current_joint_states=[self.robot.current_state()],
            target_joint_states=[self.robot.target_state()],
        )

    def set_physics_snapshot(self, snapshot, *, apply_rigid=True, apply_joints=True,
                             apply_deformables=False):
        if apply_deformables and snapshot.deformable_body_states:
            raise ValueError("G1 benchmark episodes require rigid bodies")
        if apply_rigid:
            rigid = snapshot.rigid_body_state_index
            poses = {p: [*x, *q] for p, x, q in zip(
                rigid.prim_paths, rigid.positions, rigid.orientations, strict=True)}
            for item in snapshot.rigid_body_states:
                poses[item.prim_path] = [*item.position, *item.orientation]
            # The dataset can contain extra parked candidates. Match by prim
            # path even if the live subset and its ordering are different.
            for path in self._objects.keys() & poses.keys():
                self.get_object(path).set_world_pose(poses[path], forward=False)
            for path in self._robots.keys() & poses.keys():
                self.robot.set_world_pose(poses[path])
        if apply_joints:
            for path in self._robots:
                current = next((x for x in snapshot.current_joint_states if x.prim_path == path), None)
                target = next((x for x in snapshot.target_joint_states if x.prim_path == path), None)
                self.robot.restore_joints(current, target)
        # The recorded clock includes settlement. Evaluation starts at reset time.
        self.forward()

    def physics_callback_exists(self, name):
        return name in self._callbacks

    def add_physics_callback(self, name, callback, *, priority):
        self._callbacks[name] = (priority, callback)

    def remove_physics_callback(self, name):
        del self._callbacks[name]

    def forward(self):
        import mujoco

        mujoco.mj_forward(self.model._model, self.data._data)

    def step(self, num_steps, render=False):
        import mujoco

        callbacks = sorted(self._callbacks.values(), key=lambda pair: pair[0])
        before = [f for p, f in callbacks if p < 0]
        after = [f for p, f in callbacks if p >= 0]
        for _ in range(num_steps):
            self.robot.update_servo()
            for callback in before:
                callback()
            mujoco.mj_step(self.model._model, self.data._data)
            for callback in after:
                callback()

    def get_contacts(self, *, include_force=False):
        contacts = []
        m = self.model._model
        for index, contact in enumerate(self.data.contact):
            row = SimpleNamespace(position=contact.pos.copy(), distance=float(contact.dist))
            for side, gid in enumerate(contact.geom, 1):
                body = int(m.geom_bodyid[gid])
                direct = m.body(body).name
                while body and not m.body(body).name:
                    body = int(m.body_parentid[body])
                setattr(row, f"geom{side}_id", int(gid))
                setattr(row, f"geom{side}_name", m.geom(int(gid)).name)
                setattr(row, f"direct_body{side}_name", direct)
                setattr(row, f"body{side}_name", m.body(body).name)
                setattr(row, f"body{side}_name_resolution", "body_name" if direct else "ancestor_body_name")
            if include_force:
                import mujoco
                row.force = np.zeros(6)
                mujoco.mj_contactForce(m, self.data._data, index, row.force)
            contacts.append(row)
        return contacts

    def get_contacts_for_object(self, path):
        return [c for c in self.get_contacts() if any(
            p == path or p.startswith(path + "/") for p in (c.body1_name, c.body2_name))]

    def close(self):
        self._callbacks.clear()
        self._objects.clear()
        self._robots.clear()
        self.robot = self.model = self.data = None
