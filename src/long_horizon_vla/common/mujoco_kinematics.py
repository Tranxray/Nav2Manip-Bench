"""Small, index-compatible workspaces for rigid forward kinematics.

The query model contains frame markers, not collision shapes. Never use it for
dynamics, contacts or geomDistance. Collision consumers retain original geometry
and use only the calculated transforms. No live model/data is modified.
"""
from __future__ import annotations

import mujoco
import numpy as np


class KinematicsWorkspace:
    def __init__(self, source):
        self.source = source
        spec = mujoco.MjSpec()
        spec.compiler.fusestatic = False
        bodies = [spec.worldbody]
        for i in range(1, source.nbody):
            body = bodies[int(source.body_parentid[i])].add_body(
                name=f"body_{i}", pos=source.body_pos[i], quat=source.body_quat[i],
                mocap=bool(source.body_mocapid[i] >= 0),
                mass=max(float(source.body_mass[i]), 1e-6),
                inertia=np.maximum(source.body_inertia[i], 1e-6),
                explicitinertial=True,
            )
            bodies.append(body)
            start = int(source.body_jntadr[i])
            for j in range(start, start + int(source.body_jntnum[i])):
                body.add_joint(name=f"joint_{j}", type=mujoco.mjtJoint(int(source.jnt_type[j])),
                               pos=source.jnt_pos[j], axis=source.jnt_axis[j],
                               limited=False)
        for i in range(source.ngeom):
            bodies[int(source.geom_bodyid[i])].add_geom(
                name=f"geom_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[0.001, 0, 0], mass=0, contype=0, conaffinity=0,
                pos=source.geom_pos[i], quat=source.geom_quat[i])
        for i in range(source.nsite):
            bodies[int(source.site_bodyid[i])].add_site(
                name=f"site_{i}", pos=source.site_pos[i], quat=source.site_quat[i],
                size=[0.001, 0, 0])
        self.model = spec.compile()
        for name in ("nbody", "njnt", "nq", "nv", "ngeom", "nsite", "nmocap"):
            if getattr(source, name) != getattr(self.model, name):
                raise ValueError(f"Kinematic workspace changed {name}")
        for name in ("body_parentid", "body_mocapid", "jnt_type", "jnt_qposadr",
                     "jnt_dofadr", "geom_bodyid", "site_bodyid"):
            if not np.array_equal(getattr(source, name), getattr(self.model, name)):
                raise ValueError(f"Kinematic workspace changed {name}")
        self._sync_model()
        self.data = self.new_data()

    def _sync_model(self):
        # These arrays can change without a model reload (object/base poses,
        # calibration, etc.). Mesh frame offsets are already compiled into them.
        for name in ("body_pos", "body_quat", "body_ipos", "body_iquat",
                     "jnt_pos", "jnt_axis", "qpos0", "geom_pos", "geom_quat",
                     "site_pos", "site_quat", "body_sameframe", "body_simple",
                     "geom_sameframe", "site_sameframe"):
            getattr(self.model, name)[:] = getattr(self.source, name)

    def new_data(self):
        return mujoco.MjData(self.model)

    def forward(self, data=None, *, source_data=None):
        data = self.data if data is None else data
        self._sync_model()
        if source_data is not None:
            data.mocap_pos[:] = source_data.mocap_pos
            data.mocap_quat[:] = source_data.mocap_quat
        mujoco.mj_kinematics(self.model, data)
        return data
