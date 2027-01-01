"""MuJoCo contact configuration shared by Momanip environments."""

import os
import sys
import functools
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from long_horizon_vla.runtime.physics import MujocoSimulator


class MomanipMujocoSimulator(MujocoSimulator):
    """Use distributed mesh contacts for objects, furniture and robot grippers."""

    def _compile_mujoco_model(self):
        flags = self.world.options.find("flag")
        if flags is None:
            flags = ET.SubElement(self.world.options, "flag")
        flags.set("multiccd", "enable")
        model = super()._compile_mujoco_model()
        prepare_candidate_sleep(model)
        recorded_profile = (self.config.scene_config.info or {}).get("momanip_leg_pd_profile")
        requested_profile = os.environ.get("MOMANIP_LEG_PD_PROFILE")
        if recorded_profile and requested_profile and recorded_profile != requested_profile:
            raise ValueError("Recorded and requested leg PD profiles differ")
        leg_profile = recorded_profile or requested_profile or "asset"
        if leg_profile != "asset":
            if leg_profile not in {"legacy_gains", "distal_legacy", "balanced_gains"}:
                raise ValueError(f"Unknown MOMANIP_LEG_PD_PROFILE: {leg_profile}")
            from long_horizon_vla.common.momanip_galbot_assets import get_momanip_galbot_asset_profile

            if get_momanip_galbot_asset_profile().robot_asset_family != "g1_v230_a25":
                raise ValueError("Leg gain candidates require the G1 v2.3 asset")
            root = self.config.scene_config.robots[0].prim_path
            apply_leg_gain_profile(
                model,
                [f"{root}/leg_joint{i}" for i in range(1, 6)],
                profile=leg_profile,
            )
            print(f"MOMANIP_LEG_PD_PROFILE={leg_profile}; asset force limits retained",
                  file=sys.stderr, flush=True)
        if os.environ.get("MOMANIP_PHYSICS_RELEASE_XML_AFTER_COMPILE") == "1":
            # The compiled model owns its arrays. The compiler's retained XML
            # can otherwise remain resident throughout expensive reset planning.
            # Opt in only for paths that do not use mj_saveLastXML/get_xml.
            from long_horizon_vla.compat.mujoco_compiler_memory import (
                release_last_xml_and_trim_heap,
            )

            release_last_xml_and_trim_heap()
        return model

    def initialize(self, key_callback=None):
        result = super().initialize(key_callback=key_callback)
        if os.environ.get("MOMANIP_INACTIVE_CANDIDATE_SLEEP") == "1":
            for store in self._object_stores():
                for entry in store.values():
                    install_static_pose_refresh(entry["instance"])
        self._capture_robot_base_offsets()
        return result

    def reset(self, *args, **kwargs):
        self._restore_robot_base_offsets()
        return super().reset(*args, **kwargs)

    def _robot_base_body_ids(self):
        ids = []
        for entry in (getattr(self, "_robots", None) or {}).values():
            body_id = getattr(entry.get("instance"), "_base_link_body_id", None)
            if body_id is not None:
                ids.append(int(body_id))
        return ids

    def _capture_robot_base_offsets(self):
        model = self.model._model
        self._initial_robot_base_offsets = (
            id(model), {i: model.body_pos[i].copy() for i in self._robot_base_body_ids()})

    def _restore_robot_base_offsets(self):
        """Start every reset from the robot base link offsets left by initialize.

        A 7-D robot ``set_world_pose`` moves the base link's *model* body_pos z
        incrementally (``+= z - xpos``), so each reset inherits the last bits of
        the previous one: the first reset in a process and every later reset
        of the same snapshot differ, and replays of identical commands diverge.
        Restoring the initialize-time rows (and forwarding so xpos matches)
        makes every reset equal to the first one in a fresh process.
        """
        captured = getattr(self, "_initial_robot_base_offsets", None)
        model = self.model._model
        if captured is None or captured[0] != id(model):
            self._capture_robot_base_offsets()
            return
        changed = False
        for body_id, row in captured[1].items():
            if not np.array_equal(model.body_pos[body_id], row):
                model.body_pos[body_id] = row
                changed = True
        if changed:
            mujoco.mj_forward(model, self.data._data)


def apply_legacy_leg_gains(model, actuator_names, *, distal_only=False):
    apply_leg_gain_profile(model, actuator_names,
                           profile="distal_legacy" if distal_only else "legacy_gains")


def apply_leg_gain_profile(model, actuator_names, *, profile):
    """Apply absolute, repeatable G1 gains without changing physics limits."""
    if profile not in {"legacy_gains", "distal_legacy", "balanced_gains"}:
        raise ValueError(f"Unknown leg gain profile: {profile}")
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in actuator_names]
    if len(ids) != 5 or len(set(ids)) != 5 or any(i < 0 for i in ids):
        raise ValueError("Expected five distinct leg actuators")
    if any(model.actuator_gaintype[i] != mujoco.mjtGain.mjGAIN_FIXED
           or model.actuator_biastype[i] != mujoco.mjtBias.mjBIAS_AFFINE for i in ids):
        raise ValueError("Leg gain candidate requires fixed-gain affine position actuators")
    # Joint names are supplied in leg_joint1..5 order. Preserve the first
    # three lift joints to avoid slowing commanded torso motion.
    if profile == "distal_legacy":
        ids = ids[3:]
    model.actuator_gainprm[ids, 0] = 10000.0
    model.actuator_biasprm[ids, 1] = -10000.0
    model.actuator_biasprm[ids, 2] = -2000.0
    if profile == "balanced_gains":
        # G1 v2.3 lift joints: 4x source stiffness and 3x source damping.
        # Absolute values keep repeated application/model rebuilds idempotent.
        kp = np.array([8660.0, 8660.0, 4080.0]) * 4
        kv = np.array([727.186, 566.841, 221.827]) * 3
        model.actuator_gainprm[ids[:3], 0] = kp
        model.actuator_biasprm[ids[:3], 1] = -kp
        model.actuator_biasprm[ids[:3], 2] = -kv


def install_static_pose_refresh(obj):
    """Refresh static transforms through the existing per-object pose API.

    No vendored/global methods are patched. Current bindings are read on every
    call so registered objects can survive model rebuilds. Ordinary forward calls
    must not disable sleep, because doing so wakes every tree.
    """
    if getattr(obj, "_momanip_static_sleep_refresh", False):
        return
    original = obj.set_world_pose

    @functools.wraps(original)
    def set_world_pose(pose):
        model = getattr(obj.model, "_model", obj.model)
        sleep = int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        refresh = (obj._root_free_joint_qpos is None and
                   model is not None and model.opt.enableflags & sleep)
        if not refresh:
            return original(pose)
        model.opt.enableflags &= ~sleep
        try:
            return original(pose)  # Includes mj_forward after body_pos/body_quat.
        finally:
            model.opt.enableflags |= sleep

    obj.set_world_pose = set_world_pose
    obj._momanip_static_sleep_refresh = True


def prepare_candidate_sleep(model):
    """Apply the shared sleep policy before allocating data for any new model."""
    if os.environ.get("MOMANIP_INACTIVE_CANDIDATE_SLEEP") == "1":
        model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        model.tree_sleep_policy[:] = mujoco.mjtSleepPolicy.mjSLEEP_NEVER


def configure_candidate_sleep(model, body_ids, enabled):
    """Only wholly owned inactive trees may sleep; shared trees fail closed."""
    if os.environ.get("MOMANIP_INACTIVE_CANDIDATE_SLEEP") != "1":
        return
    if not model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP):
        raise RuntimeError("Candidate sleep requires enabling sleep before MjData creation")
    trees = np.unique(model.body_treeid[body_ids])
    for tree in trees:
        if tree < 0:
            continue
        members = np.flatnonzero(model.body_treeid == tree)
        if not np.all(np.isin(members, body_ids)):
            raise RuntimeError("Candidate sleep cannot change a shared articulation tree")
        model.tree_sleep_policy[tree] = (
            mujoco.mjtSleepPolicy.mjSLEEP_NEVER if enabled
            else mujoco.mjtSleepPolicy.mjSLEEP_ALLOWED
        )
