"""Sampled stand hints using existing fixed stow joints and safety margins.

The production planner still validates the full motion and grasp. This is not
a reachability certificate or a permanent surface/asset rejection.
"""

import time

import numpy as np
from shapely.geometry import shape

from long_horizon_vla.task.native_support_runtime import (
    NativeSphereCollision,
    triangles_in_boxes,
)


class NativeStandClearance:
    def __init__(self, centers, radii, margins, collision, chassis_z):
        self.centers = np.asarray(centers)
        self.radii = np.asarray(radii) + np.asarray(margins)
        self.collision = collision
        self.chassis_z = chassis_z
        self.checked = self.rejected = 0
        self.cache = {}

    def filter(self, stands, *, deadline):
        result = []
        for stand in stands:
            if time.monotonic() >= deadline:
                result.append(stand)
                continue
            xy = np.asarray(stand["goal_xy"])
            yaw = float(stand["robot_yaw"])
            key = (*np.round(xy, 5), round(yaw, 6))
            if key not in self.cache:
                c, s = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
                centers = self.centers @ rotation.T + np.r_[xy, self.chassis_z]
                safe = all(
                    self.collision.clearance(center, radius) >= 0
                    for center, radius in zip(centers, self.radii, strict=True)
                )
                self.cache[key] = safe
                self.checked += 1
                self.rejected += not safe
            if self.cache[key]:
                result.append({**stand, "native_nominal_stow_clearance": True})
        return result


def make_native_stand_clearance(task, patch, index):
    agent = getattr(task, "agent", None)
    env = getattr(task, "_native_env", None)
    if (
        agent is None
        or env is None
        or not agent.config.base_nav_pre_stow_enabled
        or not agent.config.base_nav_pre_stow_use_fixed_right_arm_joints
    ):
        return None
    robot, collision_model = (
        getattr(env, "plan_robot", None),
        getattr(env, "plan_robot_coll", None),
    )
    if robot is None or collision_model is None:
        return None
    import jax.numpy as jnp
    import jaxlie
    from long_horizon_vla.runtime.gripper import desc_gripper_width_to_angle_depth

    from long_horizon_vla.common.momanip_galbot_assets import (
        get_momanip_galbot_asset_profile,
    )

    cfg = agent.config
    profile = get_momanip_galbot_asset_profile()
    joints = dict(task._INIT_JOINT_POSITIONS)
    joints[profile.left_gripper_joint] = desc_gripper_width_to_angle_depth(0.0)[0]
    right_width = (
        cfg.gripper_close_width
        if cfg.base_nav_right_gripper_closed
        else cfg.gripper_approach_width
    )
    # Some initial-pose schemas omit the active gripper joint. Its value is
    # replaced through the planner's width conversion for each state below.
    joints.setdefault(profile.right_gripper_joint, 0.0)
    joints.update(
        {
            f"right_arm_joint{i + 1}": value
            for i, value in enumerate(cfg.base_nav_pre_stow_fallback_right_arm_joints)
        }
    )
    torso = agent._high_platform_torso_joint_targets(
        support_z=patch["z"], is_furniture=True, info={}
    )
    joints.update(torso or {})
    q = jnp.asarray([joints[name] for name in cfg.whole_joints])
    # Width conversion uses the public command order, whereas raw Pyroki FK
    # takes the URDF's actuated-joint order. These match in the current legacy
    # asset, but a reordered URDF must still check the same named-joint posture.
    external_names = tuple(cfg.whole_joints)
    internal_names = tuple(robot.joints.actuated_names)
    if (
        len(set(external_names)) != len(external_names)
        or len(set(internal_names)) != len(internal_names)
        or set(external_names) != set(internal_names)
    ):
        raise ValueError("Native stand FK joint schema does not match command joints")
    internal_from_external = jnp.asarray(
        [external_names.index(name) for name in internal_names]
    )
    base = jaxlie.SE3.from_rotation_and_translation(
        jaxlie.SO3(jnp.array([1.0, 0.0, 0.0, 0.0])), jnp.zeros(3)
    )
    widths = [right_width]
    if cfg.base_nav_stow_overlap_enabled and right_width != cfg.gripper_approach_width:
        # The existing overlapping stow opens the gripper before arriving at
        # the stand. A closed-only hint can accept a stand that the unchanged
        # arm/platform check must later reject with the open fingers.
        widths.append(cfg.gripper_approach_width)
    spheres = [
        collision_model.get_world_spheres(
            robot,
            jnp.asarray(agent._with_right_gripper_width_q(q, width=w))[
                internal_from_external
            ],
            base,
        )
        for w in widths
    ]
    centers = np.concatenate([np.asarray(c).reshape(-1, 3) for c, _ in spheres])
    radii = np.concatenate([np.asarray(r).reshape(-1) for _, r in spheres])
    names = tuple(collision_model.link_names) * len(widths)
    keep = np.array(
        [
            name.startswith(("left_arm", "right_arm", "left_gripper", "right_gripper"))
            for name in names
        ]
    )
    margins = np.array(
        [
            cfg.base_nav_arm_platform_margin
            if name.startswith(tuple(cfg.platform_world_collision_link_prefixes))
            else cfg.base_nav_robot_projection_margin
            for name in names
        ]
    )
    centers, radii, margins = centers[keep], radii[keep], margins[keep]
    # Opening fingers leaves most arm spheres identical. Retain each exact
    # expanded sphere once, in its original order, to preserve the hint budget.
    _, unique = np.unique(
        np.column_stack((centers, radii + margins)), axis=0, return_index=True
    )
    unique = np.sort(unique)
    bounds = np.asarray(shape(patch["support_polygon"]).bounds)
    lower, upper = np.r_[bounds[:2] - 2.5, -0.1], np.r_[bounds[2:] + 2.5, 3.0]
    triangles, _ = triangles_in_boxes(index, [(lower, upper)])
    return NativeStandClearance(
        centers[unique],
        radii[unique],
        margins[unique],
        NativeSphereCollision(triangles),
        profile.chassis_z,
    )
