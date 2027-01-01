"""Native support layouts in the existing VLN reset / A/B lifecycle."""

import json
import time
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Polygon, shape

from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.native_support_layout import (
    NativeGroupLayout,
    NativeLayoutConfig,
    NativeLayoutSamplingError,
    NativeObjectPlacement,
    choose_group_support,
)
from long_horizon_vla.task.native_support_runtime import (
    NativeSupportRuntime,
    native_line_of_sight,
)
from long_horizon_vla.utils.snapshot_accessors import find_rigid_body_state

from .momanip_clutter_layout import ClutterObjectPlacement, ClutterPlatformPlacement
from .momanip_vln_pick_v1_4_task import (
    MomanipVLNPickV1_4Task,
    MomanipVLNPickV1_4TaskConfig,
)
from .scene_config import MomanipObjectSpec, MomanipPlatformSpec, default_object_specs


@dataclass
class MomanipVLNPickV1_5TaskConfig(MomanipVLNPickV1_4TaskConfig):
    # The integrated VLN branches share mainline's 3 m start annulus.
    vln_start_target_distance_min: float = 3.0
    vln_ghost_global_navigation: bool = True
    native_vln_local_handoff_navigation: bool = True
    native_vln_local_approach_m: float = 0.35
    native_vln_full_route_navigation: bool = False
    native_vln_final_adjustment_m: float = 0.10
    object_specs: list[MomanipObjectSpec] = field(
        default_factory=lambda: default_object_specs(
            pickandplace_collision_mode="filtered"
        )
    )
    native_support_inventory_root: str = ""
    native_support_probability: float = 0.5
    native_only_validation: bool = False
    native_validation_support_id: str | None = None
    native_background_objects_min: int = 4
    native_background_objects_max: int = 12
    native_target_edge_preference_probability: float = 0.8
    native_target_edge_band_m: float = 0.12
    native_target_surface_access_hint_weighting: bool = True
    native_target_pair_min_separation: float | None = None
    native_grasp_access_cost_weight: float = 1.0
    native_stand_target_base_y_offsets: tuple[float, ...] = (-0.15, -0.25)
    native_stand_lateral_cost_weight: float = 0.5
    native_start_with_navigation_stow: bool = False
    native_prevalidate_handoff_stow: bool = False
    native_collision_radius_m: float = 2.0
    native_collision_max_triangles: int = 300000
    native_collision_backend: str = "prisms"
    native_static_flex_cache: bool = False
    native_retry_exhausted_pose_hints: bool = False
    native_auto_cleanup: bool = False
    native_cleanup_policy: str = "minimal"
    native_cleanup_cache_root: str = "outputs/native_cleanup_cache"
    native_cleanup_navigation_timeout_s: float = 60.0
    native_settled_preflight_enabled: bool = True
    native_settled_grasp_preflight_enabled: bool = False
    native_settled_preflight_stands_per_target: int = 4
    native_settled_preflight_timeout_s: float = 30.0
    native_settled_layout_retry_limit: int = 2


class MomanipVLNPickV1_5Task(MomanipVLNPickV1_4Task):
    name = "momanip_vln_pick_v1_5"
    _RECOVERY_CONTEXT_ATTRS = MomanipVLNPickV1_4Task._RECOVERY_CONTEXT_ATTRS + (
        "_native_group_choice",
        "_native_layout",
        "_native_scene_variant",
        "_native_cleanup_selection",
        "_INIT_JOINT_POSITIONS",
    )

    def __init__(self, config=None, *, agent=None):
        config = config or MomanipVLNPickV1_5TaskConfig()
        if config.native_cleanup_policy not in {"minimal", "workspace"}:
            raise ValueError("Unknown native cleanup policy")
        if config.native_validation_support_id is not None and not config.native_only_validation:
            raise ValueError("A fixed native support is only allowed in native validation")
        if not config.native_support_inventory_root:
            raise ValueError("v1.5 requires a frozen native support inventory")
        if config.native_collision_backend not in {"prisms", "rigid_flex"}:
            raise ValueError("Unknown native collision backend")
        if (
            config.native_collision_radius_m < 2
            or config.native_collision_max_triangles < 1
        ):
            raise ValueError("Native collision coverage must be at least 2 m")
        self._native_config = NativeLayoutConfig(
            native_support_probability=config.native_support_probability,
            target_edge_preference_probability=config.native_target_edge_preference_probability,
            target_edge_band_m=config.native_target_edge_band_m,
            target_surface_access_hint_weighting=config.native_target_surface_access_hint_weighting,
            target_platform_distractors_min=config.target_platform_distractors_min,
            target_platform_distractors_max=config.target_platform_distractors_max,
            scene_background_objects_min=config.native_background_objects_min,
            scene_background_objects_max=config.native_background_objects_max,
            clutter_object_clearance=config.clutter_object_clearance,
            clutter_target_pair_min_separation=(
                config.clutter_target_pair_min_separation
                if config.native_target_pair_min_separation is None
                else config.native_target_pair_min_separation
            ),
            clutter_target_pair_max_separation=config.clutter_target_pair_max_separation,
            clutter_object_placement_retries=config.clutter_object_placement_retries,
            furniture_drop_offset=config.furniture_drop_offset,
        )
        if (
            not np.isfinite(config.native_cleanup_navigation_timeout_s)
            or config.native_cleanup_navigation_timeout_s <= 0
        ):
            raise ValueError("Cleanup navigation timeout must be positive and finite")
        if (
            not np.isfinite(config.native_grasp_access_cost_weight)
            or config.native_grasp_access_cost_weight < 0
        ):
            raise ValueError("Native grasp access cost weight must be nonnegative")
        if (
            not np.isfinite(config.native_vln_final_adjustment_m)
            or config.native_vln_final_adjustment_m <= 0
            or config.native_vln_final_adjustment_m > 0.25
        ):
            raise ValueError("Native VLN final adjustment must be in (0, 0.25] m")
        if (
            not np.isfinite(config.native_vln_local_approach_m)
            or not 0 < config.native_vln_local_approach_m <= 0.40
        ):
            raise ValueError("Native VLN local approach must be in (0, 0.40] m")
        if (
            not np.isfinite(config.native_stand_lateral_cost_weight)
            or config.native_stand_lateral_cost_weight < 0
            or not all(
                np.isfinite(y) for y in config.native_stand_target_base_y_offsets
            )
        ):
            raise ValueError("Native stand offsets and cost weight must be finite")
        if (
            config.native_settled_preflight_stands_per_target < 1
            or not np.isfinite(config.native_settled_preflight_timeout_s)
            or config.native_settled_preflight_timeout_s <= 0
            or config.native_settled_layout_retry_limit < 0
        ):
            raise ValueError("Native settled preflight budgets are invalid")
        self._native_cleanup = None
        self._native_cleanup_selection = None
        self._native_runtime = None
        self._native_group_choice = self._native_layout = None
        self._native_env = None
        self._native_scene_variant = None
        self._native_stand_filter_override = None
        self._native_stand_filter_cache = {}
        self._native_default_init_joint_positions = dict(self._INIT_JOINT_POSITIONS)
        super().__init__(config, agent=agent)

    def _target_access_stand_candidates(self, target_xy, **kwargs):
        stands = super()._target_access_stand_candidates(target_xy, **kwargs)
        choice = self._native_group_choice
        offsets = self.config.native_stand_target_base_y_offsets
        if (
            choice is None
            or choice.source != "native"
            or not offsets
            or kwargs.get("max_valid_candidates") is not None
        ):
            return stands
        # Retain the original radial stands. Only add base orientations at the
        # same locations; the existing projection, route and IK checks follow.
        target = np.asarray(target_xy, dtype=float)[:2]
        envelope = self._rectangle_perimeter_points_xy(
            front=self.config.platform_wall_spawn_robot_envelope_front,
            back=self.config.platform_wall_spawn_robot_envelope_back,
            half_width=self.config.platform_wall_spawn_robot_envelope_half_width,
            step=0.12,
        )
        x_min, x_max = self.config.platform_wall_spawn_target_base_x_range
        y_min, y_max = self.config.platform_wall_spawn_target_base_y_range
        deadline = kwargs.get("deadline")
        result = list(stands)
        for stand in stands:
            xy = np.asarray(stand["stand_xy"], dtype=float)
            delta = target - xy
            distance = float(np.linalg.norm(delta))
            for lateral in dict.fromkeys(offsets):
                if deadline is not None and time.monotonic() >= deadline:
                    return result
                if abs(lateral) >= distance or abs(lateral) < 1e-9:
                    continue
                forward = float(np.sqrt(distance**2 - lateral**2))
                if not (x_min <= forward <= x_max and y_min <= lateral <= y_max):
                    continue
                yaw = float(
                    np.arctan2(delta[1], delta[0]) - np.arcsin(lateral / distance)
                )
                c, s = np.cos(yaw), np.sin(yaw)
                rotation = np.array([[c, -s], [s, c]])
                result.append(
                    {
                        **stand,
                        "robot_yaw": yaw,
                        "target_base_xy": [forward, float(lateral)],
                        "workspace_ok": True,
                        "collision_free": bool(
                            self._all_wall_stand_points_valid(
                                envelope @ rotation.T + xy
                            )
                        ),
                        "native_stand_yaw_variant": True,
                    }
                )
        return result

    def _grasp_accessible_side(self, *, base_pos, obj_center_world, is_furniture):
        choice = self._native_group_choice
        if choice is None or choice.source != "native" or not is_furniture:
            return super()._grasp_accessible_side(
                base_pos=base_pos,
                obj_center_world=obj_center_world,
                is_furniture=is_furniture,
            )
        # A native patch's bounding-box center need not describe its accessible
        # edge. Use the selected robot stand, retaining the legacy grasp library
        # and all its width, clearance, IK and quality checks.
        stand = None
        if self.task_info.get("episode_variant") != "recovery":
            stand = self.task_info.get("vln_transition_guide_goal_xy")
        xy = np.asarray(stand if stand is not None else base_pos, dtype=float)[:2]
        if xy.shape != (2,) or not np.isfinite(xy).all():
            xy = np.asarray(base_pos, dtype=float)[:2]
            stand = None
        direction = xy - np.asarray(obj_center_world, dtype=float)[:2]
        norm = float(np.linalg.norm(direction))
        return (
            direction / norm if norm > 1e-6 else None,
            "native_pick_stand" if stand is not None else "native_robot_to_object",
        )

    def _prevalidate_pick_approach_from_transition(self, **kwargs):
        choice = self._native_group_choice
        if (
            choice is not None
            and choice.source == "native"
            and self.config.native_vln_local_handoff_navigation
        ):
            # Keep a safe fixed suffix when available. If its SE(2) sweep
            # fails, search another local path to the same selected stand.
            fixed = self._prevalidate_native_fixed_pick_approach(**kwargs)
            if fixed is not None:
                return fixed
            self.task_info["native_local_fixed_suffix_failure_reason"] = (
                self.task_info.get("vln_pick_approach_precheck_failure_reason")
            )
            return super()._prevalidate_pick_approach_from_transition(
                **{**kwargs, "fixed_route_xy": None}
            )
        return self._prevalidate_native_fixed_pick_approach(**kwargs)

    def _prevalidate_native_fixed_pick_approach(self, **kwargs):
        candidates = kwargs.get("candidates")
        route = kwargs.get("fixed_route_xy")
        choice = self._native_group_choice
        if (
            choice is None
            or choice.source != "native"
            or not self.config.vln_pick_approach_precheck_enabled
            or not isinstance(candidates, list)
            or not candidates
            or not isinstance(route, (list, tuple))
            or len(route) < 2
        ):
            return super()._prevalidate_pick_approach_from_transition(**kwargs)
        if len(candidates) == 1:
            return self._prevalidate_native_fixed_heading(**kwargs)
        # Several headings at one stand must each validate the immutable suffix.
        # Passing them together invokes the legacy grid-route branch, whose
        # snapped endpoint is incompatible with online fixed-suffix execution.
        original = self.config
        accepted, results = [], []
        evaluated = 0
        self.config = replace(original, vln_pick_approach_precheck_min_alternatives=1)
        try:
            for rank, candidate in enumerate(candidates):
                if time.monotonic() >= kwargs["deadline"]:
                    break
                evaluated += 1
                selected = self._prevalidate_native_fixed_heading(
                    **{**kwargs, "candidates": [candidate]}
                )
                results.append(
                    {
                        "rank": rank,
                        "ok": selected is not None,
                        "robot_yaw": candidate.get("robot_yaw"),
                        "reason": self.task_info.get(
                            "vln_pick_approach_precheck_failure_reason"
                        ),
                    }
                )
                if selected is not None:
                    accepted.extend(selected["alternatives"])
        finally:
            self.config = original
        self.task_info["native_fixed_suffix_heading_results"] = results
        if len(accepted) < max(1, original.vln_pick_approach_precheck_min_alternatives):
            self.task_info["vln_pick_approach_precheck_failure_reason"] = (
                "no_valid_native_fixed_suffix_headings"
            )
            return None
        self.task_info["vln_pick_approach_precheck_failure_reason"] = None
        return {
            **accepted[0],
            "alternatives": accepted,
            "evaluated_count": evaluated,
            "goal_sampling": {
                "mode": "native_fixed_suffix_headings",
                "execution_accepted_count": len(accepted),
            },
            "execution_precheck_results": results,
        }

    def _prevalidate_native_fixed_heading(self, **kwargs):
        selected = super()._prevalidate_pick_approach_from_transition(**kwargs)
        if (
            selected is not None
            or time.monotonic() >= kwargs["deadline"]
            or self.task_info.get("vln_pick_approach_precheck_failure_reason")
            != "no_nonredundant_pick_v0_route"
        ):
            return selected
        # The global controller's predicted seam can make the remaining grid
        # suffix bend unnecessarily. Try the chord BEFORE fixing the local
        # route contract. The inherited precheck validates the complete SE(2)
        # sweep and unchanged quality gates; online planning still validates
        # the complete moving robot, manipulation and return trajectory.
        start = np.asarray(kwargs["transition_xy"], dtype=float)[:2]
        goal = np.asarray(kwargs["candidates"][0]["goal_xy"], dtype=float)[:2]
        if not np.isfinite([start, goal]).all() or np.linalg.norm(goal - start) < 1e-6:
            return None
        original_validation = self.task_info.get(
            "vln_pick_approach_execution_precheck_last"
        )
        selected = super()._prevalidate_pick_approach_from_transition(
            **{**kwargs, "fixed_route_xy": [start.tolist(), goal.tolist()]}
        )
        repairs = self.task_info.setdefault("native_local_suffix_repairs", [])
        repairs.append(
            {
                "source": "redundant_fixed_suffix_chord",
                "start_xy": start.tolist(),
                "goal_xy": goal.tolist(),
                "final_yaw": kwargs["candidates"][0].get("robot_yaw"),
                "original_validation": original_validation,
                "accepted": selected is not None,
                "failure_reason": self.task_info.get(
                    "vln_pick_approach_precheck_failure_reason"
                ),
            }
        )
        del repairs[:-64]
        return selected

    def _vln_failed_sampling_fallback(self, near_sample, global_sample):
        if global_sample is None:
            return near_sample
        pose, yaw, support, _mode = global_sample
        distance = float(np.linalg.norm(pose[:2] - np.asarray(support[:2])))
        if not (
            np.isfinite(pose).all()
            and np.isfinite(yaw)
            and self.config.vln_start_target_distance_min
            <= distance
            <= self.config.vln_start_target_distance_max
            and self._vln_actual_pose_projection_valid(pose[:2], yaw)
        ):
            return near_sample
        # The route is still failed. Preserve only the already checked spawn
        # so A/B snapshots do not inherit the near-stand connectivity anchor.
        self.task_info["vln_failed_route_start_preserved"] = {
            "source": "spawn_pose_precheck",
            "start_xy": pose[:2].tolist(),
            "start_yaw": float(yaw),
            "route_accepted": False,
        }
        return global_sample

    def _vln_pick_goal_candidates(self, **kwargs):
        self._native_filtered_goal_stands = []
        selected = super()._vln_pick_goal_candidates(**kwargs)
        choice = self._native_group_choice
        if choice is None or choice.source != "native":
            return selected
        # Keep the existing first route-guide positions/order. Append only
        # already-filtered headings at those same positions, so route sampling
        # still uses its original guide budget and immutable XY suffix.
        result = list(selected)
        for sibling in self._native_filtered_goal_stands:
            xy = np.asarray(sibling["goal_xy"])
            if not any(
                np.linalg.norm(xy - np.asarray(item["goal_xy"])) <= 1e-5
                for item in selected
            ):
                continue
            if any(
                np.linalg.norm(xy - np.asarray(item["goal_xy"])) <= 1e-5
                and abs(
                    np.arctan2(
                        np.sin(sibling["robot_yaw"] - item["robot_yaw"]),
                        np.cos(sibling["robot_yaw"] - item["robot_yaw"]),
                    )
                )
                <= 1e-5
                for item in result
            ):
                continue
            result.append(sibling)
        return result

    def _filter_vln_pick_goal_stands(self, candidates, *, deadline):
        choice = self._native_group_choice
        if choice is None or choice.source != "native":
            return candidates
        guide = self._native_stand_filter_override
        if guide is None and self._native_layout is not None:
            from long_horizon_vla.task.native_stand_clearance import (
                make_native_stand_clearance,
            )

            runtime = self._native_runtime
            patch_id = self._native_layout.target_support_id
            key = str(runtime.inventory_path), patch_id
            if key not in self._native_stand_filter_cache:
                if len(self._native_stand_filter_cache) >= 4:
                    self._native_stand_filter_cache.clear()
                self._native_stand_filter_cache[key] = make_native_stand_clearance(
                    self, runtime.sampler.patch_map[patch_id], runtime.index
                )
            guide = self._native_stand_filter_cache[key]
        if guide is not None:
            candidates = guide.filter(candidates, deadline=deadline)
            self.task_info["native_nominal_stow_stand_guidance"] = {
                "checked": guide.checked,
                "rejected": guide.rejected,
                "scope": "sampled_stand_only",
                "full_motion_validated": False,
            }
        weight = getattr(self.config, "native_stand_lateral_cost_weight", 0.0)
        if weight:
            candidates = [
                {
                    **stand,
                    "cheap_vln_cost": float(stand["cheap_vln_cost"])
                    + weight * abs(float(stand.get("target_base_xy", [0, 0])[1]) + 0.2),
                }
                for stand in candidates
            ]
        result = self._native_grasp_access_preference(candidates)
        self._native_filtered_goal_stands = result
        return result

    def _native_handoff_stow_enabled(self):
        choice = self._native_group_choice
        return (
            self.config.native_prevalidate_handoff_stow
            and self.config.native_start_with_navigation_stow
            and self.config.vln_ghost_global_navigation
            and choice is not None and choice.source == "native"
            and self._native_layout is not None
        )

    def _vln_transition_pose_precheck(self, xy, yaw):
        if not self._native_handoff_stow_enabled():
            return super()._vln_transition_pose_precheck(xy, yaw)
        return self._native_handoff_stow_check(xy, yaw)

    def _native_handoff_stow_check(self, xy, yaw):
        from long_horizon_vla.task.native_stand_clearance import make_native_stand_clearance

        runtime = self._native_runtime
        patch_id = self._native_layout.target_support_id
        key = str(runtime.inventory_path), patch_id
        if key not in self._native_stand_filter_cache:
            if len(self._native_stand_filter_cache) >= 4:
                self._native_stand_filter_cache.clear()
            self._native_stand_filter_cache[key] = make_native_stand_clearance(
                self, runtime.sampler.patch_map[patch_id], runtime.index
            )
        guide = self._native_stand_filter_cache[key]
        if guide is None:
            return True, {"enabled": True, "available": False}
        stand = {"goal_xy": xy, "robot_yaw": yaw}
        safe = bool(guide.filter([stand], deadline=float("inf")))
        return safe, {
            "enabled": True, "available": True, "ok": safe,
            "xy": list(xy), "yaw_rad": float(yaw),
            "scope": "nominal_locked_navigation_arms_at_handoff",
            "physical_execution_validated": False,
        }

    def _prevalidate_vln_execution_selection(self, selection, *, rolling_handoff):
        valid, report = super()._prevalidate_vln_execution_selection(
            selection, rolling_handoff=rolling_handoff
        )
        if not valid or not self._native_handoff_stow_enabled():
            return valid, report
        # Recheck the controller's actual handoff, which can differ from the
        # scanned route tangent. The execution contact check remains independent.
        state = report.get("handoff_state") or report.get("terminal_state")
        if not state or "xy" not in state or "yaw_rad" not in state:
            return False, {**report, "ok": False, "reason": "native_handoff_pose_missing"}
        safe, details = self._native_handoff_stow_check(state["xy"], state["yaw_rad"])
        report = {
            **report,
            "ok": safe,
            "native_handoff_stow": details,
        }
        if not safe:
            report["reason"] = "native_handoff_stow_collision"
        return safe, report

    def _native_grasp_access_preference(self, candidates):
        """Prefer stands consistent with the sampled asset's grasp orientation.

        This only changes candidate cost; every stand still goes through the
        existing route, IK, collision and quality checks.
        """
        cfg = self.config
        if (
            self._native_stand_filter_override is not None
            or self._native_layout is None
            or not cfg.use_grasp_library
            or cfg.native_grasp_access_cost_weight == 0
        ):
            return candidates
        obj = next(
            (
                o
                for o in self._native_layout.objects
                if o.prim_path == self._target_prim_path
            ),
            None,
        )
        if obj is None:
            return candidates
        from long_horizon_vla.task.native_pose_guidance import access_aligned_yaw

        from .grasp_library import load_grasp_library

        if obj.object_id not in self._grasp_library_cache:
            self._grasp_library_cache[obj.object_id] = load_grasp_library(
                obj.object_id, root=cfg.grasp_library_root
            )
        asset = self._native_runtime.assets[obj.object_id]
        reference_yaw = access_aligned_yaw(
            self._grasp_library_cache[obj.object_id],
            asset.geometry.dimensions,
            [1, 0],
            safe_width=cfg.grasp_max_gripper_width
            - max(0, cfg.grasp_width_safety_margin),
        )
        if reference_yaw is None:
            return candidates
        angle = np.radians(obj.yaw_deg - reference_yaw)
        preferred = np.array([np.cos(angle), np.sin(angle)])
        result = []
        for stand in candidates:
            direction = np.asarray(stand["goal_xy"]) - np.asarray(obj.center_xyz[:2])
            length = np.linalg.norm(direction)
            alignment = float(
                np.clip(np.dot(direction, preferred) / max(length, 1e-9), -1, 1)
            )
            result.append(
                {
                    **stand,
                    "cheap_vln_cost": float(stand["cheap_vln_cost"])
                    + cfg.native_grasp_access_cost_weight * (1 - alignment),
                    "native_grasp_access_alignment": alignment,
                }
            )
        return result

    def reset(self, env, episode_id=None, *, seed=None, snapshot=None):
        self._native_env = env
        if snapshot is None:
            # This method wraps v0.6's existing internal reset retry loop.
            self._native_group_choice = self._native_layout = None
            self._native_cleanup_selection = None
        else:
            request = self._pending_target_assignment_request
            layout = (
                request.task_context["attrs"]["_native_layout"]
                if request is not None
                else self._native_layout
            )
            if layout is None or self._native_runtime is None:
                raise RuntimeError("Native snapshot has no captured layout context")
            self._native_runtime.assert_snapshot_world(env._require_simulator(), layout)
        return super().reset(env, episode_id, seed=seed, snapshot=snapshot)

    def _native_settled_preflight_active(self):
        choice = self._native_group_choice
        return bool(
            self.config.native_settled_preflight_enabled
            and choice is not None
            and choice.source == "native"
            and self.task_info.get("episode_variant") == "clean"
            and self.task_info.get("target_assignment_index") == 0
        )

    @contextmanager
    def _native_preflight_target_context(self, snapshot, info, prim_path, stand_xy):
        """Evaluate a settled A/B target without changing the live A episode."""
        saved = {
            "task_info": self.task_info,
            "_target_prim_path": self._target_prim_path,
            "_target_center_offset_local": self._target_center_offset_local,
            "_target_place_z": self._target_place_z,
            "_prev_target_z": self._prev_target_z,
            "_target_z_stable_count": self._target_z_stable_count,
        }
        rng_state = deepcopy(self._rng.bit_generator.state)
        try:
            self.task_info = deepcopy(self.task_info)
            self._target_prim_path = str(prim_path)
            self._target_center_offset_local = self._compute_target_center_offset_local(
                self._native_env._require_simulator()
            )
            self.task_info["target_prim_path"] = str(prim_path)
            self.task_info["vln_transition_guide_goal_xy"] = list(stand_xy)
            self.task_info["target_ready"] = False
            self._update_grasp_target(snapshot, info, force_reselect=True)
            if not self.task_info.get("target_ready"):
                raise RuntimeError("settled_target_grasp_unavailable")
            yield {**info, **self.task_info}
        finally:
            for name, value in saved.items():
                setattr(self, name, value)
            self._rng.bit_generator.state = rng_state

    def _native_mark_settled_layout_rejection(self, reason, details=None):
        self.task_info["native_settled_layout_rejected"] = True
        self.task_info["native_settled_layout_rejection_reason"] = str(reason)
        if details is not None:
            self.task_info["native_settled_layout_rejection_details"] = details

    def on_step(self, obs, info, *, action=None, reward=None, terminated=None,
                truncated=None):
        result = super().on_step(
            obs, info, action=action, reward=reward,
            terminated=terminated, truncated=truncated,
        )
        if (
            self._native_settled_preflight_active()
            and self.task_info.get("phase") == "settle"
            and self.task_info.get("failure_reason") in {
                "distractor_unexpected_contact",
                "distractor_fell_off_platform",
                "object_fell_off_platform",
            }
        ):
            self._native_mark_settled_layout_rejection(
                self.task_info["failure_reason"],
                self.task_info.get("distractor_collision_pair"),
            )
        return result

    def _is_layout_sampling_failure(self, exc):
        return isinstance(
            exc, NativeLayoutSamplingError
        ) or super()._is_layout_sampling_failure(exc)

    def _ensure_native_runtime(self, env):
        if self._native_runtime is not None:
            return
        scene = json.loads(Path(env.scene_config_path).read_text())
        manifest_path = scene.get("info", {}).get("native_scene_variant")
        if manifest_path:
            from long_horizon_vla.task.native_scene_variant import verify_scene_variant

            if not self.config.native_only_validation:
                raise ValueError(
                    "Prepared cleanup variants require native-only validation"
                )
            manifest = verify_scene_variant(manifest_path)
            scene_object = next(
                o
                for o in scene["objects"]
                if o.get("semantic_label") == "astranavsim_scene"
            )
            if (
                Path(scene_object["usd_path"]).resolve()
                != Path(manifest["visual_usd"]).resolve()
                or Path(scene_object["mjcf_path"]).resolve()
                != Path(manifest["mjcf"]).resolve()
            ):
                raise ValueError("Cleanup variant visual and physics scene mismatch")
            if (
                Path(self.config.navmesh_path).resolve()
                != Path(manifest["navmesh"]).resolve()
            ):
                raise ValueError("Cleanup variant must use its synchronized navmesh")
            if (
                Path(self.config.native_support_inventory_root).resolve()
                != Path(manifest["inventory_root"]).resolve()
            ):
                raise ValueError("Cleanup variant must use its synchronized inventory")
            self._native_scene_variant = {
                key: manifest[key]
                for key in (
                    "variant_id",
                    "target_support_id",
                    "removed_surface",
                    "removed_approach",
                    "visual_usd",
                    "mjcf",
                    "navmesh",
                    "variant_scan_fingerprint",
                )
            }
            self._native_scene_variant["manifest_path"] = str(
                Path(manifest_path).resolve()
            )
        sources = [
            Path(o["usd_path"])
            for o in scene["objects"]
            if o.get("semantic_label") == "astranavsim_scene"
        ]
        if len(sources) != 1:
            raise ValueError("v1.5 requires one Astra scene with its original USD")
        scene_id = sources[0].parent.parent.name
        inventory = (
            Path(self.config.native_support_inventory_root)
            / "scenes"
            / f"{scene_id}.json"
        )
        self._native_runtime = NativeSupportRuntime(
            inventory,
            sources[0],
            self._object_specs,
            self._native_config,
            radius=self.config.native_collision_radius_m,
            max_triangles=self.config.native_collision_max_triangles,
            collision_backend=self.config.native_collision_backend,
            static_flex_cache=self.config.native_static_flex_cache,
        )
        if (
            self._native_scene_variant
            and self._native_runtime.inventory["scan_fingerprint"]
            != self._native_scene_variant["variant_scan_fingerprint"]
        ):
            raise ValueError("Cleanup variant inventory identity mismatch")

    def _configure_native_initial_arm_pose(self):
        getattr(self, "task_info", {}).pop(
            "native_navigation_initial_right_arm_joints", None
        )
        getattr(self, "task_info", {}).pop(
            "native_navigation_initial_torso_joints", None
        )
        self._INIT_JOINT_POSITIONS = dict(
            getattr(
                self,
                "_native_default_init_joint_positions",
                type(self)._INIT_JOINT_POSITIONS,
            )
        )
        choice = self._native_group_choice
        if (
            not getattr(self.config, "native_start_with_navigation_stow", False)
            or choice is None
            or choice.source != "native"
        ):
            return
        cfg = self.agent.config
        if not (
            cfg.base_nav_pre_stow_enabled
            and cfg.base_nav_pre_stow_use_fixed_right_arm_joints
        ):
            raise ValueError(
                "Native initial stow requires the existing fixed stow pose"
            )
        joints = np.asarray(
            cfg.base_nav_pre_stow_fallback_right_arm_joints, dtype=float
        )
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("Native initial stow requires seven finite arm joints")
        self._INIT_JOINT_POSITIONS.update(
            {f"right_arm_joint{i + 1}": float(value) for i, value in enumerate(joints)}
        )
        self.task_info["native_navigation_initial_right_arm_joints"] = joints.tolist()

    def _configure_native_initial_torso_pose(self):
        if not getattr(self.config, "native_start_with_navigation_stow", False):
            return
        if self._native_group_choice.source != "native":
            return
        # Closed cabinets lack the under-table clearance available on added
        # platforms. Start at the existing support-height torso target so the
        # local approach need not lift the stowed hand through their front.
        targets = self.agent._high_platform_torso_joint_targets(
            support_z=self._active_platform_spec.surface_z,
            is_furniture=True,
            info={},
        )
        self._INIT_JOINT_POSITIONS.update(targets or {})
        self.task_info["native_navigation_initial_torso_joints"] = dict(targets or {})

    def _before_bind_surfaces(self, env, simulator):
        self._ensure_native_runtime(env)
        if self._native_group_choice is None:
            self._native_group_choice = choose_group_support(
                self._rng,
                self._native_config,
                native_only_validation=self.config.native_only_validation,
            )
        self._configure_native_initial_arm_pose()
        if self._native_group_choice.source == "added_platform":
            if self._native_cleanup is not None:
                self._native_cleanup.restore_original(env)
            self._furniture_sampler = FurnitureSurfaceSampler(
                self.config.furniture_surfaces
            )
            return super()._before_bind_surfaces(env, simulator)
        variant = self._native_scene_variant
        if self.config.native_auto_cleanup:
            if self._native_cleanup is None:
                from long_horizon_vla.task.native_cleanup_runtime import (
                    AutomaticNativeCleanup,
                )

                self._native_cleanup = AutomaticNativeCleanup(self, env)
            self._native_layout = self._native_cleanup.sample_and_activate(env)
        elif variant is None and self.config.native_validation_support_id is not None:
            self._native_layout = self._native_runtime.sampler.sample(
                self._rng, self._native_group_choice,
                target_support_id=self.config.native_validation_support_id,
            )
        elif variant is None:
            self._native_layout = self._native_runtime.sampler.sample(
                self._rng, self._native_group_choice
            )
        else:
            if self.config.native_validation_support_id not in (None, variant["target_support_id"]):
                raise ValueError("Fixed validation support does not match scene variant")
            self._native_layout = self._native_runtime.sampler.sample(
                self._rng,
                self._native_group_choice,
                target_support_id=variant["target_support_id"],
            )
        self._furniture_sampler = FurnitureSurfaceSampler([])
        self._context_platform_specs = []
        self._context_platform_placements = []
        self._context_surface_samplers = {}
        self._episode_active_candidate_prims.clear()
        self._bind_native_supports(self._native_layout)
        self._configure_native_initial_torso_pose()
        self._bind_vln_traversability(env)
        self._set_vln_active_platform_obstacle()
        primary = next(
            o for o in self._native_layout.objects if o.role == "target_candidate"
        )
        self._target_prim_path = primary.prim_path
        candidates = self._vln_pick_goal_candidates(
            target_xy=np.asarray(primary.center_xyz[:2]),
            start_xy=np.asarray(primary.center_xyz[:2]) - [1.0, 0.0],
            placement_mode=primary.support_instance_path,
            footprint_radius=self.config.furniture_footprint_radius,
            deadline=time.monotonic() + min(5.0, self.config.vln_plan_timeout_s),
        )
        if not candidates:
            raise NativeLayoutSamplingError(
                "native_draw_has_no_guide_stand",
                {
                    "layout_id": self._native_layout.layout_id,
                    "support_id": primary.support_id,
                },
            )
        self._native_anchor_xy = candidates[0]["goal_xy"]
        self._native_runtime.install(env, self._native_layout)
        self._configure_candidate_pool(env)

    def _native_spec(self, obj):
        patch = self._native_runtime.sampler.patch_map[obj.support_id]
        lo_x, lo_y, hi_x, hi_y = shape(patch["support_polygon"]).bounds
        return MomanipPlatformSpec(
            platform_id=obj.support_id,
            prim_path=obj.support_instance_path,
            name=obj.support_category.replace("_", " "),
            source="native_scene",
            scene_existing=True,
            surface_z=patch["z"],
            semantic_categories=(obj.support_category,),
            dimensions=(hi_x - lo_x, hi_y - lo_y, 0.002),
            geometry_center=((lo_x + hi_x) / 2, (lo_y + hi_y) / 2, patch["z"]),
        )

    def _bind_native_supports(self, layout):
        native = [o for o in layout.objects if o.support_source == "native"]
        specs = {o.support_instance_path: self._native_spec(o) for o in native}
        if layout.source_choice.source == "native":
            target = next(o for o in layout.objects if o.role == "target_candidate")
            self._active_platform_spec = self._native_spec(target)
            # One cabinet can expose several patches. A background object on
            # another shelf must not overwrite the support restored for B.
            specs[target.support_instance_path] = self._active_platform_spec
            patch = self._native_runtime.sampler.patch_map[target.support_id]
            bounds = np.asarray(shape(patch["support_polygon"]).bounds)
            self._active_platform_obb = (
                (bounds[:2] + bounds[2:]) / 2,
                np.eye(2),
                (bounds[2:] - bounds[:2]) / 2,
            )
            self._active_platform_spawn_mode = "native"
            self._active_platform_access_axis = None
            self._active_platform_access_dir_xy = None
            self._target_platform_pose_7d = [0, 0, 0, 0, 0, 0, 1]
            self._publish_native_support_geometry()
        self._platform_spec_by_prim.update(specs)
        # Native supports are bound after the base task builds its placement
        # registry. Give them the same navigation footprint as added furniture;
        # otherwise shared goal/retreat checks fall back to the floor radius.
        self._mode_footprint_radius.update(
            {prim: self.config.furniture_footprint_radius for prim in specs}
        )
        active = self._active_platform_spec.prim_path
        self._context_platform_specs = [s for key, s in specs.items() if key != active]
        self._context_platform_placements = [
            ClutterPlatformPlacement(s.prim_path, "context", (0, 0, 0, 0, 0, 0, 1))
            for s in self._context_platform_specs
        ]

    def _publish_native_support_geometry(self):
        """Adapt static world-space supports to the existing local pick contract.

        Native furniture is compiled into triangle chunks, so its USD instance
        path has no independent rigid-body snapshot. These bounds describe the
        selected support, not a solid box to insert into the navigation map.
        """
        patch = self._native_runtime.sampler.patch_map[
            self._active_platform_spec.platform_id
        ]
        bounds = np.asarray(shape(patch["support_polygon"]).bounds, dtype=float)
        center = (bounds[:2] + bounds[2:]) / 2
        half = (bounds[2:] - bounds[:2]) / 2
        self._active_platform_obb = (center, np.eye(2), half)
        self.task_info.update(
            active_platform_geometry_source="native_inventory_world_support",
            active_platform_support_polygon=deepcopy(patch["support_polygon"]),
            active_platform_snapshot_required=False,
            active_platform_aabb_min=[*bounds[:2], float(patch["z_min"])],
            active_platform_aabb_max=[*bounds[2:], float(patch["z"])],
            active_platform_obb_center_xy=center.tolist(),
            active_platform_obb_axes_xy=np.eye(2).tolist(),
            active_platform_obb_half_extents_xy=half.tolist(),
            active_platform_spawn_mode="native",
        )
        # Do not inherit a previous added platform's padded collision bounds.
        for key in (
            "active_platform_nav_aabb_min",
            "active_platform_nav_aabb_max",
            "active_platform_nav_obb_half_extents_xy",
            "active_platform_nav_obstacle_padding",
            "active_platform_snapshot_found",
        ):
            self.task_info.pop(key, None)

    def _update_active_platform_pose_from_snapshot(self, snapshot):
        if self._native_group_choice and self._native_group_choice.source == "native":
            self._publish_native_support_geometry()
            return
        return super()._update_active_platform_pose_from_snapshot(snapshot)

    def _set_vln_active_platform_obstacle(self):
        # Native furniture is already in the scene navigation map. A surface
        # bounding rectangle is an access cue, not a solid furniture collider.
        if self._native_group_choice and self._native_group_choice.source == "native":
            self._require_vln_traversability().set_dynamic_obbs([])
            self._navmesh_sampler.set_obstacle_obbs([])
            self.task_info["vln_dynamic_platform_obstacle_count"] = 0
        else:
            # Native context poses must not become broad solid OBB obstacles.
            native_context = self._context_platform_placements
            self._context_platform_placements = []
            try:
                super()._set_vln_active_platform_obstacle()
            finally:
                self._context_platform_placements = native_context

    def _compose_support_layout(self):
        if self._native_group_choice.source == "added_platform":
            sample = super()._compose_support_layout()
            self._compose_native_background(sample)
            return sample
        layout = self._native_layout
        primary = next(o for o in layout.objects if o.role == "target_candidate")
        self._target_prim_path = primary.prim_path
        self._distractor_prim_path = self._distractor_initial_quat = None
        self._last_target_support_z = primary.center_xyz[2]
        self._clutter_object_placements = self._native_clutter(
            layout, primary.prim_path
        )
        # VLN treats this as an anchor only and searches all eligible stands.
        pose = np.array([*self._native_anchor_xy, 0.03, 0, 0, 0, 1])
        return (
            pose,
            0.0,
            list(primary.position),
            list(primary.quaternion_xyzw),
            primary.support_instance_path,
            None,
            None,
            None,
        )

    def _vln_target_visible(self, observer_xy, target_xy, *, target_view_z):
        if (
            self._native_group_choice is not None
            and self._native_group_choice.source == "native"
            and target_view_z is not None
        ):
            # The navigation MJCF has solid freemap columns through furniture
            # openings and above low surfaces. Those are not visual occluders.
            return native_line_of_sight(
                self._native_runtime.index,
                [*observer_xy[:2], self.config.vln_visibility_observer_height_m],
                [*target_xy[:2], target_view_z],
            )
        return super()._vln_target_visible(
            observer_xy, target_xy, target_view_z=target_view_z
        )

    def _split_route_at_first_visible_transition(
        self, route, *, target_xy, handoff_goal_xy=None, target_view_z=None
    ):
        choice = self._native_group_choice
        if (
            choice is not None
            and choice.source == "native"
            and self.config.native_vln_local_handoff_navigation
        ):
            return self._split_native_route_for_local_handoff(
                route, target_xy=target_xy, handoff_goal_xy=handoff_goal_xy,
                target_view_z=target_view_z,
            )
        if (
            not self.config.native_vln_full_route_navigation
            or choice is None
            or choice.source != "native"
        ):
            return super()._split_route_at_first_visible_transition(
                route, target_xy=target_xy, handoff_goal_xy=handoff_goal_xy,
                target_view_z=target_view_z,
            )

        # The global planner already found a path to the manipulation stand.
        # Keep its centerline and leave only a short, physically planned final
        # adjustment. Visibility is measured for metadata, not used as a gate.
        points = [np.asarray(point, dtype=float)[:2] for point in route]
        if len(points) < 2:
            return None
        goal = np.asarray(
            handoff_goal_xy if handoff_goal_xy is not None else target_xy,
            dtype=float,
        )[:2]
        # A* returns a navigation cell near the requested stand, not the exact
        # stand coordinate. The short physical suffix closes that grid offset.
        if float(np.linalg.norm(points[-1] - goal)) > 0.10:
            return None
        total_length = sum(
            float(np.linalg.norm(end - start))
            for start, end in zip(points, points[1:])
        )
        if total_length <= 1e-9:
            return None
        remaining = min(
            float(self.config.native_vln_final_adjustment_m), total_length / 2.0
        )
        for edge_index in range(len(points) - 2, -1, -1):
            delta = points[edge_index + 1] - points[edge_index]
            length = float(np.linalg.norm(delta))
            if length <= 1e-9:
                continue
            if remaining > length + 1e-9:
                remaining -= length
                continue
            boundary = points[edge_index + 1] - delta * (remaining / length)
            heading = float(np.arctan2(delta[1], delta[0]))
            target = np.asarray(target_xy, dtype=float)[:2]
            target_delta = target - boundary
            target_heading = float(np.arctan2(target_delta[1], target_delta[0]))
            heading_error = float(abs((target_heading - heading + np.pi) % (2 * np.pi) - np.pi))
            heading_half = float(np.deg2rad(self.config.vln_transition_heading_half_angle_deg))
            if (
                heading_error > heading_half
                and (
                    not self.config.vln_transition_in_place_alignment_enabled
                    or heading_error > float(np.deg2rad(
                        self.config.vln_transition_in_place_alignment_max_turn_deg
                    )) + 1e-9
                )
            ):
                return None
            pose_yaw = target_heading if heading_error > heading_half else heading
            pose_ok, pose_report = self._vln_transition_pose_precheck(boundary, pose_yaw)
            if not pose_ok:
                return None
            visible, visibility = self._vln_target_visible(
                boundary, target, target_view_z=target_view_z,
            )
            prefix = [*points[:edge_index + 1], boundary.copy()]
            suffix = [boundary.copy(), goal.copy()]
            progress = sum(
                float(np.linalg.norm(end - start))
                for start, end in zip(prefix, prefix[1:])
            )
            metrics = {
                **dict(visibility),
                "visible": bool(visible),
                "mode": "native_vln_to_final_stand",
                "path_progress_m": progress,
                "path_heading_rad": heading,
                "target_heading_rad": target_heading,
                "target_distance_m": float(np.linalg.norm(target_delta)),
                "handoff_goal_distance_m": float(np.linalg.norm(goal - boundary)),
                "heading_error_deg": float(np.rad2deg(heading_error)),
                "arrival_heading_satisfied": bool(heading_error <= heading_half),
                "handoff_alignment_required": bool(heading_error > heading_half),
                "handoff_alignment_yaw_rad": target_heading,
                "handoff_alignment_delta_rad": float(
                    (target_heading - heading + np.pi) % (2 * np.pi) - np.pi
                ),
                "edge_index": edge_index,
                "edge_alpha": float(1.0 - remaining / length),
                "handoff_pose_precheck": pose_report,
            }
            return prefix, suffix, metrics
        return None

    def _split_native_route_for_local_handoff(
        self, route, *, target_xy, handoff_goal_xy=None, target_view_z=None
    ):
        """Hand the route to PickV0 when its platform-edge arm trigger fires."""
        points = [np.asarray(point, dtype=float)[:2] for point in route]
        if len(points) < 2:
            return None
        goal = np.asarray(
            handoff_goal_xy if handoff_goal_xy is not None else target_xy,
            dtype=float,
        )[:2]
        if float(np.linalg.norm(points[-1] - goal)) > 0.10:
            return None
        total_length = sum(
            float(np.linalg.norm(end - start))
            for start, end in zip(points, points[1:])
        )
        if total_length <= 1e-9:
            return None
        split = self._native_arm_trigger_handoff_boundary(points, target_xy)
        if split is None:
            return None
        self.task_info["native_local_handoff_failure_reason"] = None
        edge_index, edge_alpha, boundary, heading, edge_report = split
        target = np.asarray(target_xy, dtype=float)[:2]
        target_heading = float(np.arctan2(target[1] - boundary[1], target[0] - boundary[0]))
        heading_error = float(abs((target_heading - heading + np.pi) % (2 * np.pi) - np.pi))
        heading_half = float(np.deg2rad(self.config.vln_transition_heading_half_angle_deg))
        if (
            heading_error > heading_half
            and (
                not self.config.vln_transition_in_place_alignment_enabled
                or heading_error > float(np.deg2rad(
                    self.config.vln_transition_in_place_alignment_max_turn_deg
                )) + 1e-9
            )
        ):
            return None
        pose_yaw = target_heading if heading_error > heading_half else heading
        pose_ok, pose_report = self._vln_transition_pose_precheck(boundary, pose_yaw)
        if not pose_ok:
            return None
        visible, visibility = self._vln_target_visible(
            boundary, target, target_view_z=target_view_z,
        )
        prefix = [*points[:edge_index + 1], boundary.copy()]
        suffix = [boundary.copy(), *points[edge_index + 1:]]
        if float(np.linalg.norm(suffix[-1] - goal)) > 1e-6:
            suffix.append(goal.copy())
        handoff_goal_distance = float(np.linalg.norm(goal - boundary))
        metrics = {
            **dict(visibility),
            "visible": bool(visible),
            "mode": "native_vln_to_local_approach",
            "path_progress_m": float(sum(
                np.linalg.norm(end - start)
                for start, end in zip(prefix, prefix[1:])
            )),
            "path_heading_rad": heading,
            "target_heading_rad": target_heading,
            "target_distance_m": float(np.linalg.norm(target - boundary)),
            "handoff_goal_distance_m": handoff_goal_distance,
            "heading_error_deg": float(np.rad2deg(heading_error)),
            "arrival_heading_satisfied": bool(heading_error <= heading_half),
            "handoff_alignment_required": bool(heading_error > heading_half),
            "handoff_alignment_yaw_rad": target_heading,
            "handoff_alignment_delta_rad": float(
                (target_heading - heading + np.pi) % (2 * np.pi) - np.pi
            ),
            "handoff_pose_precheck": pose_report,
            "edge_index": edge_index,
            "edge_alpha": edge_alpha,
            "platform_edge_handoff": edge_report,
        }
        return prefix, suffix, metrics

    def _native_arm_trigger_handoff_boundary(self, points, target_xy):
        """Find the first chassis-to-platform edge crossing on the VLN route."""
        planner = getattr(self, "agent", None)
        distances_fn = getattr(planner, "_base_nav_stow_reference_distances", None)
        planner_config = getattr(planner, "config", None)
        if not callable(distances_fn) or planner_config is None:
            self.task_info["native_local_handoff_failure_reason"] = "missing_edge_distance_checker"
            return None
        if (
            not planner_config.base_nav_stow_overlap_enabled
            or planner_config.base_nav_stow_overlap_distance_reference != "platform_edge"
        ):
            self.task_info["native_local_handoff_failure_reason"] = "platform_edge_trigger_disabled"
            return None
        sampled_xy, sampled_yaw, sampled_edge, sampled_alpha = [], [], [], []
        step = min(0.05, max(float(self.config.vln_transition_scan_step_m), 0.01))
        for edge_index, (start, end) in enumerate(zip(points, points[1:])):
            delta = end - start
            length = float(np.linalg.norm(delta))
            if length <= 1e-9:
                continue
            count = max(1, int(np.ceil(length / step)))
            yaw = float(np.arctan2(delta[1], delta[0]))
            for sample_index in range(count):
                alpha = sample_index / count
                sampled_xy.append(start + alpha * delta)
                sampled_yaw.append(yaw)
                sampled_edge.append(edge_index)
                sampled_alpha.append(alpha)
        if not sampled_xy:
            return None
        sampled_xy.append(points[-1])
        sampled_yaw.append(sampled_yaw[-1])
        sampled_edge.append(len(points) - 2)
        sampled_alpha.append(1.0)
        half_yaw = 0.5 * np.asarray(sampled_yaw, dtype=float)
        base_wxyz = np.zeros((len(sampled_xy), 4), dtype=float)
        base_wxyz[:, 0] = np.cos(half_yaw)
        base_wxyz[:, 3] = np.sin(half_yaw)
        distances, reference = distances_fn(
            base_xy=np.asarray(sampled_xy, dtype=float),
            base_wxyz=base_wxyz,
            target_xy=np.asarray(target_xy, dtype=float)[:2],
            info=self.task_info,
        )
        if reference not in {"robot_footprint_to_platform_obb_edge",
                             "robot_footprint_to_platform_polygon_edge"}:
            self.task_info["native_local_handoff_failure_reason"] = (
                f"missing_platform_obb_edge:{reference}"
            )
            return None
        trigger = float(planner_config.base_nav_stow_overlap_trigger_distance)
        hits = np.flatnonzero(np.asarray(distances) <= trigger)
        if not len(hits):
            # A support whose route never enters the edge zone needs no arm
            # raising on the VLN route. Retain the short final local trim.
            remaining = min(float(self.config.native_vln_local_approach_m),
                            sum(float(np.linalg.norm(b - a)) for a, b in zip(points, points[1:])) / 2.0)
            for edge_index in range(len(points) - 2, -1, -1):
                delta = points[edge_index + 1] - points[edge_index]
                length = float(np.linalg.norm(delta))
                if length > 1e-9 and remaining <= length + 1e-9:
                    alpha = float(1.0 - remaining / length)
                    boundary = points[edge_index] + alpha * delta
                    return edge_index, alpha, boundary, float(np.arctan2(delta[1], delta[0])), {
                        "mode": "no_platform_edge_entry_final_trim", "trigger_distance_m": trigger,
                    }
                remaining -= length
            return None
        hit = int(hits[0])
        if hit == 0:
            self.task_info["native_local_handoff_failure_reason"] = "spawn_inside_arm_trigger_zone"
            return None
        previous = hit - 1
        edge_index = int(sampled_edge[hit])
        if sampled_edge[previous] == edge_index:
            before, after = float(distances[previous]), float(distances[hit])
            fraction = float(np.clip((before - trigger) / max(before - after, 1e-9), 0.0, 1.0))
            alpha = float(sampled_alpha[previous] + fraction * (sampled_alpha[hit] - sampled_alpha[previous]))
        else:
            alpha = float(sampled_alpha[hit])
        delta = points[edge_index + 1] - points[edge_index]
        boundary = points[edge_index] + alpha * delta
        remaining_points = [boundary, *points[edge_index + 1:]]
        return edge_index, alpha, boundary, float(np.arctan2(delta[1], delta[0])), {
            "mode": "first_platform_edge_entry", "trigger_distance_m": trigger,
            "scan_step_m": step, "sample_index": hit,
            "sampled_edge_distance_m": float(distances[hit]),
            "remaining_route_m": float(sum(
                np.linalg.norm(end - start)
                for start, end in zip(remaining_points, remaining_points[1:])
            )),
        }

    def _sample_robot_and_target_with_nav_path(self):
        sample = super()._sample_robot_and_target_with_nav_path()
        self._record_native_vln_visibility()
        return sample

    def activate_vln_route_alternative(self, selected_path_xy):
        activated = super().activate_vln_route_alternative(selected_path_xy)
        if activated:
            self._record_native_vln_visibility()
        return activated

    def _record_native_vln_visibility(self):
        visibility = self.task_info.get("vln_transition_visibility")
        if isinstance(visibility, dict) and visibility.get("mode") in {
            "native_vln_to_final_stand", "native_vln_to_local_approach",
        }:
            self.task_info["vln_transition_target_visible"] = bool(visibility["visible"])

    def _native_clutter(self, layout, primary_prim):
        return [
            ClutterObjectPlacement(
                spec=self._spec_by_prim[obj.prim_path],
                support_platform_prim_path=obj.support_instance_path,
                role="target_platform_distractor"
                if obj.role == "target_candidate"
                else "context_platform_distractor",
                position=obj.position,
                quaternion_xyzw=obj.quaternion_xyzw,
                footprint_radius=float(
                    np.linalg.norm(
                        self._native_runtime.assets[obj.object_id].geometry.dimensions[
                            :2
                        ]
                    )
                    / 2
                ),
            )
            for obj in layout.objects
            if obj.prim_path != primary_prim
        ]

    def _compose_native_background(self, sample):
        _, _, pos, quat, _, *_ = sample
        runtime = self._native_runtime
        existing = []
        values = [(self._spec_by_prim[self._target_prim_path], pos, quat)] + [
            (p.spec, p.position, p.quaternion_xyzw)
            for p in self._clutter_object_placements
        ]
        for spec, position, quaternion in values:
            if spec.object_id not in runtime.assets:
                raise NativeLayoutSamplingError(
                    "unsupported_added_target_collision_asset", {}
                )
            pivot = np.asarray(position) + Rotation.from_quat(quaternion).apply(
                runtime.assets[spec.object_id].geometry.pivot
            )
            pivot[2] = self._last_target_support_z
            existing.append(
                NativeObjectPlacement(
                    spec.object_id,
                    spec.prim_path,
                    spec.instruction_taxonomy.confusion_group,
                    self._active_platform_spec.platform_id,
                    self._active_platform_spec.prim_path,
                    "added_platform",
                    "target_candidate",
                    tuple(pivot),
                    tuple(position),
                    tuple(quaternion),
                    float(
                        Rotation.from_quat(quaternion).as_euler("xyz", degrees=True)[2]
                    ),
                    "added_platform",
                )
            )
        simulator = self._native_env._require_simulator()
        lo, hi = FurnitureSurfaceSampler._get_body_aabb(
            simulator, self._active_platform_spec.prim_path
        )
        obstacles = [
            (
                lo[2],
                hi[2],
                Polygon(
                    [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
                ),
            )
        ]
        background = runtime.sampler.sample_background(
            self._rng,
            existing_objects=existing,
            dynamic_obstacles=obstacles,
            target_platform_names={
                self._active_platform_spec.prim_path: self._active_platform_spec.name
            },
        )
        self._native_layout = NativeGroupLayout(
            runtime.inventory["scene"],
            runtime.inventory["scan_fingerprint"],
            self._native_group_choice,
            self._active_platform_spec.platform_id,
            tuple(existing) + background.objects,
            len(existing),
            background.requested_count,
            background.eligible_support_count,
            background.sampling_diagnostics,
        )
        self._bind_native_supports(self._native_layout)
        runtime.install(self._native_env, self._native_layout)
        # A model reload restores the added platform's offstage qpos0. Restore
        # its already sampled pose, without drawing a new platform or layout.
        simulator.get_object(self._active_platform_spec.prim_path).set_world_pose(
            self._target_platform_pose_7d
        )
        self._episode_active_candidate_prims.add(self._active_platform_spec.prim_path)
        self._configure_candidate_pool(self._native_env)
        self._clutter_object_placements = self._native_clutter(
            self._native_layout, self._target_prim_path
        )

    def _robot_spawn_context_platform_clearance(self, position):
        if self._native_layout is not None:
            # Native obstacles remain in the static navigation checks.
            return True, float("inf"), None
        return super()._robot_spawn_context_platform_clearance(position)

    def _clutter_supported(self, placement, state):
        obj = next(
            (
                o
                for o in self._native_layout.objects
                if o.prim_path == placement.spec.prim_path
            ),
            None,
        )
        if obj is None or obj.support_source != "native":
            return super()._clutter_supported(placement, state)
        asset = self._native_runtime.assets[obj.object_id].geometry
        vertices = Rotation.from_quat(state.orientation).apply(
            asset.vertices
        ) + np.asarray(state.position)
        patch = self._native_runtime.sampler.patch_map[obj.support_id]
        support = shape(patch["support_polygon"])
        footprint = MultiPoint(vertices[:, :2]).convex_hull
        bottom_z = float(vertices[:, 2].min())
        ok = (
            support.covers(footprint)
            and abs(bottom_z - patch["z"]) <= self.config.clutter_support_z_tolerance
        )
        self.task_info.setdefault("clutter_support_checks", {})[obj.prim_path] = {
            "status": "ok" if ok else "outside_native_support",
            "support_id": obj.support_id,
            "source": "native_polygon_and_runtime_collision_vertices",
            "body_position": np.asarray(state.position).tolist(),
            "body_orientation": np.asarray(state.orientation).tolist(),
            "bottom_z": bottom_z,
            "surface_z": float(patch["z"]),
            "support_z_delta": bottom_z - float(patch["z"]),
            "support_xy_covered": bool(support.covers(footprint)),
        }
        if not ok:
            self.task_info["clutter_support_checks"][obj.prim_path].update(
                support_overlap_fraction=float(
                    footprint.intersection(support).area / max(footprint.area, 1e-12)
                ),
                footprint_xy=list(footprint.exterior.coords)
                if footprint.geom_type == "Polygon"
                else [],
            )
        return bool(ok)

    def _clutter_contact_is_assigned_support(self, placement, external_names):
        if super()._clutter_contact_is_assigned_support(placement, external_names):
            return True
        layout = self._native_layout
        if layout is None:
            return False
        obj = next(
            (o for o in layout.objects if o.prim_path == placement.spec.prim_path), None
        )
        if obj is None or obj.support_source != "native":
            return False
        from long_horizon_vla.task.native_support_layout import composite_support_owners

        key = (layout.layout_id, obj.object_id)
        cache = getattr(self, "_native_support_owner_cache", None)
        if cache is None or cache[0] != layout.layout_id:
            cache = self._native_support_owner_cache = (layout.layout_id, {})
        if key not in cache[1]:
            cache[1][key] = composite_support_owners(self._native_runtime.sampler, obj)
        owners = cache[1][key]
        allowed = all(
            any(self._contact_name_is_under_prim(name, owner) for owner in owners)
            for name in external_names
        )
        if allowed:
            self.task_info.setdefault("native_composite_support_contacts", {})[
                obj.prim_path
            ] = sorted(owners)
        return allowed

    def _target_supported_on_platform(self, snapshot):
        if self._native_group_choice.source != "native":
            return super()._target_supported_on_platform(snapshot)
        state = (
            find_rigid_body_state(snapshot, self._target_prim_path)
            if snapshot is not None
            else None
        )
        if state is None:
            self.task_info["platform_support_check"] = "missing_native_target_state"
            return False
        obj = next(
            o
            for o in self._native_layout.objects
            if o.prim_path == self._target_prim_path
        )
        vertices = Rotation.from_quat(state.orientation).apply(
            self._native_runtime.assets[obj.object_id].geometry.vertices
        ) + np.asarray(state.position)
        patch = self._native_runtime.sampler.patch_map[obj.support_id]
        bottom = float(vertices[:, 2].min())
        self.task_info["target_bottom_z"] = bottom
        if not shape(patch["support_polygon"]).covers(
            MultiPoint(vertices[:, :2]).convex_hull
        ):
            self.task_info["platform_support_check"] = "outside_native_support"
            return False
        if bottom < patch["z"] - self.config.platform_support_z_tolerance:
            self.task_info["platform_support_check"] = "below_native_support"
            return False
        # Preserve the inherited lift transition: rising above the surface is
        # allowed, and the caller stops checking support after a confirmed lift.
        self.task_info["platform_support_check"] = "ok_native_polygon"
        return True

    def _object_bottom_z(self, spec, body_pos, body_quat_xyzw):
        runtime = self._native_runtime
        if runtime is not None and spec.object_id in runtime.assets:
            vertices = runtime.assets[spec.object_id].geometry.vertices
            return float(
                (
                    Rotation.from_quat(body_quat_xyzw).apply(vertices)
                    + np.asarray(body_pos)
                )[:, 2].min()
            )
        return super()._object_bottom_z(spec, body_pos, body_quat_xyzw)

    def _recovery_annotation(self):
        return {
            **super()._recovery_annotation(),
            "dataset_version": "v1.5",
            "task_version": "vln_pick_v1.5",
            "task_behavior_version": "vln_pick_v1.5",
            "pick_scene_version": "native_support_v1.5",
        }

    def _refresh_episode_annotations(self):
        super()._refresh_episode_annotations()
        if self._native_cleanup_selection is not None:
            self.task_info["native_cleanup_selection"] = self._native_cleanup_selection
        if self._native_scene_variant is not None:
            self.task_info["native_scene_variant"] = self._native_scene_variant
        if self._native_layout is not None:
            self.task_info.update(
                target_support_source=self._native_group_choice.source,
                native_layout_id=self._native_layout.layout_id,
                native_layout=self._native_layout.payload(),
                native_collision=self._native_runtime.collision_info,
                native_sampling_rejection_scope="one_layout_draw",
            )

    def append_metric_line(self, payload):
        if payload.get("event") == "episode_init":
            payload = {
                **payload,
                **{
                    key: self.task_info.get(key)
                    for key in (
                        "target_support_source",
                        "native_layout_id",
                        "native_layout",
                        "native_scene_variant",
                        "native_cleanup_selection",
                        "native_collision",
                        "native_sampling_rejection_scope",
                        "native_navigation_initial_right_arm_joints",
                        "native_navigation_initial_torso_joints",
                    )
                },
            }
        super().append_metric_line(payload)
