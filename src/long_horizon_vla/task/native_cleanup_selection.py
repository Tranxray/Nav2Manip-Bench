"""Choose bounded removals for one frozen target draw, never blacklist a support."""

from dataclasses import dataclass, replace
from itertools import combinations

from shapely import affinity
from shapely.geometry import shape

from long_horizon_vla.app.task.momanip.native_support_surfaces import ObstacleIndex
from long_horizon_vla.task.native_scene_cleanup import NativeCleanupPlanner
from long_horizon_vla.task.native_support_layout import (
    NativeLayoutSampler,
    NativeLayoutSamplingError,
)


def retained_inventory(inventory, removed):
    return {
        **inventory,
        "patches": [
            p for p in inventory["patches"] if p["instance_path"] not in removed
        ],
    }


@dataclass(frozen=True)
class CleanupSelection:
    targets: object
    surface_paths: tuple[str, ...]
    approach_paths: tuple[str, ...]
    trace: tuple[dict, ...]
    policy: str = "minimal"

    def payload(self):
        return {
            "target_draw_id": self.targets.layout_id,
            "target_support_id": self.targets.target_support_id,
            "removed_surface": list(self.surface_paths),
            "removed_approach": list(self.approach_paths),
            "trials": list(self.trace),
            "policy": self.policy,
            "minimality_scope": (
                "fixed_target_poses_and_bounded_navigation_probes"
                if self.policy == "minimal" else "not_minimized_local_workspace"
            ),
            "rejection_scope": "one_layout_draw",
        }


class NativeCleanupSelector:
    def __init__(self, runtime, cleanup_config=None):
        self.runtime = runtime
        self.planner = NativeCleanupPlanner(runtime.index.meshes, cleanup_config)

    def draw_targets(
        self, rng, choice, *, target_support_id=None, pose_filter_factory=None,
        require_clear_surface=False
    ):
        original = self.runtime.sampler
        if not original.target_patches:
            raise NativeLayoutSamplingError(
                "target_pair_spacing_geometrically_impossible", {}
            )
        patch = (
            original.target_patches[
                int(rng.choice(len(original.target_patches), p=original.target_weights))
            ]
            if target_support_id is None
            else original.patch_map[target_support_id]
        )
        proposal = self.planner.propose(self.runtime.inventory, patch)
        if require_clear_surface:
            self.validate_cleared_surface(patch, proposal)
        # Draw poses once, allowing eligible table items to be removed. Chairs
        # remain present during placement; only navigation may justify their removal.
        removed = {i.path for i in proposal.surface_items}
        sampler = NativeLayoutSampler(
            retained_inventory(self.runtime.inventory, removed),
            list(self.runtime.assets.values()),
            self.runtime.index.excluding_instances(removed),
            replace(
                original.config,
                scene_background_objects_min=0,
                scene_background_objects_max=0,
            ),
            target_pose_filter=(
                pose_filter_factory(patch, proposal) if pose_filter_factory else None
            ),
        )
        return sampler.sample(
            rng, choice, target_support_id=patch["patch_id"]
        ), proposal

    def validate_cleared_surface(self, patch, proposal):
        """Reject partial cleanup before drawing poses or building a scene variant.

        Unknown props must stay in the scene, but they cannot silently count as
        a clear workspace. Walls and floor-standing furniture are not tabletop
        clutter; placement collision checks still account for them.
        """
        residual = self.residual_surface_instances(patch, proposal)
        if residual:
            raise NativeLayoutSamplingError(
                "native_surface_clutter_remaining",
                {"support_id": patch["patch_id"], "instances": residual,
                 "withheld": list(proposal.withheld)},
            )
        if proposal.withheld:
            raise NativeLayoutSamplingError(
                "native_surface_cleanup_incomplete",
                {"support_id": patch["patch_id"], "withheld": list(proposal.withheld)},
            )

    def residual_surface_instances(self, patch, proposal):
        """Broad AABB candidates for diagnostics, not a local placement verdict.

        Retained geometry is checked against each actual object by the sampler.
        This list may include elevated fixtures and items outside its footprint.
        """
        removed = {item.path for item in proposal.surface_items}
        surface, z = shape(patch["support_polygon"]), patch["z"]
        tolerance = proposal.config.support_contact_tolerance_m
        return [
            item.path for item in self.planner.instances
            if item.path not in removed and item.path != patch["instance_path"]
            and z - tolerance <= item.lower[2] <= z + proposal.config.max_item_height_m
            and item.upper[2] >= z - tolerance
            and item.footprint.intersection(surface).area > 1e-6
        ]

    def required_surface_removals(self, targets, proposal):
        geometry = self.runtime.sampler.geometry
        required = set()
        # Each blocker must disappear for these exact shapes/poses to fit.
        # No need to enumerate 2**N subsets or redraw assets to favor a deletion.
        for item in proposal.surface_items:
            index = ObstacleIndex(
                [m for m in self.runtime.index.meshes if m.instance_path == item.path]
            )
            for obj in targets.objects:
                asset = self.runtime.assets[obj.object_id]
                patch = geometry.patches[obj.support_id]
                c = geometry.config
                footprint = affinity.translate(
                    geometry.footprint(asset, obj.yaw_deg), *obj.center_xyz[:2]
                ).buffer(c.obstacle_margin_m)
                obstacle, _ = index.projected(
                    footprint.bounds,
                    patch["z"] + c.surface_epsilon_m,
                    patch["z"]
                    + float(asset.geometry.dimensions[2])
                    + c.overhead_margin_m,
                )
                if footprint.intersects(obstacle):
                    required.add(item.path)
                    break
        allowed = {i.path for i in proposal.surface_items}
        pending = list(required)
        while pending:
            parent = self.planner.by_path[pending.pop()]
            for child in self.planner.supported_dependents(parent):
                if child.path in required:
                    continue
                if child.path not in allowed:
                    raise NativeLayoutSamplingError(
                        "cleanup_protected_dependency", {"instance": child.path}
                    )
                required.add(child.path)
                pending.append(child.path)
        return tuple(sorted(required))

    def select(self, targets, proposal, navigation_check):
        if proposal.config.clear_workspace:
            # The workspace policy prepares room for the later physical motion;
            # a passing coarse navigation probe is not an arm/retreat certificate.
            surfaces = tuple(sorted(i.path for i in proposal.surface_items))
            approach = tuple(sorted(
                i.path for i in proposal.approach_candidates[
                    :proposal.config.max_approach_removals
                ]
            ))
            result = navigation_check(surfaces, approach, targets)
            trace = ({"removed_approach": list(approach), **result},)
            if result["status"] != "passed":
                raise NativeLayoutSamplingError(
                    "cleanup_draw_has_no_route" if result["status"] == "blocked"
                    else "cleanup_navigation_budget",
                    {"policy": "workspace", "trials": list(trace)},
                )
            return CleanupSelection(targets, surfaces, approach, trace, "workspace")
        surfaces = self.required_surface_removals(targets, proposal)
        trace = []
        chairs = sorted(i.path for i in proposal.approach_candidates)
        for count in range(proposal.config.max_approach_removals + 1):
            for subset in combinations(chairs, count):
                result = navigation_check(surfaces, subset, targets)
                trace.append({"removed_approach": list(subset), **result})
                if result["status"] == "passed":
                    return CleanupSelection(targets, surfaces, subset, tuple(trace))
                if result["status"] != "blocked":
                    # A timeout is uncertainty, not evidence for deleting more.
                    raise NativeLayoutSamplingError(
                        "cleanup_navigation_budget", {"trials": trace}
                    )
        raise NativeLayoutSamplingError("cleanup_draw_has_no_route", {"trials": trace})
