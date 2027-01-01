"""Native-support layout proposals for the existing Momanip reset / A/B lifecycle.

This module neither retries episodes nor plans robot motion. A failed proposal
is local to one draw; it never mutates the scene's eligible support inventory.
The production reset controller remains responsible for retries and snapshots.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely import affinity
from shapely.geometry import MultiPoint, Point, shape

from long_horizon_vla.app.task.momanip.native_asset_placement import (
    PlacementAsset,
    erode_by_footprint,
    rotation,
)
from long_horizon_vla.app.task.momanip.native_support_surfaces import (
    REVIEW_CATEGORIES,
    RIGID_CATEGORIES,
    SOFT_CATEGORIES,
    DiscoveryConfig,
    ObstacleIndex,
)
from long_horizon_vla.utils.momanip_instruction_grounding import (
    platform_instruction_name,
)


@dataclass(frozen=True)
class NativeLayoutConfig:
    # Formal policy; validation explicitly forces native rather than changing
    # the production distribution or silently falling back to an added platform.
    native_support_probability: float = 0.5
    target_surface_uniform_fraction: float = 0.25
    target_surface_access_hint_weighting: bool = True
    target_edge_preference_probability: float = 0.8
    target_edge_band_m: float = 0.12
    target_platform_distractors_min: int = 1
    target_platform_distractors_max: int = 1
    scene_background_objects_min: int = 4
    scene_background_objects_max: int = 12
    clutter_object_clearance: float = 0.04
    clutter_target_pair_min_separation: float = 0.30
    clutter_target_pair_max_separation: float = 0.65
    clutter_object_placement_retries: int = 96
    background_footprint_precheck: bool = False
    furniture_drop_offset: float = 0.03
    yaw_choices_deg: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
    # All inventoried categories remain proposals, including semantic review.
    # A label is not evidence of physical success or permanent impossibility.
    categories: tuple[str, ...] = tuple(
        sorted(RIGID_CATEGORIES | SOFT_CATEGORIES | REVIEW_CATEGORIES)
    )

    reviewed_support_ids: tuple[str, ...] | None = None
    reviewed_center_regions: dict | None = None
    access_floor_xy: tuple | None = None
    exposed_top_only: bool = False
    single_target: bool = False

    def __post_init__(self):
        if not 0 <= self.target_edge_preference_probability < 1:
            raise ValueError("Keep a positive uniform share of target center positions")
        if not np.isfinite(self.target_edge_band_m) or self.target_edge_band_m <= 0:
            raise ValueError("Target edge preference band must be positive and finite")
        if not 0 <= self.native_support_probability <= 1:
            raise ValueError("native_support_probability must be in [0, 1]")
        if not 0 < self.target_surface_uniform_fraction <= 1:
            raise ValueError("Keep a positive uniform share for every target support")
        for lower, upper, minimum in [
            (
                self.target_platform_distractors_min,
                self.target_platform_distractors_max,
                0 if self.single_target else 1,
            ),
            (self.scene_background_objects_min, self.scene_background_objects_max, 0),
        ]:
            if (
                not isinstance(lower, int)
                or not isinstance(upper, int)
                or not minimum <= lower <= upper
            ):
                raise ValueError("Invalid object count range; target support needs A/B")
        if self.single_target and any((self.target_platform_distractors_min,
                                       self.target_platform_distractors_max,
                                       self.scene_background_objects_min,
                                       self.scene_background_objects_max)):
            raise ValueError("Single-target layouts cannot contain distractors or background objects")
        if self.clutter_object_placement_retries < 1:
            raise ValueError("Placement draw budget must be positive")
        values = [
            self.clutter_object_clearance,
            self.furniture_drop_offset,
            self.clutter_target_pair_min_separation,
            self.clutter_target_pair_max_separation,
        ]
        if not all(np.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Distances must be finite and nonnegative")
        if (
            self.clutter_target_pair_max_separation
            < self.clutter_target_pair_min_separation
        ):
            raise ValueError("Invalid pair separation range")
        if not self.yaw_choices_deg or not all(np.isfinite(self.yaw_choices_deg)):
            raise ValueError("Finite yaw choices are required")
        if not self.categories:
            raise ValueError("At least one candidate category is required")


@dataclass(frozen=True)
class GroupSupportChoice:
    source: str
    native_probability: float
    native_only_validation: bool = False

    def __post_init__(self):
        if self.source not in {"native", "added_platform"}:
            raise ValueError("Unknown support source")
        if not 0 <= self.native_probability <= 1:
            raise ValueError("Invalid source probability")
        if self.native_only_validation and self.source != "native":
            raise ValueError("Native validation cannot select added platforms")


def choose_group_support(
    rng, config: NativeLayoutConfig, *, native_only_validation=False
):
    """Call once for a new layout group, never for a snapshot replay of A/B."""
    p = config.native_support_probability
    source = (
        "native" if native_only_validation or rng.random() < p else "added_platform"
    )
    return GroupSupportChoice(source, p, native_only_validation)


def dispatch_group_layout(
    choice: GroupSupportChoice, *, native: Callable, added_platform: Callable
):
    """A reset hook: delegate added-platform sampling to its existing provider.

    Do not catch failures and change sources: the failed group draw must remain
    observable to the caller's existing bounded reset/episode retry controller.
    """
    return native() if choice.source == "native" else added_platform()


@dataclass(frozen=True)
class LayoutAsset:
    geometry: PlacementAsset
    prim_path: str
    confusion_group: str

    @property
    def object_id(self):
        return self.geometry.object_id


@dataclass(frozen=True)
class NativeObjectPlacement:
    object_id: str
    prim_path: str
    confusion_group: str
    support_id: str
    support_instance_path: str
    support_category: str
    role: str
    center_xyz: tuple[float, float, float]
    position: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    yaw_deg: float
    support_source: str = "native"


@dataclass(frozen=True)
class SceneBackgroundLayout:
    objects: tuple[NativeObjectPlacement, ...]
    requested_count: int
    eligible_support_count: int
    sampling_diagnostics: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class NativeGroupLayout:
    scene: str
    scan_fingerprint: str
    source_choice: GroupSupportChoice
    target_support_id: str
    objects: tuple[NativeObjectPlacement, ...]
    requested_target_count: int
    requested_background_count: int
    eligible_support_count: int
    sampling_diagnostics: tuple[tuple[str, int], ...] = ()

    @classmethod
    def from_payload(cls, payload):
        """Restore an immutable proposal, refusing altered recorded poses."""
        objects = []
        for raw in payload["objects"]:
            obj = dict(raw)
            for key in ("center_xyz", "position", "quaternion_xyzw"):
                obj[key] = tuple(obj[key])
            objects.append(NativeObjectPlacement(**obj))
        layout = cls(
            scene=payload["scene"],
            scan_fingerprint=payload["scan_fingerprint"],
            source_choice=GroupSupportChoice(**payload["source_choice"]),
            target_support_id=payload["target_support_id"],
            objects=tuple(objects),
            requested_target_count=payload["requested_target_count"],
            requested_background_count=payload["requested_background_count"],
            eligible_support_count=payload["eligible_support_count"],
            sampling_diagnostics=tuple(map(tuple, payload["sampling_diagnostics"])),
        )
        if layout.layout_id != payload["layout_id"]:
            raise ValueError("Frozen layout fingerprint mismatch")
        return layout

    @property
    def target_candidate_ids(self):
        return tuple(o.object_id for o in self.objects if o.role == "target_candidate")

    @property
    def layout_id(self):
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()

    def payload(self):
        return {
            **asdict(self),
            "layout_id": self.layout_id,
            "target_candidate_ids": self.target_candidate_ids,
            "status": "geometry_proposal",
            "robot_planning_validated": False,
            "physics_validated": False,
        }


class NativeLayoutSamplingError(RuntimeError):
    """One bounded proposal failed, not a permanent region/asset rejection."""

    def __init__(self, reason, diagnostics):
        self.reason = reason
        self.diagnostics = {
            **diagnostics,
            "scope": "one_layout_draw",
            "permanent_rejection": False,
        }
        super().__init__(reason)


def minimum_caliper_width(geometry):
    """Minimum width over every orientation, using convex-hull edge normals."""
    hull = geometry.convex_hull
    if hull.is_empty or hull.geom_type != "Polygon":
        return 0.0
    points = np.asarray(hull.exterior.coords)[:-1]
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    normals = np.c_[-edges[:, 1], edges[:, 0]][lengths > 1e-12]
    normals /= lengths[lengths > 1e-12, None]
    return float(np.ptp(points @ normals.T, axis=0).min())


def composite_support_instances(
    patches, assigned, footprint, epsilon, *, reference_z=None
):
    """Return only the assigned support and coincident textile/seat covers."""
    owners = {assigned["instance_path"]}
    if reference_z is None:
        reference_z = assigned["z"]
    if not shape(assigned["support_polygon"]).covers(footprint):
        return frozenset(owners)
    families = (
        frozenset({"bed", "bedding", "cushion"}),
        frozenset({"sofa", "couch", "cushion"}),
        frozenset({"table", "dining_table", "coffee_table", "tablecloth"}),
    )
    families = [family for family in families if assigned["category"] in family]
    if not families:
        return frozenset(owners)
    for patch in patches:
        if patch["instance_path"] in owners:
            continue
        if not any(patch["category"] in family for family in families):
            continue
        # Two distinct furniture bodies are not aliases merely because they
        # happen to touch. At least one side must be its textile/seat cover.
        if not {assigned["category"], patch["category"]} & {
            "bedding",
            "cushion",
            "tablecloth",
        }:
            continue
        if abs(patch["z"] - reference_z) > epsilon:
            continue
        if shape(patch["support_polygon"]).intersection(footprint).area > 1e-10:
            owners.add(patch["instance_path"])
    return frozenset(owners)


def composite_support_owners(sampler, obj):
    """Resolve coincident furniture/cover patches without allowing nearby props."""
    asset = next(a for a in sampler.assets if a.object_id == obj.object_id)
    footprint = affinity.translate(
        sampler.geometry.footprint(asset, obj.yaw_deg), *obj.center_xyz[:2]
    )
    return composite_support_instances(
        sampler.patches,
        sampler.patch_map[obj.support_id],
        footprint,
        sampler.geometry.config.surface_epsilon_m,
        reference_z=obj.center_xyz[2],
    )


class NativePlacementGeometry:
    """Lazily sample centers for the drawn asset's footprint and orientation.

    The whole runtime-collider XY convex hull must fit, including over holes.
    USD obstruction checks include every scene object, not only the support.
    Center regions are cached only for pairs drawn by the runtime sampler.
    Complex boundaries use bounded rejection sampling with exact full-footprint
    containment, avoiding a costly Minkowski union for each random asset/yaw.
    No offline drop/IK success list or nearby-floor heuristic is consulted.
    """

    def __init__(self, patches, index: ObstacleIndex, config: DiscoveryConfig, *, reviewed_center_regions=None, access_floor_xy=None):
        self.patches = {p["patch_id"]: p for p in patches}
        self.index, self.config = index, config
        self.supports = {
            k: shape(p["support_polygon"]).buffer(-config.edge_margin_m)
            for k, p in self.patches.items()
        }
        self.reviewed_regions = None if reviewed_center_regions is None else {
            k: shapely.union_all([shape(r) for r in reviewed_center_regions.get(k, [])])
            for k in self.patches}
        self.access_floor_xy = access_floor_xy
        self._access_regions = {}
        self._triangles, self._footprints = {}, {}
        self._center_regions = {}
        self._non_support_indexes = {}

    def footprint(self, asset, yaw):
        key = asset.object_id, float(yaw)
        if key not in self._footprints:
            if len(self._footprints) >= 1024:
                self._footprints.pop(next(iter(self._footprints)))
            self._footprints[key] = asset.geometry.footprint(yaw)
        return self._footprints[key]

    def sample_center(
        self,
        patch_id,
        rng,
        *,
        asset=None,
        yaw=0,
        anchor=None,
        pair_min=0,
        pair_max=None,
        edge_preference_probability=0.0,
        edge_band=0.20,
    ):
        region = self.supports[patch_id]
        key = patch_id
        rejection_footprint = (
            self.footprint(asset, yaw)
            if asset is not None and shapely.get_num_coordinates(region) > 256
            else None
        )
        if asset is not None and rejection_footprint is None:
            key = (patch_id, asset.object_id, float(yaw))
            if key not in self._center_regions:
                if len(self._center_regions) >= 128:
                    self._center_regions.clear()
                    self._triangles.clear()
                self._center_regions[key] = erode_by_footprint(
                    region, self.footprint(asset, yaw), 0
                )
            region = self._center_regions[key]
        if self.reviewed_regions is not None:
            region = region.intersection(self.reviewed_regions[patch_id])
        if anchor is not None:
            circle = Point(anchor)
            region = region.intersection(circle.buffer(pair_max)).difference(
                circle.buffer(pair_min)
            )
            key = (key, tuple(anchor), pair_min, pair_max)
        if region.is_empty:
            return None
        if (
            edge_preference_probability > 0
            and rng.random() < edge_preference_probability
        ):
            preferred = region.difference(self.supports[patch_id].buffer(-edge_band))
            if not preferred.is_empty and preferred.area > 1e-12:
                region = preferred
                key = (key, "edge_preference", float(edge_band))
        if key not in self._triangles:
            if len(self._triangles) >= 256:
                self._triangles.clear()
            triangles = list(
                shapely.get_parts(shapely.constrained_delaunay_triangles(region))
            )
            if not triangles:
                self._triangles[key] = None
            else:
                points = np.asarray([list(t.exterior.coords)[:3] for t in triangles])
                cdf = np.cumsum([t.area for t in triangles])
                self._triangles[key] = points, cdf / cdf[-1]
        cached = self._triangles[key]
        if cached is None:
            return None
        points, cdf = cached
        for _ in range(128 if rejection_footprint is not None else 1):
            tri = points[min(int(np.searchsorted(cdf, rng.random())), len(points) - 1)]
            u, v = rng.random(2)
            u = np.sqrt(u)
            xy = (1 - u) * tri[0] + u * (1 - v) * tri[1] + u * v * tri[2]
            if rejection_footprint is None or self.supports[patch_id].covers(
                affinity.translate(rejection_footprint, *xy)
            ):
                return xy
        # A bounded random draw is not a proof that this asset cannot fit.
        return None

    def check(self, patch_id, asset, yaw, xy):
        if self.reviewed_regions is not None and not self.reviewed_regions[patch_id].covers(Point(xy)):
            return None, "sampled_center_outside_reviewed_region"
        polygon = affinity.translate(self.footprint(asset, yaw), *xy)
        if not self.supports[patch_id].covers(polygon):
            return None, "sampled_footprint_outside_support"
        p, c = self.patches[patch_id], self.config
        expanded = polygon.buffer(c.obstacle_margin_m)
        obstacles, _ = self.index.projected(
            expanded.bounds,
            p["z"] + c.surface_epsilon_m,
            p["z"] + float(asset.geometry.dimensions[2]) + c.overhead_margin_m,
        )
        if not obstacles.is_empty and expanded.intersects(obstacles):
            return None, "sampled_pose_obstructed"
        # Ignore the assigned surface's numerical thickness, but never ignore
        # another instance in that band (thin trays and overlapping cabinets).
        # Coincident covers remain valid only through the explicit owner rule.
        support_instances = composite_support_instances(
            self.patches.values(), p, polygon, c.surface_epsilon_m
        )
        if support_instances not in self._non_support_indexes:
            if len(self._non_support_indexes) >= 128:
                self._non_support_indexes.clear()
            self._non_support_indexes[support_instances] = (
                self.index.excluding_instances(support_instances)
            )
        near_support, _ = self._non_support_indexes[support_instances].projected(
            expanded.bounds,
            p["z"],
            p["z"] + c.surface_epsilon_m,
        )
        if not near_support.is_empty and expanded.intersects(near_support):
            return None, "sampled_pose_obstructed"
        from .native_support_drop_band import obstructed_drop_band

        if obstructed_drop_band(self.index, p, expanded, support_instances):
            return None, "sampled_pose_obstructed_drop_band"
        if self.access_floor_xy is not None:
            key = patch_id, asset.object_id, float(yaw)
            if key not in self._access_regions:
                from long_horizon_vla.task.native_support_access import accessible_regions
                region = self.supports[patch_id] if self.reviewed_regions is None else self.reviewed_regions[patch_id]
                footprint = self.footprint(asset, yaw)
                radius = np.linalg.norm(np.asarray(footprint.exterior.coords), axis=1).max()
                parts, _, _ = accessible_regions(p, [region], self.index, c, self.access_floor_xy,
                                                 radius=radius, height=float(asset.geometry.dimensions[2]))
                if len(self._access_regions) >= 128:
                    self._access_regions.clear()
                self._access_regions[key] = shapely.union_all(parts)
            if not self._access_regions[key].covers(Point(xy)):
                return None, "sampled_pose_no_external_access"
        return polygon, None


class NativeLayoutSampler:
    """Generate one layout proposal; reuse the production caller's retry loop."""

    def __init__(
        self, inventory, assets, index, config=None, *, target_pose_filter=None
    ):
        self.config = config or NativeLayoutConfig()
        self.target_pose_filter = target_pose_filter
        if not inventory["source"]["geometry_source_complete"]:
            raise ValueError(
                "Incomplete USD source needs review, not an empty-space assumption"
            )
        self.scene, self.scan_fingerprint = (
            inventory["scene"],
            inventory["scan_fingerprint"],
        )
        self.assets = tuple(assets)
        if len({a.object_id for a in assets}) != len(assets) or len(
            {a.prim_path for a in assets}
        ) != len(assets):
            raise ValueError("Object IDs and runtime prim paths must be unique")
        if (
            len(
                {
                    a.confusion_group
                    for a in assets
                    if a.confusion_group != "unclassified"
                }
            )
            < (1 if self.config.single_target else 2)
        ):
            raise ValueError("Layout requires one target class or two distinguishable A/B classes")
        # Raw patches, including reference-cylinder rejects; no top-N truncation.
        tops = {}
        if self.config.exposed_top_only:
            for mesh in index.meshes:
                tops[mesh.instance_path] = max(
                    tops.get(mesh.instance_path, -np.inf),
                    float(mesh.triangles[:, :, 2].max()),
                )
        self.patches = tuple(
            p for p in inventory["patches"]
            if p["category"] in self.config.categories
            and (self.config.reviewed_support_ids is None
                 or p["patch_id"] in self.config.reviewed_support_ids)
            and (not self.config.exposed_top_only
                 or p["z"] >= tops.get(p["instance_path"], np.inf) - .02)
        )
        if not self.patches:
            raise ValueError("No supports in the configured semantic candidate scope")
        self.patch_map = {p["patch_id"]: p for p in self.patches}
        self.geometry = NativePlacementGeometry(
            self.patches, index, DiscoveryConfig(**inventory["config"]),
            reviewed_center_regions=self.config.reviewed_center_regions, access_floor_xy=self.config.access_floor_xy
        )
        self._target_shape_bounds = []
        self._asset_shape_bounds = {}
        for asset in self.assets:
            footprint = self.geometry.footprint(asset, 0)
            width, area = minimum_caliper_width(footprint), footprint.area
            self._asset_shape_bounds[asset.object_id] = (width, area)
            if asset.confusion_group == "unclassified":
                continue
            self._target_shape_bounds.append(
                (
                    asset.confusion_group,
                    width,
                    area,
                )
            )
        self._support_shape_bounds = {
            key: (minimum_caliper_width(support), support.area)
            for key, support in self.geometry.supports.items()
        }
        # A bounding-box diagonal is an upper bound on center separation.
        # This proof only removes the surface from A/B targeting under the
        # configured spacing; it stays eligible for single background objects.
        self.target_patches = tuple(
            p for p in self.patches
            if (self.config.single_target and not self.geometry.supports[p["patch_id"]].is_empty)
            or (not self.config.single_target and self._can_span_pair(p))
        )
        areas = np.array(
            [self.geometry.supports[p["patch_id"]].area for p in self.target_patches]
        )
        self.target_weight_source = "raw_support_area"
        if self.config.target_surface_access_hint_weighting:
            accessible = Counter()
            for region in inventory.get("regions", ()):
                count = int(region.get("sampled_center_count", 0))
                nearby = int(region.get("nearby_floor_center_count", 0))
                if count > 0:
                    accessible[region["patch_id"]] += float(
                        region["center_area_m2"]
                    ) * np.clip(nearby / count, 0, 1)
            hinted = np.asarray(
                [accessible[p["patch_id"]] for p in self.target_patches]
            )
            if hinted.sum() > 0:
                areas = hinted
                self.target_weight_source = "reference_clear_area_with_nearby_floor"
        # The reference footprint and nearby-floor scan are only a preference.
        # Every geometrically possible raw patch keeps its uniform probability,
        # even if a smaller real asset fits where the reference cylinder did not.
        fraction = self.config.target_surface_uniform_fraction
        self.target_weights = (
            fraction / len(areas) + (1 - fraction) * areas / areas.sum()
            if len(areas)
            else np.array([])
        )

    def _can_span_pair(self, patch):
        support = self.geometry.supports[patch["patch_id"]]
        if support.is_empty:
            return False
        x0, y0, x1, y1 = support.bounds
        if np.hypot(x1 - x0, y1 - y0) < self.config.clutter_target_pair_min_separation:
            return False
        # Necessary conditions for two nonoverlapping, distinguishable objects
        # at ANY yaw. These bounds prove impossibility; failed draws/IK do not.
        width = self._support_shape_bounds[patch["patch_id"]][0]
        class_areas = {}
        for group, asset_width, area in self._target_shape_bounds:
            if asset_width <= width + 1e-10:
                class_areas[group] = min(area, class_areas.get(group, float("inf")))
        areas = sorted(class_areas.values())
        return len(areas) >= 2 and sum(areas[:2]) <= support.area + 1e-10

    def _place(
        self,
        patch,
        available,
        placed,
        occupied,
        rng,
        diagnostics,
        *,
        role,
        target_platform_names=None,
    ):
        cfg = self.config
        used_groups = {
            o.confusion_group
            for o in placed
            if o.support_instance_path == patch["instance_path"]
        }
        if role == "scene_background":
            # Both A/B targets must remain unique under the existing language
            # contract. "table" also describes "dining table", as in grounding.
            candidate_words = platform_instruction_name(
                {"name": patch["category"]}
            ).split()
            names = target_platform_names or {}
            for obj in placed:
                if obj.role != "target_candidate":
                    continue
                target_name = names.get(obj.support_instance_path, obj.support_category)
                target_words = platform_instruction_name({"name": target_name}).split()
                if set(target_words).issubset(candidate_words):
                    used_groups.add(obj.confusion_group)
        support_width, support_area = self._support_shape_bounds[patch["patch_id"]]
        eligible = [
            a
            for a in available
            if a.confusion_group not in used_groups
            and (role != "target_candidate" or a.confusion_group != "unclassified")
            # Rotation-independent necessary bounds only. Avoid spending pose
            # attempts on an asset that cannot fit at any location or yaw.
            and self._asset_shape_bounds[a.object_id][0] <= support_width + 1e-10
            and self._asset_shape_bounds[a.object_id][1] <= support_area + 1e-10
        ]
        if not eligible:
            diagnostics["no_unused_distinguishable_asset_with_possible_footprint"] += 1
            return None
        by_class = {}
        for a in eligible:
            by_class.setdefault(a.confusion_group, []).append(a)
        classes = sorted(by_class)
        for _ in range(cfg.clutter_object_placement_retries):
            group = by_class[classes[int(rng.integers(len(classes)))]]
            asset = group[int(rng.integers(len(group)))]
            yaw = float(rng.choice(cfg.yaw_choices_deg))
            targets = [o for o in placed if o.role == "target_candidate"]
            anchor = (
                targets[0].center_xyz[:2]
                if role == "target_candidate" and targets
                else None
            )
            xy = self.geometry.sample_center(
                patch["patch_id"],
                rng,
                asset=asset,
                yaw=yaw,
                anchor=anchor,
                pair_min=cfg.clutter_target_pair_min_separation,
                pair_max=cfg.clutter_target_pair_max_separation,
                edge_preference_probability=(
                    cfg.target_edge_preference_probability
                    if role == "target_candidate"
                    else 0.0
                ),
                edge_band=cfg.target_edge_band_m,
            )
            if xy is None:
                diagnostics["sampled_asset_has_no_center_region"] += 1
                continue
            suggest_yaw = getattr(self.target_pose_filter, "suggest_yaw", None)
            if role == "target_candidate" and callable(suggest_yaw):
                proposed = float(suggest_yaw(patch, asset, yaw, xy))
                if not np.isfinite(proposed):
                    raise ValueError("Native placement guide returned an invalid yaw")
                if abs(proposed - yaw) > 1e-8:
                    diagnostics["target_orientation_adjustments"] += 1
                yaw = proposed
                # The sampled center was drawn for the initial orientation.
                # Every check below uses the proposed orientation, including
                # full footprint containment and existing object occupancy.
            if role == "target_candidate" and not targets and not cfg.single_target:
                x0, y0, x1, y1 = self.geometry.supports[patch["patch_id"]].bounds
                corners = np.array([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
                if (
                    np.linalg.norm(corners - xy, axis=1).max()
                    < cfg.clutter_target_pair_min_separation
                ):
                    diagnostics["sampled_primary_leaves_no_pair_span"] += 1
                    continue
            if role == "target_candidate" and targets:
                distance = np.linalg.norm(xy - targets[0].center_xyz[:2])
                if (
                    not cfg.clutter_target_pair_min_separation
                    <= distance
                    <= cfg.clutter_target_pair_max_separation
                ):
                    diagnostics["sampled_pair_separation"] += 1
                    continue
            # Check global occupancy before expensive USD geometry. Different
            # height bands may overlap in XY only if their volumes are separated.
            footprint = affinity.translate(self.geometry.footprint(asset, yaw), *xy)
            if (role == "scene_background" and cfg.background_footprint_precheck
                    and not self.geometry.supports[patch["patch_id"]].covers(footprint)):
                # The identical predicate in geometry.check would reject this
                # proposal after scanning all occupied objects. No RNG draws,
                # margins, accepted poses or target sampling are changed.
                diagnostics["sampled_footprint_outside_support"] += 1
                continue
            bottom, top = (
                patch["z"],
                patch["z"] + asset.geometry.dimensions[2] + cfg.furniture_drop_offset,
            )
            if any(
                bottom <= hi + cfg.clutter_object_clearance
                and top >= lo - cfg.clutter_object_clearance
                and (
                    footprint.distance(other) < cfg.clutter_object_clearance
                    or footprint.intersection(other).area > 1e-12
                )
                for lo, hi, other in occupied
            ):
                diagnostics["sampled_object_overlap"] += 1
                continue
            footprint, reason = self.geometry.check(patch["patch_id"], asset, yaw, xy)
            if reason:
                diagnostics[reason] += 1
                continue
            if (
                role == "target_candidate"
                and self.target_pose_filter is not None
                and not self.target_pose_filter(patch, asset, yaw, xy)
            ):
                # Reuse this sampler's existing bounded pose attempts. A failed
                # stand hint says nothing about the entire surface or asset.
                diagnostics["sampled_pose_without_guide_stand"] += 1
                continue
            center = np.r_[xy, patch["z"]]
            position = (
                center
                - rotation(yaw) @ asset.geometry.pivot
                + [0, 0, cfg.furniture_drop_offset]
            )
            obj = NativeObjectPlacement(
                asset.object_id,
                asset.prim_path,
                asset.confusion_group,
                patch["patch_id"],
                patch["instance_path"],
                patch["category"],
                role,
                tuple(map(float, center)),
                tuple(map(float, position)),
                tuple(
                    map(float, Rotation.from_euler("z", yaw, degrees=True).as_quat())
                ),
                yaw,
            )
            placed.append(obj)
            occupied.append((bottom, top, footprint))
            available.remove(asset)
            return obj
        return None

    def sample(self, rng, choice: GroupSupportChoice, *, target_support_id=None):
        if choice.source != "native":
            raise ValueError("Delegate added_platform to the existing layout sampler")
        diagnostics = Counter()
        cfg = self.config
        if not self.target_patches:
            raise NativeLayoutSamplingError(
                "target_pair_spacing_geometrically_impossible", {}
            )
        if target_support_id is None:
            patch = self.target_patches[
                int(rng.choice(len(self.target_patches), p=self.target_weights))
            ]
        else:
            patch = next(
                (p for p in self.target_patches if p["patch_id"] == target_support_id),
                None,
            )
            if patch is None:
                raise NativeLayoutSamplingError(
                    "variant_target_support_unavailable", {}
                )
        target_count = 1 + int(
            rng.integers(
                cfg.target_platform_distractors_min,
                cfg.target_platform_distractors_max + 1,
            )
        )
        background_count = int(
            rng.integers(
                cfg.scene_background_objects_min, cfg.scene_background_objects_max + 1
            )
        )
        available, placed, occupied = list(self.assets), [], []
        for _ in range(target_count):
            obj = self._place(
                patch,
                available,
                placed,
                occupied,
                rng,
                diagnostics,
                role="target_candidate",
            )
            if obj is None:
                if len(placed) >= 1 + cfg.target_platform_distractors_min:
                    break  # Same optional-count cap as existing clutter layouts.
                raise NativeLayoutSamplingError(
                    "target_pair_draw_exhausted",
                    {
                        "target_support_id": patch["patch_id"],
                        "draw_failures": dict(diagnostics),
                        "placed_target_count": len(placed),
                    },
                )
        background = self.sample_background(
            rng,
            existing_objects=tuple(placed),
            requested_count=background_count,
            excluded_support_ids=(patch["patch_id"],),
        )
        diagnostics.update(dict(background.sampling_diagnostics))
        return NativeGroupLayout(
            self.scene,
            self.scan_fingerprint,
            choice,
            patch["patch_id"],
            (*placed, *background.objects),
            target_count,
            background_count,
            len(self.patches),
            tuple(sorted(diagnostics.items())),
        )

    def sample_background(
        self,
        rng,
        *,
        existing_objects=(),
        requested_count=None,
        excluded_support_ids=(),
        dynamic_obstacles=None,
        target_platform_names=None,
    ):
        """Shared by native and added-platform target layouts.

        Existing targets stay fixed. Added-platform callers must supply their
        current collision volumes as (bottom, top, world XY polygon) tuples;
        they must not sample native clutter against an incomplete scene model.
        """
        if (
            any(o.support_source == "added_platform" for o in existing_objects)
            and dynamic_obstacles is None
        ):
            raise ValueError(
                "Added-platform background sampling requires platform collision volumes"
            )
        cfg, diagnostics = self.config, Counter()
        if requested_count is None:
            requested_count = int(
                rng.integers(
                    cfg.scene_background_objects_min,
                    cfg.scene_background_objects_max + 1,
                )
            )
        if (
            not cfg.scene_background_objects_min
            <= requested_count
            <= cfg.scene_background_objects_max
        ):
            raise ValueError("Background count outside configured range")
        used = {o.object_id for o in existing_objects}
        available = [a for a in self.assets if a.object_id not in used]
        assets_by_id = {a.object_id: a for a in self.assets}
        placed, occupied = list(existing_objects), list(dynamic_obstacles or ())
        for obj in placed:
            geom = assets_by_id[obj.object_id].geometry
            rot = Rotation.from_quat(obj.quaternion_xyzw).as_matrix()
            points = geom.vertices @ rot.T + obj.position
            occupied.append(
                (
                    min(obj.center_xyz[2], points[:, 2].min()),
                    points[:, 2].max(),
                    MultiPoint(points[:, :2]).convex_hull,
                )
            )
        # Every eligible support participates, regardless of target source.
        backgrounds = [
            p for p in self.patches if p["patch_id"] not in excluded_support_ids
        ]
        rng.shuffle(backgrounds)
        background_placed = 0
        for other in backgrounds:
            if background_placed >= requested_count or not available:
                break
            if self._place(
                other,
                available,
                placed,
                occupied,
                rng,
                diagnostics,
                role="scene_background",
                target_platform_names=target_platform_names,
            ):
                background_placed += 1
        if background_placed < cfg.scene_background_objects_min:
            raise NativeLayoutSamplingError(
                "background_draw_exhausted",
                {
                    "draw_failures": dict(diagnostics),
                    "placed_background_count": background_placed,
                },
            )
        return SceneBackgroundLayout(
            tuple(placed[len(existing_objects) :]),
            requested_count,
            len(self.patches),
            tuple(sorted(diagnostics.items())),
        )
