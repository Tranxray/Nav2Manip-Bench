"""Bounded, instance-level cleanup proposals; never edit a source or live scene.

These proposals are inputs to the synchronized USD / collision / navigation
variant pipeline. In particular, nearby chairs are candidates, not validated removals.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass

import numpy as np
from shapely.geometry import box, shape
from long_horizon_vla.task.native_cleanup_workspace import SeatCleanupWorkspace, slab_projection

SURFACE_ITEMS = frozenset(
    {
        "book",
        "bowl",
        "cup",
        "plate",
        "chopstick",
        "spoon",
        "fork",
        "knife",
        "kitchenware",
        "cookware",
        "decorative_box",
        "office_supply",
        "ornament",
        "toy",
        "bathroom_product",
        "bottle",
        "flower",
        "vase",
        "cosmetic",
        "tray",
        "tea_set",
        "wine_set",
        "fruit",
        "pillow",
        "throw_pillow",
        "picture_frame",
        "kettle",
        "basket",
        "cloth",
        "bag",
    }
)
APPROACH_ITEMS = frozenset({"chair", "stool"})

# Exact, complete sets of mesh-local geometry, visually reviewed as portable
# clutter. Other unknown assets require the contextual geometry check below.
REVIEWED_ASSET_CATEGORIES = {
    # kujiale_0005 / bathroom_636930 / unknown_0008: tea tray, two mesh parts.
    "f11b218891329af07865c131822ca5a94227ab226ed169bbbd9f5d4212c71bb4": "tray",
}
# kujiale_0035 dining-table folded napkins, reviewed in all_folded_linens.png.
# Scope overrides by original category AND the complete mesh signature.
# Large/unreviewed table linens retain the geometric conditional policy.
REVIEWED_LINEN_CATEGORIES = {
    '05cdb83ff505eb97dcb4ba73a6c7915967ceac348f3a02f9140dbac76cb2c803': "cloth",  # tablecloth_0000
    'debea0ad8866392c83d259b90994823fc55eca7d38aabc0801a562941a6a335e': "cloth",  # tablecloth_0001
    '89b6a0589c2dc73573ba79c023d3b9a289c14e48763da5c312115875e1f65e27': "cloth",  # tablecloth_0002
    '7e949566290ddc463cf549449a03a7cb9e2b84e4b679c094a2fcfdb60769f2a7': "cloth",  # tablecloth_0003
    'e1eb19552fe0a2059d1f096135c26e867a91a7d9a2f32660efc5dde3a659e5a0': "cloth",  # tablecloth_0004
    '7e92e03942d080580cab5dbd7998b03460f4af5c6523723e4158f3255f202503': "cloth",  # tablecloth_0005
    '983d48fc86c11d1b3a2ac02803aec9aa5c900af280e05bda157c0366b5402e10': "cloth",  # tablecloth_0006
    '5c564510218950362967be267233944107f32416a790d5fc51a9962c639df00b': "cloth",  # tablecloth_0007
}
CONTAINER_CATEGORIES = frozenset({
    "vase", "bottle", "cup", "bowl", "basket", "tray", "decorative_box",
    "kitchenware", "cookware", "tea_set", "wine_set",
})

CONDITIONAL_SURFACE_POLICY = dict(
    unknown_max_xy_m=.4, unknown_max_height_m=.3,
    linen_max_xy_m=.8, linen_max_height_m=.04,
    min_footprint_width_m=.01, contact_coverage=.9,
    max_support_area_fraction=.5,
)


def asset_geometry_key(parts):
    digests = [p.asset_part_digest for p in parts]
    if not digests or any(d is None for d in digests):
        return None
    return hashlib.sha256(json.dumps(sorted(digests)).encode()).hexdigest()


@dataclass(frozen=True)
class NativeCleanupConfig:
    clear_workspace: bool = False
    max_surface_instances: int = 6
    max_approach_removals: int = 2
    max_approach_candidates: int = 8
    max_item_xy_extent_m: float = 0.8
    max_item_height_m: float = 0.6
    support_contact_tolerance_m: float = 0.04
    support_overlap_fraction: float = 0.8
    approach_distance_m: float = 1.0
    group_fragmented_seat_surfaces: bool = True
    seat_workspace_max_slope_deg: float = 45.0
    group_approach_dependents: bool = False

    def __post_init__(self):
        if not isinstance(self.clear_workspace, bool):
            raise ValueError("clear_workspace must be boolean")
        if not isinstance(self.group_fragmented_seat_surfaces, bool):
            raise ValueError("group_fragmented_seat_surfaces must be boolean")
        if not isinstance(self.group_approach_dependents, bool):
            raise ValueError("group_approach_dependents must be boolean")
        if not np.isfinite(self.seat_workspace_max_slope_deg) or not 0 < self.seat_workspace_max_slope_deg < 90:
            raise ValueError("seat workspace slope must be between 0 and 90 degrees")
        for value in (
            self.max_surface_instances,
            self.max_approach_removals,
            self.max_approach_candidates,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("Cleanup budgets must be nonnegative integers")
        if self.max_approach_removals > self.max_approach_candidates:
            raise ValueError("Approach removal budget exceeds candidate budget")
        for value in (
            self.max_item_xy_extent_m,
            self.max_item_height_m,
            self.support_contact_tolerance_m,
            self.approach_distance_m,
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Cleanup distances must be positive and finite")
        if not 0 < self.support_overlap_fraction <= 1:
            raise ValueError("Support overlap fraction must be in (0, 1]")


@dataclass(frozen=True)
class SceneInstance:
    path: str
    category: str
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    mesh_paths: tuple[str, ...]
    original_category: str | None = None

    @property
    def footprint(self):
        return box(*self.lower[:2], *self.upper[:2])


@dataclass(frozen=True)
class CleanupProposal:
    scene: str
    scan_fingerprint: str
    support_id: str
    support_instance_path: str
    surface_items: tuple[SceneInstance, ...]
    approach_candidates: tuple[SceneInstance, ...]
    config: NativeCleanupConfig
    withheld: tuple[tuple[str, str], ...] = ()
    surface_evidence: tuple[dict, ...] = ()
    approach_groups: tuple[dict, ...] = ()

    def payload(self):
        data = asdict(self)
        digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
        return {
            **data,
            "cleanup_id": digest,
            "status": "proposal_only",
            "applied_to_runtime": False,
            "navigation_improvement_validated": False,
            "source_assets_modified": False,
            "required_consistency": [
                "visual_usd",
                "physics",
                "planning",
                "navigation",
                "ab_recovery",
                "export",
            ],
        }


class NativeCleanupPlanner:
    def __init__(self, meshes, config=None):
        self.config = config or NativeCleanupConfig()
        groups = {}
        for mesh in meshes:
            groups.setdefault(mesh.instance_path, []).append(mesh)
        instances = []
        for path, parts in sorted(groups.items()):
            categories = {p.category for p in parts}
            if len(categories) != 1:
                raise ValueError(f"Ambiguous instance category: {path}")
            lower = np.min([p.triangles.min(axis=(0, 1)) for p in parts], axis=0)
            upper = np.max([p.triangles.max(axis=(0, 1)) for p in parts], axis=0)
            category = categories.pop()
            reviewed = REVIEWED_ASSET_CATEGORIES.get(asset_geometry_key(parts)) if category == "unknown" else None
            if category == "tablecloth":
                reviewed = REVIEWED_LINEN_CATEGORIES.get(asset_geometry_key(parts))
            instances.append(
                SceneInstance(
                    path,
                    reviewed or category,
                    tuple(lower),
                    tuple(upper),
                    tuple(sorted(p.prim_path for p in parts)),
                    category if reviewed else None,
                )
            )
        self.instances = tuple(instances)
        self.by_path = {i.path: i for i in instances}
        self.footprints = {i.path: i.footprint for i in instances}
        self._dependents = {}
        self._fragment_proposals = {}
        self.seat_workspace = SeatCleanupWorkspace(groups, self.config)
        self._conditional_evidence = {}
        self._conditional_upward = {}
        self._conditional_contacts = {}
        self._conditional_levels = {}

    def conditional_surface_evidence(self, item, patch, parent=None):
        """Infer small separate clutter from support/contact geometry.

        Unknown is not a removable category globally. Require an imported
        clutter instance, a compact body, and real upward support under its
        lowest geometry. This remains a static inference, not a mobility test.
        Small table linens use the same contact check; the selected support
        and linens covering most of it are preserved.
        """
        if item.category not in {'unknown', 'tablecloth'} or item.path == patch['instance_path']:
            return None
        support = parent.path if parent else patch['instance_path']
        c = CONDITIONAL_SURFACE_POLICY
        extent = np.asarray(item.upper) - item.lower
        unknown = item.category == 'unknown'
        if unknown and not all(re.fullmatch(r'SM_Clutter_\d+_Part_\d+(?:_\d+)?', p.rsplit('/', 1)[-1])
                               for p in item.mesh_paths):
            return None
        prefix = 'unknown' if unknown else 'linen'
        if (max(extent[:2]) > c[prefix+'_max_xy_m'] or extent[2] > c[prefix+'_max_height_m']
                or min(extent[:2]) < c['min_footprint_width_m']):
            return None
        tolerance = self.config.support_contact_tolerance_m
        level = parent.upper[2] if parent else patch['z']
        if abs(item.lower[2] - level) > tolerance:
            return None
        surface = parent.footprint if parent else shape(patch['support_polygon'])
        footprint = self.footprints[item.path]
        if surface.area <= 1e-8 or footprint.area / surface.area > c['max_support_area_fraction']:
            return None
        coverage = surface.intersection(footprint).area / footprint.area
        if coverage < c['contact_coverage']:
            return None
        # Reconstructed patches and their source fragments can share an ID.
        # Cache the actual surface and height, not just the discovery ID.
        key = (item.path, support, level, surface.wkb)
        if key in self._conditional_evidence:
            return self._conditional_evidence[key]
        self._conditional_evidence[key] = None
        groups = self.seat_workspace.groups
        if support not in self._conditional_upward:
            upward = []
            for part in groups.get(support, ()):
                t = part.triangles
                normals = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0]) * part.winding_sign
                lengths = np.linalg.norm(normals, axis=1)
                upward.append(t[(lengths > 1e-10) & (normals[:, 2] >= lengths*np.cos(np.deg2rad(10)))])
            self._conditional_upward[support] = np.concatenate(upward) if upward else np.empty((0,3,3))
        if item.path not in self._conditional_contacts:
            self._conditional_contacts[item.path] = slab_projection(
                np.concatenate([p.triangles for p in groups[item.path]]),
                item.lower[2], item.lower[2]+tolerance)
        contact = self._conditional_contacts[item.path]
        level_key = (support, item.lower[2])
        if level_key not in self._conditional_levels:
            self._conditional_levels[level_key] = slab_projection(self._conditional_upward[support],
                item.lower[2]-tolerance, item.lower[2]+tolerance)
        supporting = self._conditional_levels[level_key].intersection(surface)
        contact_coverage = contact.intersection(supporting).area / contact.area if contact.area > 1e-8 else 0.
        if contact_coverage < c['contact_coverage']:
            return None
        evidence = dict(instance_path=item.path, rule='supported_unknown_clutter' if unknown else 'supported_small_table_linen',
                        support_instance_path=support, extent_m=extent.tolist(),
                        footprint_coverage=coverage, bottom_contact_coverage=contact_coverage,
                        bottom_height_delta_m=item.lower[2]-level)
        self._conditional_evidence[key] = evidence
        return evidence

    def supported_dependents(self, parent):
        """Include stacked items and items inserted into removable containers.

        Bounds are deliberately conservative: a protected dependent prevents
        removing its container. Strictly increasing lower Z makes closures
        acyclic; XY overlap alone cannot attach neighboring objects.
        """
        if parent.path not in self._dependents:
            tolerance = self.config.support_contact_tolerance_m
            footprint = self.footprints[parent.path]
            children = []
            for child in self.instances:
                if child.path == parent.path or child.lower[2] <= parent.lower[2] + 1e-6:
                    continue
                other = self.footprints[child.path]
                if not footprint.intersects(other):
                    continue
                stacked = abs(child.lower[2] - parent.upper[2]) <= tolerance
                embedded = self.container_dependency(parent, child)
                if stacked or embedded:
                    children.append(child)
            self._dependents[parent.path] = tuple(children)
        return self._dependents[parent.path]

    def container_dependency(self, parent, child):
        """A container can hold contents whose canopy overhangs the table."""
        if not (
            parent.category in CONTAINER_CATEGORIES
            and parent.lower[2] + 1e-6 < child.lower[2]
            <= parent.upper[2] + self.config.support_contact_tolerance_m
        ):
            return False
        footprint, other = self.footprints[parent.path], self.footprints[child.path]
        area = min(footprint.area, other.area)
        return area > 1e-8 and footprint.intersection(other).area / area >= self.config.support_overlap_fraction

    def propose(self, inventory, patch):
        config = self.config
        polygon, z = shape(patch["support_polygon"]), patch["z"]
        support = patch["instance_path"]
        tolerance = config.support_contact_tolerance_m
        footprints = self.footprints
        workspace_evidence = {}
        inherited = {}
        if patch.get("continuous_support"):
            originals = {p['patch_id']: p for p in inventory.get('unmerged_patches', [])}
            for pid in patch['continuous_support']['source_patch_ids']:
                original = originals.get(pid)
                if original is None or original['instance_path'] != support or original.get('continuous_support'):
                    raise ValueError('Continuous support has invalid cleanup source fragments')
                key = (inventory['scan_fingerprint'], pid)
                if key not in self._fragment_proposals:
                    self._fragment_proposals[key] = self.propose(inventory, original)
                for item in self._fragment_proposals[key].surface_items:
                    inherited.setdefault(item.path, []).append(pid)
            workspace_evidence.update({path: dict(
                instance_path=path, rule='original_fragment_cleanup_of_continuous_support',
                source_patch_ids=ids) for path, ids in inherited.items()})

        def workspace_member(item):
            # Only query expensive raw contact geometry for candidates that
            # can belong to the selected furniture even in XY bounds.
            owner = self.by_path.get(support)
            if owner is None or footprints[support].intersection(footprints[item.path]).area / footprints[item.path].area < config.support_overlap_fraction:
                return False
            evidence = self.seat_workspace.evidence(patch, item)
            if evidence:
                workspace_evidence[item.path] = evidence
                return True
            return False

        def removable_item(item, *, contained=False, parent=None):
            extent = np.asarray(item.upper) - item.lower
            footprint = footprints[item.path]
            eligible = item.category in SURFACE_ITEMS
            if not eligible:
                evidence = self.conditional_surface_evidence(item, patch, parent)
                if evidence:
                    workspace_evidence[item.path] = evidence
                    eligible = True
                elif item.path in inherited:
                    eligible = True
            return (
                item.path != support
                and eligible
                and max(extent[:2]) <= config.max_item_xy_extent_m
                and extent[2] <= config.max_item_height_m
                and footprint.area > 1e-8
                and (contained or item.path in inherited or polygon.intersection(footprint).area / footprint.area
                     >= config.support_overlap_fraction or workspace_member(item))
            )

        bases = [
            i
            for i in self.instances
            if (i.path in inherited or abs(i.lower[2] - z) <= tolerance) and removable_item(i)
        ]
        bases.sort(
            key=lambda i: (-polygon.intersection(footprints[i.path]).area, i.path)
        )
        selected, withheld = set(), []
        for base in bases:
            # Do not remove a tray/book and leave another asset floating above
            # it. Conservative AABB support dependencies may withhold a safe
            # removal, but must never silently delete a structural dependent.
            closure, pending, blocked = {base.path}, [base], False
            while pending and not blocked:
                parent = pending.pop()
                for child in self.supported_dependents(parent):
                    if child.path in closure:
                        continue
                    if not removable_item(child, contained=self.container_dependency(parent, child), parent=parent):
                        withheld.append(
                            (base.path, "protected_or_large_supported_instance")
                        )
                        blocked = True
                        break
                    closure.add(child.path)
                    pending.append(child)
            if blocked:
                continue
            if len(selected | closure) > config.max_surface_instances:
                withheld.append((base.path, "surface_instance_budget"))
                continue
            selected |= closure

        approach = []
        approach_groups = {}
        for item in self.instances:
            extent = np.asarray(item.upper) - item.lower
            small_clutter = (
                config.clear_workspace
                and item.category in SURFACE_ITEMS
                and max(extent[:2]) <= config.max_item_xy_extent_m
                and extent[2] <= config.max_item_height_m
            )
            if (
                config.max_approach_removals > 0
                and item.path != support
                and item.path not in selected
                and (item.category in APPROACH_ITEMS or small_clutter)
                and max(extent[:2]) <= 1.3
                and extent[2] <= 1.6
                and polygon.distance(footprints[item.path])
                <= config.approach_distance_m
            ):
                if config.group_approach_dependents:
                    # Navigation removals are floor-standing roots. A chair's
                    # loose cushions travel with it; keep loaded structural
                    # furniture and the selected support intact.
                    if item.lower[2] > .15:
                        continue
                    owner=self.by_path.get(support)
                    if (owner is not None and item.lower[2]+.05 < owner.lower[2] <= item.upper[2]+tolerance
                            and footprints[item.path].intersection(footprints[support]).area
                            / max(footprints[support].area,1e-8) >= .5):
                        # E.g. the chosen patch is a separate cushion/cloth
                        # resting on this chair. Its carrier must stay too.
                        continue
                    group = {item.path}
                    blocked = False
                    for other in self.instances:
                        if other.path in selected or other.path in {item.path,support}:
                            continue
                        if not (item.lower[2]+.05 < other.lower[2] <= item.upper[2]+tolerance):
                            continue
                        overlap=footprints[item.path].intersection(footprints[other.path]).area
                        if overlap <= 1e-6:
                            continue
                        extent_other=np.asarray(other.upper)-other.lower
                        if (other.category not in SURFACE_ITEMS
                                or max(extent_other[:2]) > config.max_item_xy_extent_m
                                or extent_other[2] > config.max_item_height_m
                                or overlap/max(footprints[other.path].area,1e-8) < config.support_overlap_fraction):
                            blocked=True
                            break
                        group.add(other.path)
                    # Close stacked dependencies as well; do not leave an
                    # ornament floating above a removed cushion or small tray.
                    pending=list(group)
                    while pending and not blocked:
                        for child in self.supported_dependents(self.by_path[pending.pop()]):
                            if child.path in group or child.path in selected:continue
                            if child.path == support or child.category not in SURFACE_ITEMS:
                                blocked=True;break
                            extent_child=np.asarray(child.upper)-child.lower
                            if max(extent_child[:2]) > config.max_item_xy_extent_m or extent_child[2] > config.max_item_height_m:
                                blocked=True;break
                            group.add(child.path);pending.append(child.path)
                    if not blocked:
                        approach.append(item)
                        approach_groups[item.path]=dict(root=item.path,paths=sorted(group),rule='floor_root_with_portable_dependents')
                    continue
                # A chair bearing any other asset requires a dependency-aware
                # variant; leave it alone in this initial proposal policy.
                loaded = any(
                    other.path != item.path
                    and other.lower[2] > item.lower[2] + 0.05
                    and other.lower[2] <= item.upper[2] + tolerance
                    and footprints[item.path].intersects(footprints[other.path])
                    for other in self.instances
                    if other.category not in APPROACH_ITEMS and other.path != support
                )
                if not loaded:
                    approach.append(item)
        approach.sort(key=lambda i: (0 if config.group_approach_dependents and i.category in APPROACH_ITEMS else 1, polygon.distance(footprints[i.path]), i.path))
        return CleanupProposal(
            inventory["scene"],
            inventory["scan_fingerprint"],
            patch["patch_id"],
            support,
            tuple(self.by_path[p] for p in sorted(selected)),
            tuple(approach[: config.max_approach_candidates]),
            config,
            tuple(withheld),
            tuple(workspace_evidence[p] for p in sorted(selected) if p in workspace_evidence),
            tuple(approach_groups[i.path] for i in approach[:config.max_approach_candidates] if i.path in approach_groups),
        )
