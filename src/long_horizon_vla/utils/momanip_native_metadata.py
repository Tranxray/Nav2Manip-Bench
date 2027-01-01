"""Validate native layout lineage without USD, MuJoCo or a simulator."""

import hashlib
import json
import math

NATIVE_TASK_VERSION = "vln_pick_v1.5"
NATIVE_PICK_TASK_VERSION = "pick_v0.7"
NATIVE_TASK_VERSIONS = frozenset({NATIVE_TASK_VERSION, NATIVE_PICK_TASK_VERSION})
SUPPORT_SOURCES = frozenset({"native", "added_platform"})
_LAYOUT_FIELDS = (
    "scene",
    "scan_fingerprint",
    "source_choice",
    "target_support_id",
    "objects",
    "requested_target_count",
    "requested_background_count",
    "eligible_support_count",
    "sampling_diagnostics",
)


def native_lineage(init):
    variant = init.get("native_scene_variant") or {}
    return (
        init.get("target_support_source"),
        init.get("native_layout_id"),
        variant.get("variant_id"),
    )


def validate_native_metadata(init):
    """Check recorded proposals and identity, not physical trajectory success."""
    if init.get("task_version") not in NATIVE_TASK_VERSIONS:
        return
    source = init.get("target_support_source")
    layout = init.get("native_layout")
    if source not in SUPPORT_SOURCES or not isinstance(layout, dict):
        raise ValueError("v1.5 requires its support source and frozen native layout")
    try:
        body = {key: layout[key] for key in _LAYOUT_FIELDS}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if not (digest == layout["layout_id"] == init.get("native_layout_id")):
            raise ValueError("v1.5 native layout fingerprint mismatch")
        if (
            layout["source_choice"]["source"] != source
            or not layout["scan_fingerprint"]
        ):
            raise ValueError("v1.5 support source or scan identity mismatch")
        objects = layout["objects"]
        candidates = [obj for obj in objects if obj["role"] == "target_candidate"]
        ids = {obj["object_id"] for obj in candidates}
        if init.get("task_version") == NATIVE_PICK_TASK_VERSION:
            multi = init.get("target_assignment_retention_policy") == "min_two_targets_v1"
            count = len(candidates)
            backgrounds = [o for o in objects if o['role'] == 'scene_background']
            if (source != "native" or len(objects) != count + len(backgrounds)
                    or not (2 <= count <= 6 if multi else count == 1)
                    or len(ids) != count
                    or layout["requested_target_count"] != count
                    or init.get("target_object_id") not in ids
                    or init.get("pick_behavior_version") != "pick_v0.5.7"
                    or init.get("vln_enabled") is not False
                    or init.get("spawned_object_count") != len(objects)):
                raise ValueError("v0.7 requires a native target group, shared Pick behavior and no VLN")
            audit = init.get('native_background_sampling')
            if backgrounds or layout['requested_background_count']:
                validate_native_background(init, backgrounds, audit)
            elif audit and audit.get('placed_count'):
                raise ValueError('Native background count disagrees with layout')
            if multi and (set(init.get("target_candidate_object_ids") or []) != ids
                          or len({obj["confusion_group"] for obj in candidates}) != count
                          or init.get("shared_task_baseline_version") != "pick_v0.6.8"):
                raise ValueError("v0.7 multi-target candidates or v0.6.8 baseline mismatch")

        else:
            if len(candidates) < 2 or len(ids) != len(candidates):
                raise ValueError("v1.5 requires distinct target support candidates")
            ab_ids = set(init.get("target_candidate_object_ids") or [])
            if len(ab_ids) != 2 or not ab_ids.issubset(ids):
                raise ValueError("v1.5 A/B candidates are absent from the frozen layout")
            if init.get("target_object_id") not in ids:
                raise ValueError("v1.5 target is absent from the frozen layout")
            if len({obj["confusion_group"] for obj in candidates}) < 2:
                raise ValueError("v1.5 target support needs distinguishable classes")
        platform = (init.get("active_platform") or {}).get("prim_path")
        if any(
            obj["support_id"] != layout["target_support_id"]
            or obj["support_source"] != source
            or obj["support_instance_path"] != platform
            for obj in candidates
        ):
            raise ValueError("v1.5 candidates do not share the selected support")
        if len({obj["object_id"] for obj in objects}) != len(objects):
            raise ValueError("v1.5 layout repeats an asset instance")
        if {obj["object_id"] for obj in objects} != {
            obj["object_id"] for obj in init.get("objects", [])
        }:
            raise ValueError("v1.5 published objects differ from the frozen layout")
        for obj in objects:
            if obj["support_source"] not in SUPPORT_SOURCES:
                raise ValueError("v1.5 object has unknown support source")
            for key, size in (
                ("position", 3),
                ("center_xyz", 3),
                ("quaternion_xyzw", 4),
            ):
                values = obj[key]
                if len(values) != size or not all(math.isfinite(v) for v in values):
                    raise ValueError("v1.5 layout has an invalid pose")
            if not math.isclose(
                sum(v * v for v in obj["quaternion_xyzw"]), 1, abs_tol=1e-5
            ):
                raise ValueError("v1.5 layout quaternion is not normalized")
        variant = init.get("native_scene_variant")
        if variant is not None:
            if not isinstance(variant, dict) or not variant.get("variant_id"):
                raise ValueError("v1.5 cleanup variant is missing its identity")
            if variant.get("variant_scan_fingerprint") != layout["scan_fingerprint"]:
                raise ValueError("v1.5 cleanup variant and layout scan disagree")
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed v1.5 layout metadata: {exc}") from exc


def validate_native_background(init, backgrounds, audit):
    """Require complete replay assets and per-surface counts for dynamic props."""
    from collections import Counter
    if not isinstance(audit, dict) or audit.get('policy') != 'per_non_target_surface':
        raise ValueError('Native background sampling metadata is missing')
    rows = audit.get('surfaces') or []
    actual = Counter(o['support_id'] for o in backgrounds)
    target = (init.get('active_platform') or {}).get('prim_path')
    if (any(o['support_source'] != 'native' or o['support_instance_path'] == target for o in backgrounds)
            or len({r['support_id'] for r in rows}) != len(rows)
            or any(not 0 <= r['placed_count'] <= r['requested_count'] <= 4 for r in rows)
            or any(actual[r['support_id']] != r['placed_count'] for r in rows)
            or set(actual) - {r['support_id'] for r in rows}
            or audit.get('placed_count') != len(backgrounds)
            or sum(r['placed_count'] for r in rows) != len(backgrounds)
            or sum(r['requested_count'] for r in rows) != audit.get('requested_count')
            or sum(r['requested_count'] for r in rows) != init['native_layout']['requested_background_count']):
        raise ValueError('Native background surface counts or target exclusion disagree')
    if set(audit.get('instance_source_object_ids') or {}) != {o['object_id'] for o in backgrounds}:
        raise ValueError('Native background source asset identities disagree')
    published = {o['object_id']: o for o in init.get('objects', [])}
    if any(published[o['object_id']].get('source_object_id') != audit['instance_source_object_ids'][o['object_id']]
           for o in backgrounds):
        raise ValueError('Native background published source asset identities disagree')
    configs = audit.get('object_configs') or []
    if len(configs) != len(backgrounds) or {c['prim_path'] for c in configs} != {o['prim_path'] for o in backgrounds}:
        raise ValueError('Native background replay object configs are missing')


def read_episode_init_with_native_selection(path):
    """Keep reset poses and apply the final cleanup world chosen before execution."""
    init = None
    coverage = None
    recovery_diagnostics = {}
    final_vln_annotations = {}
    with path.open(encoding='utf-8') as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'invalid episode metric JSON at {path}:{number}') from exc
            if not isinstance(row, dict):
                continue
            if row.get('event') == 'episode_init' and init is None:
                init = row
            elif row.get('event') == 'recovery_target_selection':
                from long_horizon_vla.utils.momanip_recovery_diagnostics import target_recovery_diagnostics
                recovery_diagnostics = target_recovery_diagnostics(row.get('diagnostics') or {})
            elif row.get('event') == 'vln_planned_annotations':
                from long_horizon_vla.utils.momanip_vln_annotations import vln_planned_annotations
                final_vln_annotations = vln_planned_annotations(row.get('annotations') or {})
            elif row.get('event') == 'native_cleanup_selected':
                if init is None or init.get('task_version') != NATIVE_PICK_TASK_VERSION:
                    raise ValueError('Native cleanup selection requires a native Pick episode_init')
                if row.get('target_object_id') != init.get('target_object_id'):
                    raise ValueError('Native cleanup selection changes the instruction target')
                selected = row['native_layout']
                original = init['native_layout']
                for key in _LAYOUT_FIELDS:
                    if key != 'scan_fingerprint' and selected[key] != original[key]:
                        raise ValueError(f'Native cleanup selection changes frozen layout: {key}')
                init.update({key: row[key] for key in (
                    'native_layout', 'native_layout_id', 'native_scene_variant', 'native_cleanup_selection',
                )})
                validate_native_metadata(init)
            elif row.get('event') == 'round_grasp_yaw_coverage':
                coverage = row.get('round_grasp_yaw_coverage')
    if init is not None and init.get('intervention_type') == 'target_object_switch':
        init.update(recovery_diagnostics)
    if init is not None and init.get('episode_variant', 'clean') == 'clean':
        init.update(final_vln_annotations)
    if init is not None and coverage is not None:
        init['round_grasp_yaw_coverage'] = coverage
    return init
