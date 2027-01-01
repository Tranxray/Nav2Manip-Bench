"""Validate recorded model arrays and contact policies without a live simulator."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any
import numpy as np

MODEL_FIELDS = (
    "geom_contype", "geom_conaffinity", "geom_friction", "geom_solref", "geom_solimp",
    "body_gravcomp", "dof_damping", "actuator_gainprm", "actuator_biasprm",
    # Resets move fixed bodies and the robot base link through the model.
    "body_pos", "body_quat",
)

MODEL_IDENTITY_SCHEMA = "momanip_compiled_model_identity_v1"
MODEL_IDENTITY_DIMENSIONS = ("nq", "nv", "na", "nu", "nbody", "ngeom", "njnt", "nmocap",
                             "ncam", "nsensor", "nsensordata", "ntendon", "neq", "nuserdata")
MODEL_IDENTITY_NAMES = {"body": "nbody", "geom": "ngeom", "joint": "njnt",
                        "actuator": "nu", "camera": "ncam", "sensor": "nsensor",
                        "tendon": "ntendon", "equality": "neq"}
MODEL_IDENTITY_ARRAYS = (
    "body_parentid", "body_rootid", "body_weldid", "body_mocapid", "body_jntadr", "body_jntnum",
    "body_dofadr", "body_dofnum", "body_mass", "body_inertia", "body_ipos", "body_iquat",
    "geom_bodyid", "geom_type", "geom_dataid", "geom_size", "geom_pos", "geom_quat",
    "geom_margin", "geom_gap", "geom_condim", "geom_priority", "geom_solmix",
    "jnt_type", "jnt_bodyid", "jnt_qposadr", "jnt_dofadr", "jnt_pos", "jnt_axis", "jnt_limited", "jnt_range",
    "dof_bodyid", "dof_jntid", "dof_parentid", "dof_armature", "dof_frictionloss",
    "actuator_trntype", "actuator_trnid", "actuator_actadr", "actuator_actnum",
    "cam_bodyid", "cam_fovy", "eq_type", "eq_obj1id", "eq_obj2id", "eq_objtype", "eq_data", "eq_active0",
    "tendon_adr", "tendon_num", "sensor_type", "sensor_objtype", "sensor_objid",
    "sensor_reftype", "sensor_refid", "sensor_dim", "sensor_adr", *MODEL_FIELDS,
)


def _identity_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def validate_model_identity(value: dict[str, Any]) -> None:
    if not isinstance(value, dict) or value.get("schema") != MODEL_IDENTITY_SCHEMA:
        raise ValueError("missing or unsupported compiled model identity")
    if set(value) != {"schema", "engine", "dimensions", "names", "arrays", "mocaps", "options", "sha256"}:
        raise ValueError("incomplete compiled model identity envelope")
    if (set(value.get("dimensions", {})) != set(MODEL_IDENTITY_DIMENSIONS)
            or set(value.get("names", {})) != set(MODEL_IDENTITY_NAMES)
            or set(value.get("arrays", {})) != set(MODEL_IDENTITY_ARRAYS)):
        raise ValueError("incomplete compiled model identity")
    if _identity_sha({k: v for k, v in value.items() if k != "sha256"}) != value.get("sha256"):
        raise ValueError("compiled model identity hash mismatch")
    if any(type(size) is not int or size < 0 for size in value["dimensions"].values()):
        raise ValueError("invalid compiled model identity dimensions")
    for kind, count in MODEL_IDENTITY_NAMES.items():
        size = value["dimensions"][count]
        if type(size) is not int or size < 0 or len(value["names"][kind]) != size:
            raise ValueError("compiled model identity name/dimension mismatch")


def _identity_topology(value):
    return {**{k: v for k, v in value.items() if k not in ("arrays", "sha256")},
            "arrays": {k: v for k, v in value["arrays"].items() if k not in MODEL_FIELDS}}


POOL_PARAMETER_FIELDS = ("geom_contype", "geom_conaffinity", "body_gravcomp",
                         "geom_priority", "geom_friction", "geom_solref", "geom_solimp")


def target_contact_policy():
    from long_horizon_vla.runtime import contact_params as contact
    return {"schema": "momanip_target_contact_policy_v1",
            "source_sha256": hashlib.sha256(Path(contact.__file__).read_bytes()).hexdigest(),
            "values": {"geom_contype": contact.TARGET_CONTACT_CONTYPE,
                       "geom_conaffinity": contact.TARGET_CONTACT_CONAFFINITY,
                       "geom_priority": contact.TARGET_CONTACT_PRIORITY,
                       "geom_friction": contact.TARGET_CONTACT_FRICTION.tolist(),
                       "geom_solref": contact.TARGET_CONTACT_SOLREF.tolist(),
                       "geom_solimp": contact.TARGET_CONTACT_SOLIMP.tolist()}}


def _contact_geom_ids(identity, prim):
    # Exact original contact manager selection, checked against root ownership
    # below; no new substring-based ownership exception.
    owners = identity["arrays"]["geom_bodyid"]["values"]
    return [i for i, name in enumerate(identity["names"]["geom"])
            if prim in (name or "") or prim in (identity["names"]["body"][owners[i]] or "")]


def _parameter_record(value, *, values=False):
    array = np.asarray(value)
    if array.dtype.kind not in "iufb" or not np.isfinite(array).all():
        raise ValueError("nonfinite or unsupported model parameter")
    result = {"shape": list(array.shape), "dtype": array.dtype.str, "sha256": sha256_array(array)}
    if values or array.dtype.kind in "iub":
        result["values"] = array.tolist()
    return result


def _baseline_parameters(baseline):
    if not isinstance(baseline, dict) or baseline.get("schema") != "momanip_compiler_baseline_v1":
        raise ValueError("missing compiler baseline stage")
    validate_model_identity(baseline.get("identity"))
    records = baseline.get("parameters")
    if not isinstance(records, dict) or set(records) != set(POOL_PARAMETER_FIELDS):
        raise ValueError("incomplete compiler baseline parameters")
    result = {}
    for key, record in records.items():
        array = np.asarray(record["values"], dtype=np.dtype(record["dtype"]))
        if _parameter_record(array, values=True) != record:
            raise ValueError("compiler baseline parameter hash/type/shape differs")
        if _parameter_record(array) != baseline["identity"]["arrays"][key]:
            raise ValueError("compiler baseline parameters disagree with identity")
        result[key] = array
    return result


def _pool_domains(identity, roots):
    """Derive ownership from the independently verified body/geom graph."""
    parents = identity["arrays"]["body_parentid"]["values"]
    owners = np.asarray(identity["arrays"]["geom_bodyid"]["values"])
    if not isinstance(roots, list):
        raise ValueError("missing candidate pool root catalogue")
    result, used_bodies = {}, set()
    for row in roots:
        prim, root = row["prim_path"], row["root_body_id"]
        if (not isinstance(prim, str) or not prim or prim in result or type(root) is not int
                or not 0 < root < len(parents) or identity["names"]["body"][root] != row["root_body_name"]):
            raise ValueError("candidate root name/index identity differs")
        bodies = {root}
        while True:
            added = {i for i, p in enumerate(parents) if i and p in bodies} - bodies
            if not added:
                break
            bodies.update(added)
        if bodies & used_bodies:
            raise ValueError("candidate pool roots overlap")
        used_bodies.update(bodies)
        result[prim] = (sorted(bodies), np.flatnonzero(np.isin(owners, sorted(bodies))).tolist())
    return result


def _contact_selection(identity, roots, catalogue):
    """Check the original substring selector against independent owner domains.

    A logical prim can be a prefix of another configured object's prim. The
    original contact manager then selects BOTH objects; ownership itself stays
    disjoint. Derive the expected affected roots from their names, and require
    exact agreement with the original per-body/per-geom selector.
    """
    domains = _pool_domains(identity, roots)
    if (not isinstance(catalogue, list) or catalogue != sorted(set(catalogue))
            or not set(catalogue) <= set(domains)):
        raise ValueError("contact catalogue is outside independent root ownership")
    root_by_prim = {r["prim_path"]: r for r in roots}
    selections = []
    for prim in catalogue:
        owners = [p for p in sorted(domains)
                  if prim in root_by_prim[p]["root_body_name"]]
        expected = sorted({g for p in owners for g in domains[p][1]})
        actual = _contact_geom_ids(identity, prim)
        if not domains[prim][1] or prim not in owners or not actual or actual != expected:
            raise ValueError(f"contact selection differs from independent geom ownership: "
                             f"prim={prim!r} selected={actual!r} expected={expected!r} "
                             f"owner_roots={owners!r}")
        selections.append({"prim_path": prim, "geom_ids": expected,
                           "owners": [{"prim_path": p,
                                       "root_body_id": root_by_prim[p]["root_body_id"],
                                       "geom_ids": domains[p][1]} for p in owners]})
    return {"schema": "momanip_contact_selection_v1", "selections": selections}


CONTACT_CACHE_FIELDS = {"geom_contype": "contype", "geom_conaffinity": "conaffinity",
                        "geom_priority": "priority", "geom_friction": "friction",
                        "geom_solref": "solref", "geom_solimp": "solimp"}
_CAPTURE_CONTACT_CACHE = object()


def _validated_contact_cache(capture, cache):
    stages = capture["stages"]
    if (not isinstance(cache, dict) or cache.get("schema") != "momanip_contact_cache_source_v1"
            or cache.get("compiler_identity_sha256") != stages["compiler_baseline"]["identity"]["sha256"]
            or cache.get("policy_source_sha256") != stages["target_contact_policy"]["source_sha256"]
            or not isinstance(cache.get("entries"), list)):
        raise ValueError("contact cache lacks its source/compiler stage")
    selection = _contact_selection(capture["identity"], stages["pool_roots"],
                                   stages["contact_candidate_prim_paths"])
    ids = {r["prim_path"]: r["geom_ids"] for r in selection["selections"]}
    baseline = _baseline_parameters(stages["compiler_baseline"])
    policy = stages["target_contact_policy"]["values"]
    seen, result = set(), []
    for row in cache["entries"]:
        prim = row["prim_path"]
        if (prim in seen or prim not in ids or row["geom_ids"] != ids[prim]
                or any(type(i) is not int for i in row["geom_ids"])
                or set(row["parameters"]) != set(CONTACT_CACHE_FIELDS)):
            raise ValueError("contact cache target/indices/field inventory differs")
        seen.add(prim)
        geoms, values = row["geom_ids"], {}
        for key, record in row["parameters"].items():
            array = np.asarray(record["values"], dtype=np.dtype(record["dtype"]))
            reference = baseline[key][geoms]
            if (array.shape != reference.shape or array.dtype != reference.dtype
                    or _parameter_record(array, values=True) != record):
                raise ValueError("contact cache parameter hash/type/shape differs")
            values[key] = array
        # Defaults may have been saved after an overlapping earlier target.
        # Each complete contact tuple is either compiler material or the exact
        # source policy. Pool activation can independently set the masks to 0.
        physical = ("geom_priority", "geom_friction", "geom_solref", "geom_solimp")
        for index, geom in enumerate(geoms):
            default = all(np.array_equal(values[k][index], baseline[k][geom]) for k in physical)
            hardened = all(np.array_equal(values[k][index], np.asarray(policy[k], dtype=values[k].dtype))
                           for k in physical)
            masks = [values[k][index] for k in ("geom_contype", "geom_conaffinity")]
            allowed_masks = [[baseline[k][geom] for k in ("geom_contype", "geom_conaffinity")],
                             [0, 0], [policy[k] for k in ("geom_contype", "geom_conaffinity")]]
            if not (default or hardened) or not any(np.array_equal(masks, v) for v in allowed_masks):
                raise ValueError("contact cache values lack compiler/pool/policy provenance")
        result.append((geoms, values))
    return result


def _identity_with_owned_pool(capture, active, contacts, *, contact_cache=_CAPTURE_CONTACT_CACHE):
    stages = capture["stages"]
    expected = copy.deepcopy(capture["identity"])
    baseline = _baseline_parameters(stages["compiler_baseline"])
    domains = _pool_domains(expected, stages["pool_roots"])
    if not isinstance(active, list) or active != sorted(set(active)) or not set(active) <= set(domains):
        raise ValueError("invalid dataset ownership active catalogue")
    # Start from captured values: everything outside the pool stays strict.
    arrays = {}
    for key in POOL_PARAMETER_FIELDS:
        record = expected["arrays"][key]
        record = stages["captured_pool_parameters"][key]
        arrays[key] = np.asarray(record["values"], dtype=np.dtype(record["dtype"])).copy()
    for prim, (bodies, geoms) in domains.items():
        enabled = prim in active
        for key in ("geom_contype", "geom_conaffinity"):
            arrays[key][geoms] = baseline[key][geoms] if enabled else 0
        arrays["body_gravcomp"][bodies] = baseline["body_gravcomp"][bodies] if enabled else 1.0
    if stages["target_contact_policy"] != target_contact_policy():
        raise ValueError("target contact policy/source differs")
    catalogue = stages["contact_candidate_prim_paths"]
    if (catalogue != sorted(set(catalogue)) or not set(catalogue) <= set(domains)
            or contacts != sorted(set(contacts)) or not set(contacts) <= set(catalogue)
            or not set(contacts) <= set(active)):
        raise ValueError("contact target catalogue differs")
    selection = _contact_selection(expected, stages["pool_roots"], catalogue)
    if "contact_selection" in stages and selection != stages["contact_selection"]:
        raise ValueError("recorded contact selection differs from independent owners")
    selected = {r["prim_path"]: r["geom_ids"] for r in selection["selections"]}
    # The original manager restores all visited snapshots in insertion order,
    # including masks, then hardens the current targets. A snapshot can contain
    # parameters hardened by an overlapping earlier target. Compiler values
    # describe only the untouched fields, not every visited cache entry.
    for prim in catalogue:
        geoms = selected[prim]
        for key in ("geom_priority", "geom_friction", "geom_solref", "geom_solimp"):
            arrays[key][geoms] = baseline[key][geoms]
    cache = stages.get("contact_cache") if contact_cache is _CAPTURE_CONTACT_CACHE else contact_cache
    if "contact_cache" in stages and cache is None:
        raise ValueError("declared contact cache stage lacks its source input")
    if cache is not None:
        for geoms, values in _validated_contact_cache(capture, cache):
            for key, value in values.items():
                arrays[key][geoms] = value
    for prim in contacts:
        geoms = selected[prim]
        for key, value in stages["target_contact_policy"]["values"].items():
            arrays[key][geoms] = value
    for key, array in arrays.items():
        expected["arrays"][key] = _parameter_record(array)
    expected["sha256"] = _identity_sha({k: v for k, v in expected.items() if k != "sha256"})
    return expected


def validate_capture_parameters(capture, model_state):
    """File integrity of the CAPTURE stage, not an instruction to alter live masks."""
    validate_model_identity(capture["identity"])
    if not isinstance(model_state, dict) or set(model_state) != set(MODEL_FIELDS):
        raise ValueError("captured parameter inventory differs")
    for name, value in model_state.items():
        if _parameter_record(value) != capture["identity"]["arrays"][name]:
            raise ValueError(f"saved parameter differs from capture identity: {name}")


def validate_capture_stages(capture, *, ownership=True):
    if capture.get("schema") != "momanip_model_capture_v2":
        raise ValueError("capture lacks explicit model identity stages")
    stages = capture.get("stages")
    if (not isinstance(stages, dict) or stages.get("schema") != "momanip_model_stages_v1"
            or stages.get("status") != "recorded"):
        raise ValueError("missing or unavailable model identity stages")
    fresh, baseline = stages["fresh_reset"], stages["compiler_baseline"]
    _baseline_parameters(fresh)
    _baseline_parameters(baseline)
    baseline_source = (capture["lifecycle"]["events"][-1].get("compiled_baseline")
                       if capture["profile"] == "registry_rebuild_v1" else fresh)
    if baseline_source != baseline:
        raise ValueError("compiler baseline lacks its recorded lifecycle boundary")
    # Contact priority is a parameter changed by the original target manager,
    # despite not being part of legacy MODEL_FIELDS. Compare it to the exact
    # producer-side policy, never discard it from the independent static gate.
    expected_static = copy.deepcopy(baseline["identity"])
    priority = _baseline_parameters(baseline)["geom_priority"].copy()
    if stages["target_contact_policy"] != target_contact_policy():
        raise ValueError("target contact policy/source differs")
    catalogue = stages["contact_candidate_prim_paths"]
    contact_paths = stages["capture_contact_prim_paths"]
    if (catalogue != sorted(set(catalogue)) or contact_paths != sorted(set(contact_paths))
            or not set(contact_paths) <= set(catalogue)):
        raise ValueError("capture contact catalogue differs")
    selection = _contact_selection(expected_static, stages["pool_roots"], catalogue)
    if "contact_selection" in stages and selection != stages["contact_selection"]:
        raise ValueError("recorded contact selection differs from independent owners")
    selected = {r["prim_path"]: r["geom_ids"] for r in selection["selections"]}
    if "contact_cache" in stages:
        for geoms, values in _validated_contact_cache(capture, stages["contact_cache"]):
            priority[geoms] = values["geom_priority"]
    for prim in stages["capture_contact_prim_paths"]:
        geoms = selected[prim]
        priority[geoms] = stages["target_contact_policy"]["values"]["geom_priority"]
    expected_static["arrays"]["geom_priority"] = _parameter_record(priority)
    if _identity_topology(expected_static) != _identity_topology(capture["identity"]):
        raise ValueError("compiler baseline topology differs from settled capture")
    cleanup = stages["cleanup_initial_identity"]
    if cleanup is not None:
        validate_model_identity(cleanup)
        # Cleanup is created after placement may have changed fixed body_pos.
        # All other fields remain independently bound to the fresh source.
        a, b = copy.deepcopy(fresh["identity"]), copy.deepcopy(cleanup)
        for value in (a, b):
            value.pop("sha256")
            value["arrays"].pop("body_pos")
        if a != b or cleanup != capture["lifecycle"]["initial_identity"]:
            raise ValueError("cleanup initial stage differs beyond declared body_pos transition")
    if stages["settled_capture_identity_sha256"] != capture["identity"]["sha256"]:
        raise ValueError("settled capture stage identity differs")
    for key, record in stages["captured_pool_parameters"].items():
        if key not in POOL_PARAMETER_FIELDS:
            raise ValueError("unknown captured pool parameter")
        array = np.asarray(record["values"], dtype=np.dtype(record["dtype"]))
        if (_parameter_record(array, values=True) != record
                or _parameter_record(array) != capture["identity"]["arrays"][key]):
            raise ValueError("captured pool parameters disagree with settled identity")
    if set(stages["captured_pool_parameters"]) != set(POOL_PARAMETER_FIELDS):
        raise ValueError("missing captured pool parameter")
    domains = _pool_domains(capture["identity"], stages["pool_roots"])
    if not set(catalogue) <= set(domains):
        raise ValueError("contact catalogue is outside independent root ownership")
    if _contact_selection(capture["identity"], stages["pool_roots"], catalogue) != selection:
        raise ValueError("capture contact selection differs from compiler owner domains")
    if ownership:
        owned = stages["dataset_ownership"]
        if not isinstance(owned, dict) or owned.get("schema") != "momanip_dataset_pool_ownership_v1":
            raise ValueError("missing dataset ownership stage")
        entities = owned["entity_prim_paths"]
        if (entities != sorted(set(entities))
                or owned["active_prim_paths"] != sorted(set(entities) & set(domains))
                or owned["contact_prim_paths"] != contact_paths):
            raise ValueError("dataset ownership catalogue/roles differ from captured source")
        expected = _identity_with_owned_pool(capture, owned["active_prim_paths"], owned["contact_prim_paths"])
        if expected != owned["expected_identity"]:
            raise ValueError("dataset ownership expectation differs from original rule")
    return stages


def validate_capture_model_profile(capture) -> None:
    if not isinstance(capture, dict) or capture.get("schema") not in (
            "momanip_model_capture_v1", "momanip_model_capture_v2"):
        raise ValueError("missing or unsupported model capture profile")
    validate_model_identity(capture.get("identity"))
    lifecycle = capture.get("lifecycle") or {}
    events = lifecycle.get("events")
    if lifecycle.get("schema") != "momanip_model_lifecycle_v1" or not isinstance(events, list):
        raise ValueError("model capture lacks recorded lifecycle")
    kind = capture.get("profile")
    if kind == "observed_current_v1":
        if events:
            raise ValueError("observed-current profile has rebuild events")
    elif kind == "registry_rebuild_v1":
        if not events:
            raise ValueError("registry rebuild profile lacks observed lifecycle")
        validate_model_identity(lifecycle.get("initial_identity"))
        sequence = ["remove_object", "registry_rebuild", "add_object", "reset_reload_world"]
        if any(e.get("operation") != "scene_registry_rebuild_v1" or e.get("sequence") != sequence
               or not isinstance(e.get("scene_prim_path"), str) or not e["scene_prim_path"] for e in events):
            raise ValueError("invalid captured registry rebuild sequence")
    else:
        raise ValueError("unknown capture model profile")
    if capture["schema"] == "momanip_model_capture_v2":
        stages = capture.get("stages")
        if not isinstance(stages, dict) or stages.get("schema") != "momanip_model_stages_v1":
            raise ValueError("missing model stage envelope")
        if stages.get("status") == "recorded":
            validate_capture_stages(capture, ownership=False)
        elif stages.get("status") != "unavailable" or not isinstance(stages.get("reason"), str):
            raise ValueError("unsupported model stage status")


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
