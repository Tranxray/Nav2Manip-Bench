"""Explicit F context instances of persistent pool assets; absent declarations are a no-op."""
from __future__ import annotations

from dataclasses import replace
import copy
import hashlib
import json
import os
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5


FORMAT = "F_repeated_platform_instances_v1"


def declarations(metadata):
    values = []
    for meta in metadata:
        init = meta["episode_init"]
        descriptor = init.get("f_platform_instances")
        if descriptor is None:
            values.append([])
            continue
        if descriptor.get("format") != FORMAT or descriptor.get("enabled") is not True:
            raise ValueError("F instances require an explicit supported declaration")
        rows = descriptor.get("instances", [])
        if not 1 <= len(rows) <= 4:
            raise ValueError("F context instance budget is 1..4")
        prims = [row["prim_path"] for row in rows]
        if len(set(prims)) != len(prims) or any(not row["instance_id"].startswith("F-") for row in rows):
            raise ValueError("unique F context instance identities required")
        platforms = {row["prim_path"]: row for row in init["platforms"]}
        for row in rows:
            if row["prim_path"] not in platforms or platforms[row["prim_path"]].get("role") != "context":
                raise ValueError("only explicitly declared context furniture may be instanced")
            if any(obj.get("support_platform_prim_path") == row["prim_path"] for obj in init["objects"]):
                raise ValueError("occupied platform instancing is not enabled")
        values.append(rows)
    if values and any(rows != values[0] for rows in values):
        raise ValueError("one evaluator requires one F instance declaration")
    return values[0] if values else []


def pool_prim_bindings(metadata, selected_platforms):
    bindings = {row["spec"]["prim_path"]: row["id"] for row in selected_platforms}
    by_id = {row["id"]: row for row in selected_platforms}
    for row in declarations(metadata):
        source = by_id.get(row["source_asset_id"])
        if source is None or source["spec"].get("scene_existing"):
            raise ValueError("F instance source must be a movable asset in the requested split")
        if row["source_prim_path"] != source["spec"]["prim_path"]:
            raise ValueError("F instance source identity differs")
        if row["prim_path"] == row["source_prim_path"]:
            raise ValueError("F context instance needs a distinct prim")
        bindings[row["prim_path"]] = row["source_asset_id"]
    return bindings


def recorded_file(value):
    """The file a recorded config path names: release placeholders resolve against the mounted package.

    A packaged problem records ``/momanip-release/assets/<package>/...``, while
    the platform spec it is compared with names the mounted package, so the two agree only after the
    same rebase the evaluator applies to recorded metadata.  Without a configured package the path is
    taken as written.
    """
    from long_horizon_vla.common.asset_bundle import configured_bundle

    bundle = configured_bundle()
    return Path(bundle.rebase_path(str(value)) if bundle is not None else str(value))


def apply_platform_instances(specs, metadata):
    """Reuse actual geometry/config paths with an independent instance UUID."""
    result = list(specs)
    source_by_prim = {spec.prim_path: spec for spec in specs}
    for row in declarations(metadata):
        source = source_by_prim.get(row["source_prim_path"])
        if source is None or source.scene_existing:
            raise ValueError("F source platform spec is unavailable")
        config = Path(source.asset_config_path)
        if hashlib.sha256(config.read_bytes()).hexdigest() != row["source_asset_config_sha256"]:
            raise ValueError("F source asset config differs")
        for meta in metadata:
            platform = next(p for p in meta["episode_init"]["platforms"] if p["prim_path"] == row["prim_path"])
            recorded = recorded_file(platform["asset_config_path"])
            if (recorded.resolve() != config.resolve()
                    or hashlib.sha256(recorded.read_bytes()).hexdigest() != row["source_asset_config_sha256"]
                    or platform["platform_id"] != row["instance_id"]):
                raise ValueError("F instance metadata differs from its imported source")
        instance = replace(source, prim_path=row["prim_path"], platform_id=row["instance_id"],
                           scene_uuid=str(uuid5(NAMESPACE_URL, row["instance_id"] + row["prim_path"])))
        result = [spec for spec in result if spec.prim_path != row["prim_path"]]
        result.append(instance)
    return result


def instance_platform_specs(specs, metadata, *, source_specs=(), episode_prims=None):
    """Apply declarations to a pool that was already narrowed to the episode's own prims.

    The current evaluator applies instances while the pool still holds every row of the
    split, then narrows the result to the episode's prims.  An older builder narrows
    first, which drops the row of a pool source the episode does not own; such a source
    is supplied separately from the split's pool and dropped again with the rest.
    """
    rows = declarations(metadata)
    if not rows:
        return None
    sources = {row["source_prim_path"] for row in rows} - {spec.prim_path for spec in specs}
    extra = [spec for spec in source_specs if spec.prim_path in sources]
    applied = apply_platform_instances([*specs, *extra], metadata)
    if episode_prims is not None:
        wanted = set(episode_prims)
        applied = [spec for spec in applied if spec.prim_path in wanted]
    return applied


def install_frozen_compatibility():
    """Apply the same F opt-in functions to older immutable evaluator dependencies.

    This changes no files. The F launcher must freeze/hash this module and record
    its overlay separately from the H/core commit. Current evaluators call the
    functions directly and need no compatibility wrapping.
    """
    from long_horizon_vla.utils import momanip_eval_assets as assets
    from long_horizon_vla.app.eval import momanip_pick_v0_eval_app as app
    original_select = assets._select_pool_assets
    if "pool_prim_bindings" not in original_select.__code__.co_names and not getattr(original_select, "_f_instances", False):
        def select(metadata, pools, *, object_split, platform_split, external_objects=()):
            rows = declarations(metadata)
            if not rows:
                return original_select(metadata, pools, object_split=object_split, platform_split=platform_split,
                                       external_objects=external_objects)
            selected = [p for p in pools["platform"]["platforms"] if p["split"] == platform_split]
            mapping = pool_prim_bindings(metadata, selected)
            # Validate the ordinary assets through the original implementation.
            plain = copy.deepcopy(metadata)
            instanced = {row["prim_path"] for row in rows}
            for meta in plain:
                meta["episode_init"]["platforms"] = [p for p in meta["episode_init"]["platforms"] if p["prim_path"] not in instanced]
                meta["episode_init"].pop("f_platform_instances", None)
            objects, used, _ = original_select(plain, pools, object_split=object_split, platform_split=platform_split,
                                               external_objects=external_objects)
            used.update(row["source_asset_id"] for row in rows)
            return objects, used, mapping
        select._f_instances = True
        assets._select_pool_assets = select
    original_build = app._build_task_config
    if "apply_platform_instances" not in original_build.__code__.co_names and not getattr(original_build, "_f_instances", False):
        def build(args, dataset_episodes):
            config = original_build(args, dataset_episodes)
            metadata = [{"episode_init": episode.episode_init} for episode in (dataset_episodes or [])]
            if declarations(metadata):
                from long_horizon_vla.app.eval.momanip_dataset_episode import dataset_asset_selection
                from long_horizon_vla.common.path import STORAGE_ROOT
                from long_horizon_vla.utils.momanip_asset_pools import load_platform_specs
                pool = json.loads(os.environ["MOMANIP_PLATFORM_POOL_JSON"])
                pool_specs = load_platform_specs(pool, project_root=Path(__file__).resolve().parents[4],
                                                 storage_root=STORAGE_ROOT)
                config.platform_specs = instance_platform_specs(
                    config.platform_specs, metadata, source_specs=pool_specs,
                    episode_prims=dataset_asset_selection(dataset_episodes or [])[1])
                config.furniture_surfaces = [spec.to_surface() for spec in config.platform_specs]
            return config
        build._f_instances = True
        app._build_task_config = build
    original_compact = assets._bind_compact
    if "declarations" not in original_compact.__code__.co_names and not getattr(original_compact, "_f_instances", False):
        def bind(*args, **kwargs):
            audit = original_compact(*args, **kwargs)
            rows = declarations(kwargs["metadata"])
            if rows:
                audit["f_platform_instances"] = rows
                Path(os.environ["MOMANIP_EVAL_ASSET_BINDING"]).write_text(json.dumps(audit, indent=2) + "\n")
            return audit
        bind._f_instances = True
        assets._bind_compact = bind
