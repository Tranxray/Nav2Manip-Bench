"""Bind new model evaluations to the released asset bundle before task imports.

No simulator imports belong here: task defaults read asset environment variables
at import time. Dataset construction must record the same identity in ep_meta.

The G1 profile reads the compact bundle directly. The legacy profile builds
a runtime view using the archived robot layout.

No postponed annotations: tools load this file by path, outside sys.modules,
where dataclasses cannot resolve string annotations.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

REGISTRY = "config/asset_pools/registry_20261003.json"
REGISTRY_SHA256 = "dc1aaf8661117ce2964c1fc98570f19559d4f3c7eb8251cc7ebef04750124093"
PROJECT = Path(__file__).resolve().parents[3]
DEFAULT_BUNDLE = PROJECT / "storage/legacy-assets"

G1_DIRECTORY = "robots/galbot_g1-v2_3_0-A-A25_ee-ge101in-ge101in"
# The archived asset layout requires an explicit camera configuration.
LEGACY_CAMERA = (
    PROJECT / "src/long_horizon_vla/config/golf_sensors.json",
    "82a2b1ac473caeeb1f882d8c2feac138cfefb91980e7956f32c918b271995d22",
)


@dataclass(frozen=True)
class EvalRobotProfile:
    name: str
    default_bundle: Path
    registry: str
    registry_sha256: str
    # "asset_view": runtime view of a full bundle; "compact": direct package reads.
    layout: str
    urdf: str
    # Default rest target; the only one accepted unless historical ones are listed.
    eef_rest_target_profile: str
    historical_eef_rest_target_profiles: tuple[str, ...] = ()
    # Robot files outside the registry, pinned to the collection release.
    robot_files: tuple[tuple[str, str], ...] = ()
    # Shell variable naming this package's mount.
    bundle_env: str = "MOMANIP_ASSET_BUNDLE"
    # Registries of other sealed packages with this robot's files; a sealed
    # package is accepted with one of these or the release registry, never
    # with an unlisted one.
    released_registries: tuple[str, ...] = ()


ROBOT_PROFILES = {
    "legacy": EvalRobotProfile(
        name="legacy",
        default_bundle=DEFAULT_BUNDLE,
        registry=REGISTRY,
        registry_sha256=REGISTRY_SHA256,
        layout="asset_view",
        urdf="storage/sn_assets/long_horizon_local/galbot_one_golf/urdf/galbot_one_golf.urdf",
        eef_rest_target_profile="v149_compact",
        historical_eef_rest_target_profiles=("legacy", "v125"),
    ),
    "g1_v230_a25": EvalRobotProfile(
        name="g1_v230_a25",
        default_bundle=PROJECT / "storage/g1-assets",
        registry="config/registry.json",
        registry_sha256="f3fea1da90c9f0be2d58564d8f17dbe1ffadbe6381b18714736dfb4802609c81",
        layout="compact",
        urdf=f"{G1_DIRECTORY}/urdf/galbot_g1.urdf",
        # G1's base_link -> right TCP chain reproduces the same compact-reset
        # FK position; tests/test_eef_rest.py checks both URDFs.
        eef_rest_target_profile="v149_compact",
        bundle_env="MOMANIP_ASSET_BUNDLE_ROOT",
        # Other registry snapshots bound to the same robot files.
        released_registries=("5a995b59718ccf5e7a6bbdb3cc8494497f9016d3523ddec6ef6d58bde498bd2a",),
        robot_files=(
            (f"{G1_DIRECTORY}/mjcf/momanip_planar_no_wheel_contacts.xml",
             "7133a7110fb938db2ab5a960ce65bb8a602b3a460e4c630c28a9436b1e86ec87"),
            (f"{G1_DIRECTORY}/urdf/galbot_g1.urdf",
             "6cd4e93baf40ca0c173b3af6662eea954b2616d75e4258a6489af7621a42baf0"),
            (f"{G1_DIRECTORY}/urdf/galbot_g1_legacy_guided_sphere.urdf",
             "7f8eac51e928cd20b41ad70aa215ca88d259cdb8b0e4d6c5b727632968e6e8bc"),
            (f"{G1_DIRECTORY}/usd/galbot_g1.usda",
             "c62d5e41d86d28fc29b71b887e92178b7e413dc458af1b4b10f535c4d3387056"),
            (f"{G1_DIRECTORY}/cameras/g1_sensors_real_aligned_20261023_v149_output.json",
             "ca4b7d72b7f5021b5a07e1e3cedb4dd69bce2197d7addf8e2426f80fb8b252fa"),
        ),
    ),
}


def robot_profile(name: str) -> EvalRobotProfile:
    try:
        return ROBOT_PROFILES[name]
    except KeyError:
        raise ValueError(
            f"Unknown evaluation robot profile {name!r}; expected one of {sorted(ROBOT_PROFILES)}"
        ) from None


def resolve_eef_rest_target_profile(robot: str, requested: str | None) -> str:
    profile = robot_profile(robot)
    if requested is None:
        return profile.eef_rest_target_profile
    allowed = (profile.eef_rest_target_profile, *profile.historical_eef_rest_target_profiles)
    if requested not in allowed:
        raise ValueError(
            f"EEF rest target {requested!r} is not defined for robot profile {robot}; "
            f"use one of {list(allowed)}"
        )
    return requested


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def checked_path(root: Path, record: dict) -> Path:
    path = (root / record["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Asset path escapes bundle: {path}")
    if digest(path) != record["sha256"]:
        raise ValueError(f"Asset hash mismatch: {path}")
    return path


def _unsealed_binding(bundle: Path, profile: EvalRobotProfile) -> bool:
    """A compact package still being built, read under the development opt-in."""
    from long_horizon_vla.common.asset_bundle import unsealed_allowed

    return (
        profile.layout == "compact"
        and (bundle / "BUILD_IN_PROGRESS").exists()
        and unsealed_allowed()
    )


def registry_pin(bundle: Path, profile: EvalRobotProfile) -> str:
    """The registry hash evaluation requires: the profile's release pin.

    A package still being built has no release; a development binding pins the
    registry it reads now. Sealed packages use the release pin, or the
    profile's other released registry the package carries, or are a subset of
    such a package (``subset_registry``).
    """
    bundle = bundle.resolve()
    if _unsealed_binding(bundle, profile):
        return digest(bundle / profile.registry)
    if profile.name == "legacy":
        return REGISTRY_SHA256
    registry = bundle / profile.registry
    sealed = (bundle / "manifest.json").is_file() and not (bundle / "BUILD_IN_PROGRESS").exists()
    if profile.released_registries and sealed and registry.is_file():
        actual = digest(registry)
        if actual in profile.released_registries:
            return actual
    if sealed and registry.is_file():
        subset = subset_registry(bundle, profile)
        if subset is not None:
            return subset
    return profile.registry_sha256


# scripts/benchmark_asset_subset.py
SUBSET_FORMAT = "momanip_benchmark_asset_subset_v1"


def subset_registry(bundle: Path, profile: EvalRobotProfile) -> str | None:
    """The registry of a subset cut from a sealed released package, or None.

    The subset tool rewrites config/registry.json to its problems' rows and
    records the source registry in manifest.json. The subset is accepted when
    the source was sealed with the profile's release pin or a listed released
    registry, and the manifest records the registry the subset carries. Every
    bound file is still checked against its problem's per-file binding
    (benchmark/binding.py), which does not rely on the registry.
    """
    try:
        manifest = json.loads((bundle / "manifest.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict) or manifest.get("format") != SUBSET_FORMAT:
        return None
    source = manifest.get("source")
    if not isinstance(source, dict) or source.get("sealed") is not True:
        return None
    if source.get("registry_sha256") not in {profile.registry_sha256, *profile.released_registries}:
        return None
    actual = digest(bundle / profile.registry)
    return actual if manifest.get("registry_sha256") == actual else None


def read_bundle(bundle: Path, profile: EvalRobotProfile | None = None) -> dict:
    profile = profile or ROBOT_PROFILES["legacy"]
    bundle = bundle.resolve()
    if (bundle / "BUILD_IN_PROGRESS").exists() and not _unsealed_binding(bundle, profile):
        raise ValueError("Asset bundle is not sealed")
    expected = registry_pin(bundle, profile)
    registry = bundle / profile.registry
    if not registry.is_file() or digest(registry) != expected:
        raise ValueError(
            f"Evaluation requires the released asset registry of robot profile {profile.name}"
        )
    if profile.layout == "compact":
        # Same package contract as direct-read collection.
        from long_horizon_vla.common.asset_bundle import AssetBundle
        AssetBundle(bundle)
    return json.loads(registry.read_text())


def validate_episodes(
    metadata: list[dict],
    registry: dict,
    *,
    scene: str,
    object_split: str,
    platform_split: str,
) -> dict:
    """Require explicit asset provenance; old test sets cannot silently fall back."""
    if not metadata:
        raise ValueError("At least one dataset episode is required")
    if object_split not in ("train", "eval") or platform_split not in ("train", "eval"):
        raise ValueError("Invalid asset split")
    scenes = [
        s for s in registry["scenes"] if s["family"] == "astra" and s["id"] == scene
    ]
    if len(scenes) != 1:
        raise ValueError(f"Scene not in released registry: {scene}")
    objects = {row["id"]: row for row in registry["objects"]}
    # Platform pool specs provide the prim mapping; registry IDs provide provenance.
    for meta in metadata:
        expected = dict(
            registry_sha256=REGISTRY_SHA256,
            scene_key=f"astra/{scene}",
            object_split=object_split,
            platform_split=platform_split,
        )
        if meta.get("evaluation_assets") != expected:
            raise ValueError(
                "Missing or mismatched evaluation_assets; rebuild the new test set"
            )
        for obj in meta["episode_init"]["objects"]:
            row = objects.get(obj["object_id"])
            if row is None or row["split"] != object_split:
                raise ValueError(f"Object outside requested pool: {obj['object_id']}")
    return scenes[0]


def _recorded_relative(value, bundle: Path, roots=()) -> str | None:
    """Package-relative form of a recorded absolute path, independent of the mount.

    ``roots`` are exact recorded locations of the same package, such as the
    node-local copy made by production asset staging.
    """
    path = Path(str(value or ""))
    for root in roots:
        if path.is_relative_to(root):
            return path.relative_to(root).as_posix()
    parts = path.parts
    if bundle.name not in parts:
        return None
    return Path(*parts[len(parts) - parts[::-1].index(bundle.name):]).as_posix()


def validate_compact_episodes(
    metadata: list[dict],
    registry: dict,
    *,
    profile: EvalRobotProfile,
    bundle: Path,
    scene: str,
    object_split: str,
    platform_split: str,
    recorded_roots=(),
    external_n3_assets_root: Path | None = None,
) -> dict:
    """Accept only episodes recorded with this package and robot.

    A test-set builder may declare ``evaluation_assets``; it must then match.
    Otherwise identity comes from the asset paths the collection recorded, so
    data from another package or robot cannot pass by adding a field. A staged
    collection records its node-local package copy; the builder verified that
    copy's source and declares its exact root as ``recorded_asset_root``.
    """
    if not metadata:
        raise ValueError("At least one dataset episode is required")
    if object_split not in ("train", "eval") or platform_split not in ("train", "eval"):
        raise ValueError("Invalid asset split")
    scenes = [
        s for s in registry["scenes"] if s["family"] == "astra" and s["id"] == scene
    ]
    if len(scenes) != 1:
        raise ValueError(f"Scene not in released registry: {scene}")
    objects = {row["id"]: row for row in registry["objects"]}
    from long_horizon_vla.utils import momanip_n3_assets as n3
    external_entries = n3.catalog(external_n3_assets_root) if external_n3_assets_root else {}
    external_ids = n3.validate_objects(metadata, external_entries)
    declared = dict(
        registry_sha256=registry_pin(bundle, profile),
        scene_key=f"astra/{scene}",
        object_split=object_split,
        platform_split=platform_split,
        galbot_asset_profile=profile.name,
    )
    # Released episodes carry the source bundle's placeholder even when the
    # sealed subset is mounted under a new name. Match exact roots without
    # touching the original filesystem. Registry and per-file checks still apply.
    from long_horizon_vla.common.asset_bundle import RELEASE_ASSETS_ROOT

    known_roots = tuple(Path(r) for r in recorded_roots)
    authored = _authored_root(bundle)
    if authored and authored.is_absolute() and authored.name:
        known_roots += (authored, RELEASE_ASSETS_ROOT / authored.name)
    for meta in metadata:
        roots = known_roots
        if "evaluation_assets" in meta:
            identity = dict(meta["evaluation_assets"])
            staged = identity.pop("recorded_asset_root", None)
            if identity != declared:
                raise ValueError("Mismatched evaluation_assets for this robot profile")
            if staged:
                roots += (Path(staged),)
        if meta.get("scene") != scene:
            raise ValueError(f"Episode scene {meta.get('scene')!r} differs from {scene}")
        recorded = (
            meta.get("episode_extra_info", {}).get("render_config", {}).get("scene_config", {})
        )
        robots = recorded.get("robots") or []
        if len(robots) != 1 or _recorded_relative(robots[0].get("urdf_path"), bundle, roots) != profile.urdf:
            raise ValueError(f"Episode was not recorded with the {profile.name} robot of this package")
        init = meta["episode_init"]
        for obj in init["objects"]:
            row = objects.get(obj["object_id"])
            if row is None and obj["object_id"] in external_ids:
                continue
            if row is None or row["split"] != object_split:
                raise ValueError(f"Object outside requested pool: {obj['object_id']}")
            if _recorded_relative(obj.get("asset_config_path"), bundle, roots) != row["files"]["asset_config_path"]["path"]:
                raise ValueError(f"Object was not recorded from this package: {obj['object_id']}")
        for platform in [init["active_platform"], *init.get("platforms", [])]:
            if _recorded_relative(platform.get("asset_config_path"), bundle, roots) is None:
                raise ValueError(f"Platform was not recorded from this package: {platform.get('prim_path')}")
    return scenes[0]


def _leg_pd_profile(metadata: list[dict]) -> str | None:
    """The collection's leg gains are physics; replay must use the recorded ones."""
    values = {
        (m.get("episode_extra_info", {}).get("render_config", {}).get("scene_config", {})
         .get("info") or {}).get("momanip_leg_pd_profile")
        for m in metadata
    }
    if len(values) != 1:
        raise ValueError("One evaluator must use one recorded leg PD profile")
    return values.pop()


def _select_pool_assets(metadata, pools, *, object_split, platform_split, external_objects=()):
    selected_objects = {
        x["id"] for x in pools["object"]["objects"] if x["split"] == object_split
    }
    selected_platforms = [
        x for x in pools["platform"]["platforms"] if x["split"] == platform_split
    ]
    from long_horizon_vla.utils.momanip_platform_instances import pool_prim_bindings
    platform_prims = pool_prim_bindings(metadata, selected_platforms)
    used_objects, used_platforms = set(), set()
    for meta in metadata:
        init = meta["episode_init"]
        used_objects.update(x["object_id"] for x in init["objects"])
        prims = {x["prim_path"] for x in init.get("platforms", [])}
        prims.add(init["active_platform"]["prim_path"])
        if not prims <= platform_prims.keys():
            raise ValueError("Episode platforms are outside requested pool")
        used_platforms.update(platform_prims[p] for p in prims)
    used_objects -= set(external_objects)
    if not used_objects <= selected_objects:
        raise ValueError("Episode objects are outside requested pool")
    return used_objects, used_platforms, platform_prims


def _expand_link(path: Path) -> None:
    """Replace a directory symlink by a directory of links to its children."""
    target = path.resolve()
    path.unlink()
    path.mkdir()
    for child in target.iterdir():
        (path / child.name).symlink_to(child, target_is_directory=child.is_dir())


def _add_legacy_robot_cameras(storage: Path) -> Path:
    """Expose the pinned camera file where the legacy profile looks it up.

    Only links are created in the runtime view; the bundle is never written.
    """
    source, sha256 = LEGACY_CAMERA
    if digest(source) != sha256:
        raise ValueError(f"Legacy camera configuration changed: {source}")
    robot = storage / "sn_assets"
    for name in ("long_horizon_local", "galbot_one_golf"):
        if robot.is_symlink():
            _expand_link(robot)
        robot = robot / name
    if robot.is_symlink():
        _expand_link(robot)
    if (robot / "cameras").exists():
        raise ValueError(f"Legacy robot already has cameras; review the bundle: {robot}")
    (robot / "cameras").mkdir()
    camera = robot / "cameras" / source.name
    camera.symlink_to(source)
    return camera


def _drop_inherited_selection() -> None:
    # Drop inherited selection filters and source roots from the model launcher.
    for key in list(os.environ):
        if key.startswith(
            (
                "DATAGEN_OBJECT_",
                "DATAGEN_PLATFORM_",
                "MOMANIP_TASK_OVERRIDES",
                "MOMANIP_PLANNER_OVERRIDES",
            )
        ):
            os.environ.pop(key)


def _authored_root(bundle: Path) -> Path | None:
    """The root a compact package's absolute metadata paths were written under."""
    state = bundle / "bundle_paths.json"
    if not state.is_file():
        return None
    root = json.loads(state.read_text()).get("root")
    return Path(root) if root else None


def _scene_cleanup(metadata, row, *, bundle, runtime, dataset_root, scene_config,
                   navmesh, obstacles, scene_config_output):
    """Verify one cleanup variant and return the scene inputs it selects."""
    cleanup = [
        m.get("evaluation_scene_cleanup")
        or m["episode_init"].get("scene_cleanup")
        or {}
        for m in metadata
    ]
    for meta, variant in zip(metadata, cleanup, strict=True):
        recorded_scene = (
            meta.get("episode_extra_info", {})
            .get("render_config", {})
            .get("scene_config", {})
        )
        for obj in recorded_scene.get("objects", []):
            if obj.get("prim_path") != "/World/MomanipSceneVLNVerse":
                continue
            for key, reference in [
                ("usd_path", "usd"),
                ("mjcf_path", "mjcf_scene.xml"),
            ]:
                recorded = obj.get(key)
                if (
                    recorded
                    and Path(recorded).name
                    != Path(row["files"][reference]["path"]).name
                    and not variant.get("variant_id")
                ):
                    raise ValueError(
                        "Recorded scene uses a derived asset; verified evaluation_scene_cleanup is required"
                    )
    if any(c != cleanup[0] for c in cleanup):
        raise ValueError("One evaluator must use one scene cleanup variant")
    c = cleanup[0]
    if c.get("variant_id"):
        # Source paths must resolve into this bundle, not a similarly named old tree.
        if c.get("recorded_asset_root") and not c.get("package_path"):
            raise ValueError(
                "This cleanup variant references a staged node-local package copy; "
                "evaluate it from the packaged suite (tools/package_momanip_eval_suite.py)"
            )
        if c.get("package_path"):
            from .momanip_eval_cleanup import materialize
            c = materialize(
                c, dataset_root=dataset_root, bundle=bundle, runtime=runtime,
                source_mjcf=bundle / row["files"]["mjcf_scene.xml"]["path"],
                source_sha256=row["files"]["mjcf_scene.xml"]["sha256"],
            )
        else:
            manifest_path = Path(c["manifest_path"])
            if digest(manifest_path) != c["manifest_sha256"]:
                raise ValueError("Cleanup manifest changed")
            manifest = json.loads(manifest_path.read_text())
            for key in (
                "variant_id",
                "roots",
                "removed",
                "usd",
                "mjcf",
                "obstacles",
                "files",
                "navmesh",
                "freemap",
            ):
                if manifest.get(key) != c.get(key):
                    raise ValueError(f"Cleanup identity mismatch: {key}")
            sources = {Path(p).resolve(): h for p, h in manifest["sources"].items()}
            source_mjcf = (bundle / row["files"]["mjcf_scene.xml"]["path"]).resolve()
            if sources.get(source_mjcf) != row["files"]["mjcf_scene.xml"]["sha256"]:
                raise ValueError(
                    "Cleanup was not derived from the latest scene collision asset"
                )
            for p, h in sources.items():
                if not p.is_relative_to(bundle) or digest(p) != h:
                    raise ValueError(
                        f"Cleanup source outside current bundle or changed: {p}"
                    )
            for p, h in manifest["files"].items():
                if digest(Path(p)) != h:
                    raise ValueError(f"Cleanup artifact changed: {p}")
        replacements = {
            (bundle / row["files"][key]["path"]).resolve(): c[name]
            for key, name in [("usd", "usd"), ("mjcf_scene.xml", "mjcf")]
        }
    else:
        replacements = {}
    # The package's scene_config names its authored root; a copy of the package
    # (the release asset subset) must not fall back to that tree or its uncleaned scene.
    authored = _authored_root(bundle)
    # Compared as written: resolving would stat the authored tree.
    if authored is not None and os.path.abspath(authored) == os.path.abspath(bundle):
        authored = None
    if not replacements and authored is None:
        return c, scene_config, navmesh, obstacles

    def remap(value):
        if isinstance(value, str) and Path(value).is_absolute():
            path = Path(value)
            if authored is not None and path.is_relative_to(authored):
                value = str(bundle / path.relative_to(authored))
            return replacements.get(Path(value).resolve(), value)
        if isinstance(value, dict):
            return {k: remap(v) for k, v in value.items()}
        if isinstance(value, list):
            return [remap(v) for v in value]
        return value

    scene_config_output.write_text(
        json.dumps(remap(json.loads(scene_config.read_text())), indent=2) + "\n"
    )
    scene_config = scene_config_output
    if c.get("variant_id"):
        obstacles = Path(c["obstacles"])
        if c.get("navmesh"):
            navmesh = Path(c["navmesh"])
    return c, scene_config, navmesh, obstacles


def bind_assets(
    *,
    bundle: Path,
    runtime: Path,
    scene: str,
    object_split: str,
    platform_split: str,
    metadata: list[dict],
    dataset_root: Path | None = None,
    robot: str = "legacy",
    external_n3_assets_root: Path | None = None,
) -> dict:
    profile = robot_profile(robot)
    if profile.layout == "compact":
        return _bind_compact(
            profile, bundle=bundle, runtime=runtime, scene=scene,
            object_split=object_split, platform_split=platform_split,
            metadata=metadata, dataset_root=dataset_root,
            external_n3_assets_root=external_n3_assets_root,
        )
    bundle, runtime = bundle.resolve(), runtime.resolve()
    registry = read_bundle(bundle)
    row = validate_episodes(
        metadata,
        registry,
        scene=scene,
        object_split=object_split,
        platform_split=platform_split,
    )
    for record in row["files"].values():
        checked_path(bundle, record)
    config = json.loads(
        (
            PROJECT
            / "src/long_horizon_vla/config/momanip_vln_pick_v1_4_9_mpi_global.json"
        ).read_text()
    )
    descriptors = config["data_split"]["assets"]
    pools = {}
    for kind in ("object", "platform"):
        descriptor = descriptors[f"{kind}_pool"]
        path = checked_path(bundle, descriptor)
        pools[kind] = json.loads(path.read_text())
    used_objects, used_platforms, platform_prims = _select_pool_assets(
        metadata, pools, object_split=object_split, platform_split=platform_split
    )
    for kind, ids in [("objects", used_objects), ("platforms", used_platforms)]:
        for entry in registry[kind]:
            if entry["id"] in ids:
                for record in entry["files"].values():
                    checked_path(bundle, record)
    if runtime.exists():
        raise FileExistsError(f"Use a fresh asset runtime directory: {runtime}")
    subprocess.run(
        [
            sys.executable,
            str(PROJECT / "tools/assets/create_asset_view.py"),
            "--project-root",
            str(bundle),
            "--registry",
            str(bundle / REGISTRY),
            "--destination",
            str(runtime),
        ],
        check=True,
    )
    storage = runtime / "storage"
    camera = _add_legacy_robot_cameras(storage)
    _drop_inherited_selection()
    # A direct package root inherited from a G1 shell would bypass the view.
    for key in ("MOMANIP_ASSET_BUNDLE_ROOT", "MOMANIP_ASSET_BUNDLE", "MOMANIP_LEG_PD_PROFILE"):
        os.environ.pop(key, None)
    os.environ.update(
        {
            "LHVLA_ROOT": str(PROJECT / "src/long_horizon_vla"),
            "LHVLA_STORAGE_ROOT": str(storage),
            "LHVLA_ASSETS_ROOT": str(storage / "sn_assets/long_horizon_local"),
            "SYNTHNOVA_ASSETS": str(storage / "sn_assets"),
            "MOMANIP_GALBOT_ASSET_PROFILE": "legacy",
            "DATAGEN_OBJECT_SOURCE": "pickandplace",
            "DATAGEN_OBJECT_IDS": ",".join(sorted(used_objects)),
            "DATAGEN_PLATFORM_SOURCE": "all",
            "DATAGEN_PLATFORM_PRIMS": ",".join(
                sorted(p for p, i in platform_prims.items() if i in used_platforms)
            ),
            "MOMANIP_PLATFORM_POOL_JSON": json.dumps(
                {
                    **descriptors["platform_pool"],
                    "path": str(bundle / descriptors["platform_pool"]["path"]),
                    "split": platform_split,
                }
            ),
        }
    )
    scene_config = storage / "momanip_astra_scene_configs" / scene / "scene_config.json"
    c, scene_config, navmesh, obstacles = _scene_cleanup(
        metadata, row, bundle=bundle, runtime=runtime, dataset_root=dataset_root,
        scene_config=scene_config,
        navmesh=storage / "AstraNavSim-Scenes" / scene / "Mujoco/navmesh.obj",
        obstacles=storage / "AstraNavSim-Scenes" / scene / "Mujoco/scene_obstacle_aabbs.json",
        # The view's scene config is a runtime copy; rewrite it in place.
        scene_config_output=scene_config,
    )
    audit = dict(
        bundle=str(bundle),
        registry_sha256=REGISTRY_SHA256,
        scene_key=row["key"],
        object_split=object_split,
        platform_split=platform_split,
        objects=sorted(used_objects),
        platforms=sorted(used_platforms),
        scene_config=str(scene_config),
        navmesh=str(navmesh),
        obstacles=str(obstacles),
        cleanup_variant=c.get("variant_id"),
        galbot_asset_profile="legacy",
    )
    audit["runtime_files_sha256"] = {
        str(p): digest(p) for p in (scene_config, navmesh, obstacles, camera)
    }
    if c.get("variant_id") and c.get("package_path"):
        audit["runtime_files_sha256"].update(c["materialized_files"])
    if c.get("variant_id"):
        # The variant files this binding verified (materialized from the package when packaged);
        # the chassis cylinder and the render replay read these, not the recorded producer cache.
        audit["cleanup_files"] = {"usd": str(c["usd"]), "mjcf": str(c["mjcf"])}
    audit_path = runtime / "evaluation_assets.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    os.environ["MOMANIP_EVAL_ASSET_BINDING"] = str(audit_path)
    return audit


def _bind_compact(profile, *, bundle, runtime, scene, object_split, platform_split,
                  metadata, dataset_root, external_n3_assets_root=None):
    bundle, runtime = bundle.resolve(), runtime.resolve()
    from long_horizon_vla.utils import momanip_n3_assets as n3
    external_binding = n3.descriptor(external_n3_assets_root) if external_n3_assets_root else None
    entries = n3.verify_descriptor(external_binding) if external_binding else {}
    external_ids = n3.validate_objects(metadata, entries)
    registry = read_bundle(bundle, profile)
    row = validate_compact_episodes(
        metadata, registry, profile=profile, bundle=bundle, scene=scene,
        object_split=object_split, platform_split=platform_split,
        external_n3_assets_root=external_n3_assets_root,
    )
    for record in row["files"].values():
        checked_path(bundle, record)
    for path, sha256 in profile.robot_files:
        checked_path(bundle, dict(path=path, sha256=sha256))
    descriptors = registry["pools"]
    pools = {
        kind: json.loads(checked_path(bundle, descriptors[kind]).read_text())
        for kind in ("object", "platform")
    }
    used_objects, used_platforms, platform_prims = _select_pool_assets(
        metadata, pools, object_split=object_split, platform_split=platform_split, external_objects=external_ids
    )
    for kind, ids in [("objects", used_objects), ("platforms", used_platforms)]:
        missing = set(ids) - {entry["id"] for entry in registry[kind]}
        if missing:
            raise ValueError(f"Selected {kind} missing from the bundle: {sorted(missing)}")
        for entry in registry[kind]:
            if entry["id"] in ids:
                for record in entry["files"].values():
                    checked_path(bundle, record)
    leg_pd_profile = _leg_pd_profile(metadata)
    if runtime.exists():
        raise FileExistsError(f"Use a fresh asset runtime directory: {runtime}")
    # Generated caches only; package inputs are read in place.
    generated = runtime / "generated-storage"
    generated.mkdir(parents=True)
    _drop_inherited_selection()
    os.environ.pop("MOMANIP_ASSET_VIEW_ROOT", None)
    os.environ.pop("MOMANIP_LEG_PD_PROFILE", None)
    if leg_pd_profile:
        os.environ["MOMANIP_LEG_PD_PROFILE"] = leg_pd_profile
    os.environ.update(
        {
            "LHVLA_ROOT": str(PROJECT / "src/long_horizon_vla"),
            "LHVLA_STORAGE_ROOT": str(generated),
            "LHVLA_ASSETS_ROOT": str(bundle / "robots"),
            "SYNTHNOVA_ASSETS": str(bundle),
            "MOMANIP_ASSET_BUNDLE_ROOT": str(bundle),
            "MOMANIP_ASSET_BUNDLE": str(bundle),
            "MOMANIP_PRESERVE_CANONICAL_USD_PATHS": "1",
            "MOMANIP_GALBOT_ASSET_PROFILE": profile.name,
            "DATAGEN_OBJECT_SOURCE": "pickandplace",
            "DATAGEN_OBJECT_IDS": ",".join(sorted(used_objects)),
            "DATAGEN_PLATFORM_SOURCE": "all",
            "DATAGEN_PLATFORM_PRIMS": ",".join(
                sorted(p for p, i in platform_prims.items() if i in used_platforms)
            ),
            "MOMANIP_PLATFORM_POOL_JSON": json.dumps(
                {
                    **descriptors["platform"],
                    "path": str(bundle / descriptors["platform"]["path"]),
                    "split": platform_split,
                }
            ),
        }
    )
    files = row["files"]
    c, scene_config, navmesh, obstacles = _scene_cleanup(
        metadata, row, bundle=bundle, runtime=runtime, dataset_root=dataset_root,
        scene_config=bundle / files["scene_config"]["path"],
        navmesh=bundle / files["navmesh.obj"]["path"],
        obstacles=bundle / files["scene_obstacle_aabbs.json"]["path"],
        # Never write into the package; a remapped config is generated output.
        scene_config_output=runtime / "scene_config.json",
    )
    audit = dict(
        bundle=str(bundle),
        registry_sha256=registry_pin(bundle, profile),
        scene_key=f"astra/{scene}",
        object_split=object_split,
        platform_split=platform_split,
        objects=sorted(used_objects),
        platforms=sorted(used_platforms),
        scene_config=str(scene_config),
        navmesh=str(navmesh),
        obstacles=str(obstacles),
        cleanup_variant=c.get("variant_id"),
        galbot_asset_profile=profile.name,
        asset_layout=profile.layout,
        leg_pd_profile=leg_pd_profile,
        episode_provenance=(
            "declared" if all("evaluation_assets" in m for m in metadata) else "recorded_asset_paths"
        ),
        robot_files_sha256=dict(profile.robot_files),
    )
    from long_horizon_vla.utils.momanip_platform_instances import declarations
    instances = declarations(metadata)
    if instances:
        audit["f_platform_instances"] = instances
    if external_binding:
        audit["n3_external_assets_root"] = external_binding["root"]
        audit["n3_external_manifest_sha256"] = external_binding["manifest_sha256"]
        audit["external_n3"] = external_binding
        audit["n3_external_objects"] = sorted(external_ids)
    audit["runtime_files_sha256"] = {
        str(p): digest(p) for p in (scene_config, navmesh, obstacles)
    }
    if c.get("variant_id") and c.get("package_path"):
        audit["runtime_files_sha256"].update(c["materialized_files"])
    if c.get("variant_id"):
        # The variant files this binding verified (materialized from the package when packaged);
        # the chassis cylinder and the render replay read these, not the recorded producer cache.
        audit["cleanup_files"] = {"usd": str(c["usd"]), "mjcf": str(c["mjcf"])}
    audit_path = runtime / "evaluation_assets.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    os.environ["MOMANIP_EVAL_ASSET_BINDING"] = str(audit_path)
    return audit


def require_asset_binding(
    scene_config: Path, navmesh: str | Path, obstacles: str | Path
) -> dict:
    path = os.environ.get("MOMANIP_EVAL_ASSET_BINDING")
    if not path:
        raise ValueError(
            "Use tools/run_momanip_model_eval.py to bind the latest asset bundle before evaluation"
        )
    audit = json.loads(Path(path).read_text())
    profile = robot_profile(audit.get("galbot_asset_profile", "legacy"))
    bundle = Path(audit["bundle"])
    read_bundle(bundle, profile)
    if audit["registry_sha256"] != registry_pin(bundle, profile):
        raise ValueError("Runtime asset registry mismatch")
    external_root = audit.get("n3_external_assets_root")
    if external_root:
        from long_horizon_vla.utils.momanip_n3_assets import verify_descriptor
        verify_descriptor(audit["external_n3"])
    runtime = Path(path).resolve().parent
    for name, value in [
        ("scene_config", scene_config),
        ("navmesh", navmesh),
        ("obstacles", obstacles),
    ]:
        if Path(value).resolve() != Path(audit[name]).resolve():
            raise ValueError(f"Evaluation {name} differs from verified assets")
    for filename, expected in audit["runtime_files_sha256"].items():
        if digest(Path(filename)) != expected:
            raise ValueError(f"Runtime asset changed: {filename}")
    if profile.layout == "compact":
        expected_env = {
            "LHVLA_STORAGE_ROOT": runtime / "generated-storage",
            "SYNTHNOVA_ASSETS": bundle,
            "LHVLA_ASSETS_ROOT": bundle / "robots",
            "MOMANIP_ASSET_BUNDLE_ROOT": bundle,
        }
        if os.environ.get("MOMANIP_LEG_PD_PROFILE") != audit["leg_pd_profile"]:
            raise ValueError("Evaluation leg PD profile differs from the recorded collection")
    else:
        expected_env = {
            "LHVLA_STORAGE_ROOT": runtime / "storage",
            "SYNTHNOVA_ASSETS": runtime / "storage/sn_assets",
            "LHVLA_ASSETS_ROOT": runtime / "storage/sn_assets/long_horizon_local",
        }
        if os.environ.get("MOMANIP_ASSET_BUNDLE_ROOT"):
            raise ValueError("Legacy evaluation must not read a direct asset package")
    for name, expected in expected_env.items():
        if Path(os.environ.get(name, "")).resolve() != expected.resolve():
            raise ValueError(f"Evaluation asset environment mismatch: {name}")
    if os.environ.get("MOMANIP_GALBOT_ASSET_PROFILE") != profile.name:
        raise ValueError(
            f"Evaluation robot profile must be {profile.name}, matching the bound dataset"
        )
    return audit


def validate_policy_assets(metadata: dict, binding: dict) -> None:
    """The model's FK/state builder must use the same robot as the simulator."""
    profile = robot_profile(binding.get("galbot_asset_profile", "legacy"))
    expected = (Path(binding["bundle"]) / profile.urdf).resolve()
    # The server can run in another filesystem. Only read the locally bound URDF.
    supplied = metadata.get("runtime_urdf_sha256")
    if not isinstance(supplied, str) or supplied.lower() != digest(expected):
        raise ValueError(
            "Policy server robot URDF hash differs from the latest asset bundle"
        )
