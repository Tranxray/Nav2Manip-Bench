from pathlib import Path

from long_horizon_vla.common.env_utils import REPO_ROOT, get_env


def _env_path(key: str, default: Path) -> Path:
    env_value = get_env(key)
    if env_value:
        env_path = Path(env_value).expanduser()
        if not env_path.is_absolute():
            return (REPO_ROOT / env_path).resolve()
        return env_path.resolve()
    return default.resolve()


LHVLA_ROOT = _env_path("LHVLA_ROOT", REPO_ROOT / "src" / "long_horizon_vla")
STORAGE_ROOT = _env_path("LHVLA_STORAGE_ROOT", REPO_ROOT / "storage")
SNAPSHOT_ROOT = _env_path("LHVLA_SNAPSHOT_ROOT", STORAGE_ROOT / "sim" / "snapshots")
ASSETS_ROOT = _env_path(
    "LHVLA_ASSETS_ROOT",
    _env_path("MOMANIP_ASSET_BUNDLE_ROOT", _env_path("SYNTHNOVA_ASSETS", REPO_ROOT / "assets")) / "robots",
)

FOXTROT_ASSET_PATH = {
    "mjcf": (
        ASSETS_ROOT / "galbot_one_foxtrot" / "mjcf" / "galbot_one_foxtrot.xml"
    ).as_posix(),
    "usd": (
        ASSETS_ROOT / "galbot_one_foxtrot" / "usd" / "galbot_one_foxtrot.usd"
    ).as_posix(),
    # "sphere": (
    #     ASSETS_ROOT / "galbot_one_foxtrot" / "urdf" / "foxtrot_spheres.json"
    # ).as_posix(),
}

GOLF_ASSET_PATH = {
    "mjcf": (
        ASSETS_ROOT / "galbot_one_golf" / "mjcf" / "galbot_one_golf.xml"
    ).as_posix(),
    "usd": (
        ASSETS_ROOT / "galbot_one_golf" / "usd" / "galbot_one_golf.usd"
    ).as_posix(),
    "urdf": (
        ASSETS_ROOT / "galbot_one_golf" / "urdf" / "galbot_one_golf.urdf"
    ).as_posix(),
    "sphere": (
        ASSETS_ROOT / "galbot_one_golf" / "urdf" / "galbot_one_golf_sphere.urdf"
    ).as_posix(),
}

GOLF_OFFICIAL_ASSET_ROOT = (
    ASSETS_ROOT / "galbot_one_golf_official_7c06d4ddc9c9"
)

GOLF_OFFICIAL_ASSET_PATH = {
    "mjcf": (
        GOLF_OFFICIAL_ASSET_ROOT
        / "mjcf"
        / "galbot_one_golf_planar_base.xml"
    ).as_posix(),
    "usd": (
        GOLF_OFFICIAL_ASSET_ROOT / "usd" / "galbot_one_golf.usda"
    ).as_posix(),
    "urdf": (
        GOLF_OFFICIAL_ASSET_ROOT
        / "urdf"
        / "galbot_one_golf_fixed_base.urdf"
    ).as_posix(),
    "sphere": (
        GOLF_OFFICIAL_ASSET_ROOT
        / "urdf"
        / "galbot_one_golf_fixed_base_sphere.urdf"
    ).as_posix(),
}

BASKET_ASSET_PATH = {
    "mjcf": (ASSETS_ROOT / "lanzi" / "model" / "mjcf" / "lanzi.xml").as_posix(),
    "usd": (ASSETS_ROOT / "lanzi" / "model" / "usd" / "lanzi.usd").as_posix(),
}

BOX_ASSET_PATH = {
    "mjcf": (ASSETS_ROOT / "prim_mesh" / "box.xml").as_posix(),
    # "usd":(
    #     Path()
    #     .joinpath(PhysicsSimulator.get_synthnova_assets_directory())
    #     .joinpath("long_horizon_local")
    #     .joinpath("galbot_one_foxtrot")
    #     .joinpath("usd")
    #     .joinpath("galbot_one_foxtrot.usd")
    #     .as_posix()
    # )
}

if __name__ == "__main__":
    module_globals = globals()
    for name, value in list(module_globals.items()):  # snapshot
        if name.lower().endswith(("_path", "_root")):
            print(f"{name}: {value}")
