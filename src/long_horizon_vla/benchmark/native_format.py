"""File binding for a trusted precompiled Nav2Manip-Bench scene."""
FORMAT = "nav2manip_mjb_v2"
STATE_INPUTS = ("problem.json", "initial_state.npz", "initial_context.json", "initial_snapshot.h5")
CERT_INPUTS = ("certificate/certify.json", "certificate/benchmark.json")
INPUTS = STATE_INPUTS + CERT_INPUTS
FILES = ("model.mjb", "clearance.npy")
SURFACE = ("prim_path", "surface_local_center_xy", "surface_local_half_extents_xy",
           "surface_local_z", "surface_z")


def support_surface(task):
    if task.task_info["target_placement_mode"] == "floor":
        return None
    spec = task._active_platform_spec
    return {key: getattr(spec, key) for key in SURFACE}


def bind_surface(task_info, surface):
    if task_info["target_placement_mode"] == "floor":
        if surface is not None:
            raise ValueError("Unexpected platform for a floor pick")
        return task_info
    active = task_info["active_platform"]
    if not surface or set(surface) != set(SURFACE) or surface["prim_path"] != active["prim_path"]:
        raise ValueError("Missing or mismatched platform support surface")
    return {**task_info, "active_platform": {**active, **surface}}
