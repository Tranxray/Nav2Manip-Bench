"""Optional rigid triangle BVHs for native scenery, without mesh convexification.

All vertices are fixed to the world body. Separate static flex bodies would
collide with each other in MuJoCo; sharing world suppresses those contacts just
as welded static geoms do. Original USD ownership remains in each flex name.
"""

from types import MethodType
import weakref

import mujoco
import numpy as np

_SUFFIX = "/native_rigid_surface"


def add_rigid_triangle_colliders(spec, triangles, owners):
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    if len(owners) != len(triangles) or not np.isfinite(triangles).all():
        raise ValueError("Invalid native triangle geometry or ownership")
    # Repeated full-length Unicode paths can occupy gigabytes for a large
    # triangle mesh. Store one path per owner and a compact ID per triangle.
    owner_ids = {}
    labels = np.fromiter(
        (owner_ids.setdefault(str(owner), len(owner_ids)) for owner in owners),
        dtype=np.int32, count=len(owners),
    )
    valid = (
        np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        )
        >= 1e-10
    )
    ownership = {}
    present = set(labels[valid])
    for owner in sorted(owner_ids):
        label = owner_ids[owner]
        if label not in present:
            continue
        points = triangles[valid & (labels == label)].reshape(-1, 3)
        vertices, elements = np.unique(points, axis=0, return_inverse=True)
        name = str(owner) + _SUFFIX
        flex = spec.add_flex(name=name, dim=2, radius=0.001)
        flex.vertbody = ["world"]
        flex.vert = vertices.ravel().tolist()
        flex.elem = elements.tolist()
        flex.selfcollide = mujoco.mjtFlexSelf.mjFLEXSELF_NONE
        flex.internal = False
        # Only moving geom conaffinity can accept native contacts. Static geoms
        # are normalized after compilation, with exact pairwise mask checks.
        flex.contype, flex.conaffinity = 1, 0
        flex.condim = 4
        flex.friction = [0.6, 0.005, 0.0001]
        flex.solref = [0.004, 1.0]
        flex.solimp = [0.99, 0.999, 0.001, 0.5, 2]
        ownership[name] = str(owner)
    return ownership


def normalize_static_collision_masks(model):
    """Suppress flex/static contacts while proving dynamic mask equivalence.

    MuJoCo's rigid flex/static geom filtering compares direct bodies rather
    than their welded ancestor. A floor in a named static body would otherwise
    collide with the world-fixed native floor. This preserves the robot's
    asymmetric 0/1 masks too; reject any future schema that this transform cannot
    preserve instead of silently dropping or adding robot/object collisions.
    """
    moving_bodies = (model.body_jntnum > 0) | (model.body_mocapid >= 0)
    for body in range(1, model.nbody):
        moving_bodies[body] |= moving_bodies[model.body_parentid[body]]
    static_bodies = ~moving_bodies
    static = static_bodies[model.geom_bodyid]
    dynamic_masks = np.unique(
        np.column_stack((model.geom_contype[~static], model.geom_conaffinity[~static])),
        axis=0,
    )
    for contype, conaffinity in dynamic_masks:
        if bool((contype | conaffinity) & 1) != bool(conaffinity & 1):
            raise ValueError("Native rigid flex requires compatible moving geom masks")
        old = (
            (model.geom_contype[static] & conaffinity)
            | (model.geom_conaffinity[static] & contype)
        ) != 0
        new = (model.geom_contype[static] & conaffinity) != 0
        if not np.array_equal(old, new):
            raise ValueError(
                "Static collision mask normalization would change a dynamic pair"
            )
    model.geom_conaffinity[static] = 0


def install_native_contact_adapter(simulator):
    """Resolve flex contacts in this v1.5 simulator only, across model reloads.

    The simulator's geom-only implementation indexes geom_bodyid[-1] for a flex.
    Repair that participant before any QC consumes the contact. Forces, positions,
    normal, distance, and all ordinary geom participants remain unchanged.
    """
    if getattr(simulator, "_native_contact_adapter_installed", False):
        return
    original = simulator.get_contacts
    cached_model = None
    participants = {}

    def get_contacts(self, *, include_force=False):
        nonlocal cached_model
        with self.lock:
            if self.model is None or self.data is None:
                return original(include_force=include_force)
            model = self.model._model
            if cached_model is None or cached_model() is not model:
                # Cache identity without keeping the old compiled world alive
                # through a reload. Participant names contain no model views.
                cached_model = weakref.ref(model)
                participants.clear()
            if not model.nflex:
                return original(include_force=include_force)
            contacts = original(include_force=include_force)
            for result, contact in zip(contacts, self.data._data.contact, strict=True):
                for side in (1, 2):
                    if int(contact.geom[side - 1]) >= 0:
                        continue
                    fid = int(contact.flex[side - 1])
                    if fid < 0:
                        raise ValueError("Native contact has neither geom nor flex")
                    if fid not in participants:
                        name = (
                            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, fid)
                            or ""
                        )
                        start = int(model.flex_vertadr[fid])
                        stop = start + int(model.flex_vertnum[fid])
                        if (
                            not name.endswith(_SUFFIX)
                            or not model.flex_rigid[fid]
                            or np.any(model.flex_vertbodyid[start:stop] != 0)
                        ):
                            raise ValueError(
                                "Unsupported non-native or moving flex contact"
                            )
                        participants[fid] = name
                    name = participants[fid]
                    setattr(result, f"geom{side}_name", name)
                    setattr(result, f"body{side}_id", 0)
                    setattr(result, f"direct_body{side}_name", model.body(0).name)
                    setattr(result, f"body{side}_name", name[: -len(_SUFFIX)])
                    setattr(
                        result, f"body{side}_name_resolution", "native_rigid_flex_owner"
                    )
            return contacts

    simulator.get_contacts = MethodType(get_contacts, simulator)
    simulator._native_contact_adapter_installed = True
