from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from heapq import heappop, heappush
from pathlib import Path
from typing import Any, Sequence

import cv2
import mujoco
import numpy as np

from long_horizon_vla.runtime.clearance import ClearanceGrid


_ASTRA_NEIGHBORS_8 = (
    (-1, -1, math.sqrt(2.0)),
    (-1, 0, 1.0),
    (-1, 1, math.sqrt(2.0)),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (1, -1, math.sqrt(2.0)),
    (1, 0, 1.0),
    (1, 1, math.sqrt(2.0)),
)


def _astra_inflate_free_mask(
    free_mask: np.ndarray,
    *,
    radius_m: float,
    scale: float,
) -> np.ndarray:
    """AstraNavSim's disk inflation, including blocked map boundaries."""
    radius_cells = int(math.ceil(float(radius_m) / float(scale)))
    if radius_cells <= 0:
        return np.asarray(free_mask, dtype=bool).copy()
    blocked = np.logical_not(free_mask)
    inflated = blocked.copy()
    padded = np.pad(blocked, radius_cells, mode="constant", constant_values=True)
    for drow in range(-radius_cells, radius_cells + 1):
        for dcol in range(-radius_cells, radius_cells + 1):
            if math.hypot(drow, dcol) * float(scale) > float(radius_m):
                continue
            row_start = radius_cells + drow
            col_start = radius_cells + dcol
            inflated |= padded[
                row_start : row_start + blocked.shape[0],
                col_start : col_start + blocked.shape[1],
            ]
    return np.logical_not(inflated)


def _astra_clearance_distance_m(
    free_mask: np.ndarray,
    *,
    scale: float,
) -> np.ndarray:
    """AstraNavSim's 8-neighbour Dijkstra clearance field."""
    height, width = free_mask.shape
    distance = np.full((height, width), np.inf, dtype=np.float64)
    heap: list[tuple[float, int, int]] = []
    blocked_rows, blocked_cols = np.nonzero(np.logical_not(free_mask))
    for row, col in zip(blocked_rows.tolist(), blocked_cols.tolist(), strict=True):
        distance[row, col] = 0.0
        heappush(heap, (0.0, int(row), int(col)))
    while heap:
        current, row, col = heappop(heap)
        if current > distance[row, col]:
            continue
        for drow, dcol, neighbor_cost in _ASTRA_NEIGHBORS_8:
            next_row, next_col = row + drow, col + dcol
            if not (0 <= next_row < height and 0 <= next_col < width):
                continue
            candidate = current + float(neighbor_cost) * float(scale)
            if candidate < distance[next_row, next_col]:
                distance[next_row, next_col] = candidate
                heappush(heap, (candidate, next_row, next_col))
    return distance


def _bresenham_cells(
    start: tuple[int, int],
    end: tuple[int, int],
) -> list[tuple[int, int]]:
    row0, col0 = int(start[0]), int(start[1])
    row1, col1 = int(end[0]), int(end[1])
    cells: list[tuple[int, int]] = []
    dcol = abs(col1 - col0)
    drow = -abs(row1 - row0)
    step_col = 1 if col0 < col1 else -1
    step_row = 1 if row0 < row1 else -1
    error = dcol + drow
    while True:
        cells.append((row0, col0))
        if row0 == row1 and col0 == col1:
            return cells
        doubled = 2 * error
        if doubled >= drow:
            error += drow
            col0 += step_col
        if doubled <= dcol:
            error += dcol
            row0 += step_row


def _category(name: str | None) -> str:
    value = str(name or "unknown")
    for prefix in ("collision_", "visual_", "col_"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    parts = value.split("_")
    for index, part in enumerate(parts):
        if len(part) == 4 and part.isdigit():
            return "_".join(parts[:index]) or value
    return value


def _prism_min_distance(footprints, query, z) -> float:
    """Smallest signed distance from ``query`` to XY footprint prisms with vertical gaps ``z``."""
    import shapely

    xy = np.asarray(shapely.distance(footprints, query), dtype=float)
    inside = shapely.contains(footprints, query)
    if np.any(inside):
        xy[inside] = -shapely.distance(shapely.boundary(footprints[inside]), query)
    distances = np.hypot(np.maximum(xy, 0), np.maximum(z, 0)) + np.minimum(np.maximum(xy, z), 0)
    return float(np.min(distances))


class MujocoTraversabilityGrid(ClearanceGrid):
    """Astra freemap planning grid with a MuJoCo projection validation layer.

    A sibling ``SceneMeta/freemap.npy`` constrains global occupancy together
    with the source collision geometry. Scenes without one fall
    back to projected MuJoCo collision meshes. The exact MuJoCo projection is
    retained for swept-envelope validation, and a per-episode platform OBB is
    evaluated analytically on top of both layers.
    """

    def __init__(
        self,
        *,
        source_mjcf: Path,
        resolution: float = 0.05,
        collision_z_min: float = 0.05,
        collision_z_max: float = 1.65,
        padding: float = 0.10,
        exact_dynamic_clearance: bool = False,
    ) -> None:
        self.source_mjcf = Path(source_mjcf)
        self.resolution = max(float(resolution), 0.01)
        self.collision_z_min = float(collision_z_min)
        self.collision_z_max = float(collision_z_max)
        self.padding = max(float(padding), 0.0)
        self.exact_dynamic_clearance = bool(exact_dynamic_clearance)
        if os.environ.get("MOMANIP_TRAVERSABILITY_RELEASE_XML_BEFORE_COMPILE", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            # The next load replaces the compiler's last XML anyway. Release it
            # first so its mesh/spec allocation does not overlap the new load.
            # Existing compiled models are still valid and remain caller-owned.
            from long_horizon_vla.compat.mujoco_compiler_memory import release_last_xml_and_trim_heap

            release_last_xml_and_trim_heap()
        self._model = mujoco.MjModel.from_xml_path(self.source_mjcf.as_posix())
        if os.environ.get("MOMANIP_TRAVERSABILITY_RELEASE_MUJOCO_XML", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            # This grid uses the compiled model for projection and ray queries;
            # it never exports the compiler's retained XML specification.
            from long_horizon_vla.compat.mujoco_compiler_memory import release_last_xml

            release_last_xml()
        self._data = mujoco.MjData(self._model)
        mujoco.mj_forward(self._model, self._data)
        self.last_path_metrics: dict[str, Any] = {}
        self.last_se2_path_yaw: list[float] | None = None
        self._dynamic_obb: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._dynamic_obbs: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.navigation_source = "mujoco_projection"
        self.source_freemap_path: Path | None = None
        self.mujoco_navigation_collision_source = "source_mesh_projection"
        self._load_or_build_shared_grid()

    def _shared_grid_cache_key(self) -> str:
        source_stat = self.source_mjcf.stat()
        freemap_path = self.source_mjcf.parent.parent / "SceneMeta" / "freemap.npy"
        freemap_stat = freemap_path.stat() if freemap_path.is_file() else None
        manifest_path = self.source_mjcf.parent / "conversion_manifest.json"
        manifest_stat = manifest_path.stat() if manifest_path.is_file() else None
        payload = {
            "schema": 3,
            "source_mjcf": self.source_mjcf.resolve().as_posix(),
            "source_size": source_stat.st_size,
            "source_mtime_ns": source_stat.st_mtime_ns,
            "freemap_size": freemap_stat.st_size if freemap_stat else None,
            "freemap_mtime_ns": freemap_stat.st_mtime_ns if freemap_stat else None,
            "conversion_manifest_mtime_ns": manifest_stat.st_mtime_ns if manifest_stat else None,
            "resolution": self.resolution,
            "collision_z_min": self.collision_z_min,
            "collision_z_max": self.collision_z_max,
            "padding": self.padding,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _load_or_build_shared_grid(self) -> None:
        """Share immutable raster fields through file-backed mmap pages.

        The two datagen lanes are independent processes, so a normal module
        cache duplicates every NumPy array.  ``np.load(..., mmap_mode='r')``
        lets Linux back both lanes with the same page-cache pages.  The MuJoCo
        model remains per process because ``mj_ray`` mutates/reads ``MjData``.
        """
        cache_root_value = os.environ.get("MOMANIP_STATIC_CACHE_ROOT", "").strip()
        if not cache_root_value:
            self._build_grid()
            return
        entry = (
            Path(cache_root_value).expanduser()
            / "traversability"
            / self._shared_grid_cache_key()
        )
        entry.mkdir(parents=True, exist_ok=True)
        lock_path = entry / ".build.lock"
        with lock_path.open("a", encoding="utf-8") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            manifest_path = entry / "manifest.json"
            array_names = (
                "world_min_xy",
                "world_max_xy",
                "floor_mask",
                "obstacle_mask",
                "navigation_free_mask",
                "mujoco_static_clearance",
                "static_clearance",
                "freemap_obstacle_min_xy",
                "freemap_obstacle_max_xy",
            )
            if manifest_path.is_file() and all(
                (entry / f"{name}.npy").is_file() for name in array_names
            ):
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self._world_min_xy = np.load(
                    entry / "world_min_xy.npy", mmap_mode="r", allow_pickle=False
                )
                self._world_max_xy = np.load(
                    entry / "world_max_xy.npy", mmap_mode="r", allow_pickle=False
                )
                self._floor_mask = np.load(
                    entry / "floor_mask.npy", mmap_mode="r", allow_pickle=False
                )
                self._obstacle_mask = np.load(
                    entry / "obstacle_mask.npy", mmap_mode="r", allow_pickle=False
                )
                self._navigation_free_mask = np.load(
                    entry / "navigation_free_mask.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                self._mujoco_static_clearance = np.load(
                    entry / "mujoco_static_clearance.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                self._static_clearance = np.load(
                    entry / "static_clearance.npy", mmap_mode="r", allow_pickle=False
                )
                self._freemap_obstacle_min_xy = np.load(
                    entry / "freemap_obstacle_min_xy.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                self._freemap_obstacle_max_xy = np.load(
                    entry / "freemap_obstacle_max_xy.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                self._nx = int(manifest["nx"])
                self._ny = int(manifest["ny"])
                self.navigation_source = str(manifest["navigation_source"])
                source_freemap = manifest.get("source_freemap_path")
                self.source_freemap_path = (
                    Path(source_freemap) if source_freemap else None
                )
                self.mujoco_navigation_collision_source = str(
                    manifest["mujoco_navigation_collision_source"]
                )
                return

            self._build_grid()
            arrays = {
                "world_min_xy": self._world_min_xy,
                "world_max_xy": self._world_max_xy,
                "floor_mask": self._floor_mask,
                "obstacle_mask": self._obstacle_mask,
                "navigation_free_mask": self._navigation_free_mask,
                "mujoco_static_clearance": self._mujoco_static_clearance,
                "static_clearance": self._static_clearance,
                "freemap_obstacle_min_xy": self._freemap_obstacle_min_xy,
                "freemap_obstacle_max_xy": self._freemap_obstacle_max_xy,
            }
            for name, array in arrays.items():
                temporary_path = entry / f".{name}.{os.getpid()}.npy"
                np.save(temporary_path, np.asarray(array), allow_pickle=False)
                temporary_path.replace(entry / f"{name}.npy")
            manifest = {
                "schema": 2,
                "nx": self._nx,
                "ny": self._ny,
                "navigation_source": self.navigation_source,
                "source_freemap_path": (
                    self.source_freemap_path.as_posix()
                    if self.source_freemap_path is not None
                    else None
                ),
                "mujoco_navigation_collision_source": (
                    self.mujoco_navigation_collision_source
                ),
            }
            temporary_manifest = entry / f".manifest.{os.getpid()}.json"
            temporary_manifest.write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8"
            )
            temporary_manifest.replace(manifest_path)
            # Remap the just-built arrays too.  This drops the private ndarray
            # allocations and gives the first lane the same shared backing as
            # lanes that hit the cache later.
            for name in array_names:
                attribute_name = f"_{name}"
                setattr(
                    self,
                    attribute_name,
                    np.load(
                        entry / f"{name}.npy",
                        mmap_mode="r",
                        allow_pickle=False,
                    ),
                )

    @staticmethod
    def source_mjcf_from_scene_config(scene_config_path: Path | str) -> Path:
        import json

        path = Path(scene_config_path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        for item in payload.get("objects", []):
            mjcf_path = item.get("mjcf_path")
            if mjcf_path and (
                item.get("name") == "MomanipSceneVLNVerse"
                or item.get("semantic_label") == "vlnverse_scene"
            ):
                return Path(mjcf_path)
        for item in payload.get("objects", []):
            mjcf_path = item.get("mjcf_path")
            if mjcf_path:
                return Path(mjcf_path)
        raise ValueError(f"scene config has no MJCF scene object: {path}")

    def set_dynamic_obb(
        self,
        obstacle: tuple[Sequence[float], Sequence[Sequence[float]], Sequence[float]]
        | None,
    ) -> None:
        self.set_dynamic_obbs([] if obstacle is None else [obstacle])

    def set_dynamic_obbs(
        self, obstacles: Sequence[tuple], *,
        height_intervals: Sequence[tuple[float, float] | None] | None = None,
    ) -> None:
        """Replace all episode furniture obstacles in every navigation backend."""
        heights = [None] * len(obstacles) if height_intervals is None else list(height_intervals)
        if len(heights) != len(obstacles):
            raise ValueError("Dynamic obstacle heights must match obstacles")
        for height in heights:
            if height is not None and (
                len(height) != 2 or not np.all(np.isfinite(height)) or height[0] >= height[1]
            ):
                raise ValueError("Invalid dynamic obstacle height interval")
        normalized = []
        for center, axes, half in obstacles:
            center = np.asarray(center, dtype=float)[:2].copy()
            axes = np.asarray(axes, dtype=float).reshape(2, 2).copy()
            half = np.asarray(half, dtype=float)[:2].copy()
            norms = np.linalg.norm(axes, axis=0)
            if (not np.all(np.isfinite(center)) or not np.all(np.isfinite(axes))
                    or not np.all(np.isfinite(half)) or np.any(norms <= 1e-8)
                    or np.any(half <= 0)):
                raise ValueError("Invalid dynamic navigation OBB")
            axes /= norms
            normalized.append((center, axes, half))
        self._dynamic_obbs = normalized
        self._dynamic_height_intervals = heights
        # Preserve the legacy single-obstacle inspection attribute.
        self._dynamic_obb = normalized[0] if normalized else None

    @property
    def world_min_xy(self) -> np.ndarray:
        return self._world_min_xy.copy()

    @property
    def world_max_xy(self) -> np.ndarray:
        return self._world_max_xy.copy()

    def _mesh_world_geometry(self, geom_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Return exact mesh or box surfaces in world coordinates."""
        model = self._model
        if int(model.geom_type[geom_id]) == int(mujoco.mjtGeom.mjGEOM_BOX):
            # Repair colliders are native MuJoCo boxes. Use the same surface
            # for raster navigation, continuous projection and arm prisms;
            # ignoring them or expanding a rotated box to an AABB is incorrect.
            vertices = np.array([
                [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
            ], dtype=float) * np.asarray(model.geom_size[geom_id], dtype=float)
            faces = np.array([
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
            ], dtype=int)
            rotation = np.asarray(self._data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
            position = np.asarray(self._data.geom_xpos[geom_id], dtype=float)
            return vertices @ rotation.T + position, faces
        if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            return None
        mesh_id = int(model.geom_dataid[geom_id])
        if mesh_id < 0:
            return None
        vert_adr = int(model.mesh_vertadr[mesh_id])
        vert_num = int(model.mesh_vertnum[mesh_id])
        face_adr = int(model.mesh_faceadr[mesh_id])
        face_num = int(model.mesh_facenum[mesh_id])
        vertices = np.asarray(
            model.mesh_vert[vert_adr : vert_adr + vert_num], dtype=float
        )
        rotation = np.asarray(self._data.geom_xmat[geom_id], dtype=float).reshape(3, 3)
        position = np.asarray(self._data.geom_xpos[geom_id], dtype=float)
        vertices_world = vertices @ rotation.T + position
        faces = np.asarray(
            model.mesh_face[face_adr : face_adr + face_num], dtype=int
        )
        return vertices_world, faces

    def _points_to_pixels(self, points_xy: np.ndarray) -> np.ndarray:
        points = np.asarray(points_xy, dtype=float)
        pixels = np.empty_like(points, dtype=float)
        pixels[:, 0] = (points[:, 0] - self._world_min_xy[0]) / self.resolution
        pixels[:, 1] = (self._world_max_xy[1] - points[:, 1]) / self.resolution
        return np.rint(pixels).astype(np.int32)

    def _fill_mesh(
        self,
        mask: np.ndarray,
        vertices: np.ndarray,
        faces: np.ndarray,
    ) -> None:
        for face in faces:
            polygon = self._points_to_pixels(vertices[face, :2])
            cv2.fillConvexPoly(mask, polygon, 255, lineType=cv2.LINE_8)

    def _freemap_free_mask(self) -> np.ndarray | None:
        """Sample a sibling Astra/VLNVerse freemap onto this grid, if present."""

        freemap_path = self.source_mjcf.parent.parent / "SceneMeta" / "freemap.npy"
        if not freemap_path.is_file():
            return None
        freemap = np.asarray(np.load(freemap_path), dtype=float)
        if freemap.ndim != 2 or min(freemap.shape) < 3:
            raise ValueError(f"invalid freemap shape {freemap.shape}: {freemap_path}")
        x_centers = freemap[0, 1:]
        y_centers = freemap[1:, 0]
        values = freemap[1:, 1:]
        x_step = float(x_centers[1] - x_centers[0])
        y_step = float(y_centers[1] - y_centers[0])
        if abs(x_step) <= 1e-9 or abs(y_step) <= 1e-9:
            raise ValueError(f"invalid freemap coordinates: {freemap_path}")

        world_x = self._world_min_xy[0] + np.arange(self._nx) * self.resolution
        world_y = self._world_max_xy[1] - np.arange(self._ny) * self.resolution
        source_columns = np.rint((world_x - x_centers[0]) / x_step).astype(int)
        source_rows = np.rint((world_y - y_centers[0]) / y_step).astype(int)
        valid_columns = (source_columns >= 0) & (source_columns < x_centers.size)
        valid_rows = (source_rows >= 0) & (source_rows < y_centers.size)
        sampled = np.zeros((self._ny, self._nx), dtype=bool)
        valid = valid_rows[:, None] & valid_columns[None, :]
        clipped_rows = np.clip(source_rows, 0, y_centers.size - 1)
        clipped_columns = np.clip(source_columns, 0, x_centers.size - 1)
        candidate = values[np.ix_(clipped_rows, clipped_columns)] == 1
        sampled[valid] = candidate[valid]
        self.source_freemap_path = freemap_path
        return sampled

    def _build_grid(self) -> None:
        floor_meshes: list[tuple[np.ndarray, np.ndarray]] = []
        obstacle_meshes: list[tuple[np.ndarray, np.ndarray]] = []
        freemap_obstacle_bounds: list[tuple[np.ndarray, np.ndarray]] = []
        has_source_obstacles = False
        for geom_id in range(int(self._model.ngeom)):
            geometry = self._mesh_world_geometry(geom_id)
            if geometry is None:
                continue
            vertices, faces = geometry
            name = mujoco.mj_id2name(
                self._model,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_id,
            )
            category = _category(name)
            if category == "floor":
                floor_meshes.append((vertices, faces))
                continue
            if int(self._model.geom_contype[geom_id]) == 0:
                continue
            z_min = float(np.min(vertices[:, 2]))
            z_max = float(np.max(vertices[:, 2]))
            if z_max < self.collision_z_min or z_min > self.collision_z_max:
                continue
            obstacle_meshes.append((vertices, faces))
            if category != "freemap_obstacle":
                has_source_obstacles = True
            if category == "freemap_obstacle":
                freemap_obstacle_bounds.append(
                    (vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0))
                )
        if not floor_meshes:
            raise RuntimeError(f"no floor collision meshes in {self.source_mjcf}")

        floor_points = np.concatenate([vertices[:, :2] for vertices, _ in floor_meshes])
        self._world_min_xy = floor_points.min(axis=0) - self.padding
        requested_max = floor_points.max(axis=0) + self.padding
        extent = requested_max - self._world_min_xy
        self._nx = int(np.ceil(extent[0] / self.resolution)) + 1
        self._ny = int(np.ceil(extent[1] / self.resolution)) + 1
        self._world_max_xy = self._world_min_xy + self.resolution * np.asarray(
            [self._nx - 1, self._ny - 1], dtype=float
        )
        self._floor_mask = np.zeros((self._ny, self._nx), dtype=np.uint8)
        self._obstacle_mask = np.zeros_like(self._floor_mask)
        for vertices, faces in floor_meshes:
            self._fill_mesh(self._floor_mask, vertices, faces)
        for vertices, faces in obstacle_meshes:
            self._fill_mesh(self._obstacle_mask, vertices, faces)
        self._obstacle_mask &= self._floor_mask
        mujoco_center_free = cv2.bitwise_and(
            self._floor_mask,
            cv2.bitwise_not(self._obstacle_mask),
        )
        self._mujoco_static_clearance = (
            cv2.distanceTransform(mujoco_center_free, cv2.DIST_L2, 5)
            * self.resolution
        )
        freemap_free = self._freemap_free_mask()
        if freemap_free is None:
            self._navigation_free_mask = mujoco_center_free > 0
        else:
            # Freemaps can omit entire walls/furniture. Source collision
            # geometry must constrain both search and subsequent validation.
            # Legacy map-only assets retain their boundary convention, but
            # production preflight rejects them until they are reconverted.
            self._navigation_free_mask = (
                freemap_free & (mujoco_center_free > 0)
                if has_source_obstacles else freemap_free
            )
            self.navigation_source = "astra_freemap"
        self._static_clearance = _astra_clearance_distance_m(
            self._navigation_free_mask,
            scale=self.resolution,
        )
        self._freemap_obstacle_min_xy = (
            np.stack([item[0] for item in freemap_obstacle_bounds], axis=0)
            if freemap_obstacle_bounds
            else np.empty((0, 2), dtype=float)
        )
        self._freemap_obstacle_max_xy = (
            np.stack([item[1] for item in freemap_obstacle_bounds], axis=0)
            if freemap_obstacle_bounds
            else np.empty((0, 2), dtype=float)
        )
        geom_names = {
            str(
                mujoco.mj_id2name(
                    self._model,
                    mujoco.mjtObj.mjOBJ_GEOM,
                    geom_id,
                )
                or ""
            )
            for geom_id in range(int(self._model.ngeom))
        }
        if not has_source_obstacles and freemap_free is not None and any(
            "freemap_obstacle" in name for name in geom_names
        ):
            # Converter format v2 extrudes the exact same non-free freemap
            # cells into physical MuJoCo boxes. Rasterizing their closed STL
            # triangles with cv2.fillConvexPoly grows each boundary by one or
            # two pixels, so reuse the authoritative clearance field instead
            # of introducing that artificial erosion. Dynamic platform OBBs
            # are still evaluated analytically in both clearance accessors.
            self._mujoco_static_clearance = self._static_clearance.copy()
            self.mujoco_navigation_collision_source = "astra_freemap_extrusion"

    def _cell_to_point(self, cell: tuple[int, int]) -> np.ndarray:
        row, column = cell
        return np.asarray(
            [
                self._world_min_xy[0] + float(column) * self.resolution,
                self._world_min_xy[1]
                + float(self._ny - 1 - row) * self.resolution,
            ],
            dtype=float,
        )

    def continuous_navigation_clearance_at(
        self,
        point_xy: Sequence[float] | np.ndarray,
    ) -> float:
        """Bilinearly sample center-to-blocked-center freemap clearance."""
        point = np.asarray(point_xy, dtype=float)[:2]
        column = (point[0] - self._world_min_xy[0]) / self.resolution
        row = (self._world_max_xy[1] - point[1]) / self.resolution
        if not (0.0 <= row <= self._ny - 1 and 0.0 <= column <= self._nx - 1):
            return float("-inf")
        row0, col0 = int(math.floor(row)), int(math.floor(column))
        row1, col1 = min(row0 + 1, self._ny - 1), min(col0 + 1, self._nx - 1)
        alpha_row, alpha_col = row - row0, column - col0
        field = self._static_clearance
        static = float(
            (1.0 - alpha_row)
            * (
                (1.0 - alpha_col) * field[row0, col0]
                + alpha_col * field[row0, col1]
            )
            + alpha_row
            * (
                (1.0 - alpha_col) * field[row1, col0]
                + alpha_col * field[row1, col1]
            )
        )
        return min(static, self._dynamic_clearance(point))

    def freemap_sphere_clearances(self, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
        """Signed 3-D sphere distance to static freemap proxy boxes.

        Keep their real height; a 2-D navigation projection would incorrectly
        reject an arm moving above a low obstacle or the active platform.
        Bounds come from this backend's scene, including cleanup variants.
        """
        if not hasattr(self, "_freemap_bounds_xyz"):
            bounds = []
            for geom_id in range(int(self._model.ngeom)):
                name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                if _category(name) != "freemap_obstacle" or not self._model.geom_contype[geom_id]:
                    continue
                geometry = self._mesh_world_geometry(geom_id)
                if geometry is None:
                    raise ValueError("Freemap collision geometry is unavailable")
                vertices, _ = geometry
                bounds.append((vertices.min(axis=0), vertices.max(axis=0)))
            self._freemap_bounds_xyz = bounds
        centers = np.asarray(centers, dtype=float)
        radii = np.asarray(radii, dtype=float)
        if centers.shape[-1] != 3 or not np.all(np.isfinite(centers)) or not np.all(np.isfinite(radii)) or np.any(radii < 0):
            raise ValueError("Invalid robot collision spheres")
        result = np.full(centers.shape[:-1], np.inf)
        for low, high in self._freemap_bounds_xyz:
            q = np.abs(centers - (low + high) / 2) - (high - low) / 2
            distance = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(np.max(q, axis=-1), 0) - radii
            result = np.minimum(result, distance)
        return result

    def dynamic_clearance_at(
        self,
        point_xy: Sequence[float] | np.ndarray,
    ) -> float:
        return self._dynamic_clearance(np.asarray(point_xy, dtype=float)[:2])

    def mujoco_projection_clearance_at(
        self, point_xy: Sequence[float] | np.ndarray
    ) -> float:
        """Return clearance in the exact projected MuJoCo collision geometry."""

        if self.mujoco_navigation_collision_source == "astra_freemap_extrusion":
            return min(
                self._freemap_obstacle_clearance_at(point_xy),
                self._dynamic_clearance(np.asarray(point_xy, dtype=float)[:2]),
            )
        row, column = self._point_to_cell(point_xy)
        if not (0 <= row < self._ny and 0 <= column < self._nx):
            return float("-inf")
        static = float(self._mujoco_static_clearance[row, column])
        dynamic = self._dynamic_clearance(np.asarray(point_xy, dtype=float)[:2])
        return min(static, dynamic)

    def mujoco_sphere_projection_clearance_at(
        self, center_xyz: Sequence[float], radius: float,
        *, continuous_static: bool = False,
    ) -> float:
        """Keep static scene projection, but respect episode furniture height.

        Chassis routing still uses the unbounded XY obstacles. An upper-body
        sphere can pass above a platform only when its measured height is known;
        legacy obstacles without height retain the conservative XY behavior.
        """
        point = np.asarray(center_xyz, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)) or not np.isfinite(radius) or radius < 0:
            raise ValueError("Invalid projection sphere")
        if self.mujoco_navigation_collision_source == "astra_freemap_extrusion":
            clearance = self._freemap_obstacle_clearance_at(point[:2])
        else:
            row, column = self._point_to_cell(point[:2])
            if not (0 <= row < self._ny and 0 <= column < self._nx):
                return float("-inf")
            clearance = (
                self._continuous_static_projection_clearance_at(point[:2], row, column)
                if continuous_static else float(self._mujoco_static_clearance[row, column])
            )
        heights = getattr(self, "_dynamic_height_intervals", [None] * len(self._dynamic_obbs))
        for (center, axes, half), height in zip(self._dynamic_obbs, heights, strict=True):
            local = axes.T @ (point[:2] - center)
            q = np.abs(local) - half
            if height is not None:
                low, high = height
                q = np.append(q, abs(point[2] - (low + high) / 2) - (high - low) / 2)
            distance = float(np.linalg.norm(np.maximum(q, 0)) + min(float(np.max(q)), 0.0))
            clearance = min(clearance, distance)
        return float(clearance - radius)

    def mujoco_sphere_projection_clearances(
        self, centers_xyz: np.ndarray, radii: np.ndarray,
        *, continuous_static: bool = False,
    ) -> np.ndarray:
        """Vectorized equivalent of the scalar sphere projection oracle."""
        points = np.asarray(centers_xyz, dtype=float)
        sizes = np.asarray(radii, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or sizes.shape != (len(points),)
                or not np.all(np.isfinite(points)) or not np.all(np.isfinite(sizes))
                or np.any(sizes < 0)):
            raise ValueError("Invalid projection spheres")
        if not len(points):
            return np.empty(0, dtype=float)
        if self.mujoco_navigation_collision_source == "astra_freemap_extrusion":
            lower, upper = self._freemap_obstacle_min_xy, self._freemap_obstacle_max_xy
            if not len(lower):
                clearance = np.full(len(points), np.inf)
            else:
                import shapely
                if not hasattr(self, "_freemap_projection_tree"):
                    self._freemap_projection_tree = shapely.STRtree(
                        shapely.box(lower[:, 0], lower[:, 1], upper[:, 0], upper[:, 1])
                    )
                # Include all zero-distance matches: overlapping proxy boxes
                # must preserve the scalar oracle's deepest signed penetration.
                indices = self._freemap_projection_tree.query_nearest(shapely.points(points[:, :2]))
                point_ids, box_ids = indices
                q = np.maximum(lower[box_ids] - points[point_ids, :2], points[point_ids, :2] - upper[box_ids])
                signed = np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(np.max(q, axis=1), 0.)
                clearance = np.full(len(points), np.inf)
                np.minimum.at(clearance, point_ids, signed)
        else:
            cells = np.rint((points[:, :2] - self._world_min_xy) / self.resolution).astype(int)
            columns, rows = cells[:, 0], self._ny - 1 - cells[:, 1]
            inside = (rows >= 0) & (rows < self._ny) & (columns >= 0) & (columns < self._nx)
            clearance = np.full(len(points), -np.inf)
            if np.any(inside):
                if continuous_static:
                    import shapely
                    first = int(np.flatnonzero(inside)[0])
                    if not hasattr(self, "_continuous_static_projection_geometry"):
                        self._continuous_static_projection_clearance_at(points[first, :2], rows[first], columns[first])
                    geometry = self._continuous_static_projection_geometry
                    distances = np.full(np.count_nonzero(inside), np.inf)
                    if not geometry.is_empty:
                        tree = self._continuous_static_projection_tree
                        query_xy = points[inside, :2]
                        covered = shapely.intersects_xy(geometry, query_xy[:, 0], query_xy[:, 1])
                        distances[covered] = 0.
                        outside = np.flatnonzero(~covered)
                        indices, values = tree.query_nearest(
                            shapely.points(query_xy[outside]), return_distance=True, all_matches=False,
                        )
                        distances[outside[indices[0]]] = values
                    clearance[inside] = np.minimum(distances, self._continuous_projection_floor_clearance[rows[inside], columns[inside]])
                else:
                    clearance[inside] = self._mujoco_static_clearance[rows[inside], columns[inside]]
        heights = getattr(self, "_dynamic_height_intervals", [None] * len(self._dynamic_obbs))
        for (center, axes, half), height in zip(self._dynamic_obbs, heights, strict=True):
            q = np.abs((points[:, :2] - center) @ axes) - half
            if height is not None:
                low, high = height
                q = np.column_stack([q, np.abs(points[:, 2] - (low + high) / 2) - (high - low) / 2])
            distance = np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(np.max(q, axis=1), 0.)
            clearance = np.minimum(clearance, distance)
        return clearance - sizes

    def _continuous_static_projection_clearance_at(
        self, point_xy: np.ndarray, row: int, column: int,
    ) -> float:
        """Continuous obstacle footprints with the existing floor constraint.

        Grid rasterization can cover a small collision sphere even when the
        source wall is several centimeters away. Convex XY footprints keep
        every source obstacle and its conservative height projection, without
        rounding the obstacle boundary to grid cells. This does not change
        chassis search or the per-episode dynamic furniture checks.
        """
        from shapely.geometry import MultiPoint, Point
        from shapely.ops import unary_union

        if not hasattr(self, "_continuous_static_projection_geometry"):
            footprints = []
            for geom_id in range(int(self._model.ngeom)):
                name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                if _category(name) == "floor" or int(self._model.geom_contype[geom_id]) == 0:
                    continue
                geometry = self._mesh_world_geometry(geom_id)
                if geometry is None:
                    continue
                vertices, _faces = geometry
                if (float(vertices[:, 2].max()) < self.collision_z_min
                        or float(vertices[:, 2].min()) > self.collision_z_max):
                    continue
                footprints.append(MultiPoint(vertices[:, :2]).convex_hull)
            geometry = unary_union(footprints)
            floor_clearance = cv2.distanceTransform(
                np.asarray(self._floor_mask, dtype=np.uint8), cv2.DIST_L2, 5,
            ) * self.resolution
            self._continuous_static_projection_geometry = geometry
            import shapely
            shapely.prepare(geometry)
            # Convex mesh footprints have large overlapping bounds. Index the
            # union boundary's short segments instead; point-in-polygon handles
            # interiors, so this preserves exact distance to the same union.
            if geometry.geom_type in ("Polygon", "MultiPolygon"):
                segments = []
                for ring in shapely.get_parts(shapely.boundary(geometry)):
                    coordinates = shapely.get_coordinates(ring)
                    segments.extend(shapely.linestrings(np.stack([coordinates[:-1], coordinates[1:]], axis=1)))
                self._continuous_static_projection_tree = shapely.STRtree(segments)
            else:
                self._continuous_static_projection_tree = shapely.STRtree(footprints)
            self._continuous_projection_floor_clearance = floor_clearance
        geometry = self._continuous_static_projection_geometry
        obstacle_clearance = (
            float("inf") if geometry.is_empty
            else float(geometry.distance(Point(point_xy)))
        )
        return min(
            obstacle_clearance,
            float(self._continuous_projection_floor_clearance[row, column]),
        )

    def static_collision_prism_clearance_at(self, point_xyz: Sequence[float]) -> float:
        """Distance to conservative convex XY extrusions of static meshes.

        Preserve each geom's full height range, including overhead obstacles.
        Navmesh and dynamic furniture checks remain the caller's responsibility.
        Unsupported collision primitives fail closed.
        """
        import shapely

        point = np.asarray(point_xyz, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError("Invalid static prism query")
        if not hasattr(self, "_static_collision_prisms"):
            footprints, heights = [], []
            for geom_id in range(int(self._model.ngeom)):
                name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
                if _category(name) == "floor":
                    continue
                if not (self._model.geom_contype[geom_id] or self._model.geom_conaffinity[geom_id]):
                    continue
                geometry = self._mesh_world_geometry(geom_id)
                if geometry is None:
                    raise ValueError(f"Unsupported static collision prism: {name}")
                vertices, _faces = geometry
                footprints.append(shapely.MultiPoint(vertices[:, :2]).convex_hull)
                heights.append([vertices[:, 2].min(), vertices[:, 2].max()])
            self._static_collision_prisms = (np.asarray(footprints, dtype=object),
                                             np.asarray(heights, dtype=float))
        footprints, heights = self._static_collision_prisms
        if not len(footprints):
            return float("inf")
        query = shapely.Point(point[:2])
        z = np.maximum(heights[:, 0] - point[2], point[2] - heights[:, 1])
        if os.environ.get("MOMANIP_STATIC_PRISM_PRUNE", "1") == "0":
            return _prism_min_distance(footprints, query, z)
        # A footprint lies inside its bounding box, so the signed box distance
        # bounds its signed footprint distance from below, and the prism
        # distance is non-decreasing in it. Only footprints whose bound can
        # reach the nearest exact candidate are measured, with the same
        # elementwise expressions, so the minimum is the same value.
        bounds = getattr(self, "_static_collision_prism_bounds", None)
        if bounds is None or bounds[0] is not footprints:
            # An empty footprint, or one whose boundary is empty (a single
            # point: inside it the full scan's boundary distance is NaN),
            # keeps the full scan so the NaN still propagates.
            box = np.asarray(shapely.bounds(footprints), dtype=float)
            exact = bool(np.isnan(box).any() or shapely.is_empty(shapely.boundary(footprints)).any())
            polygon = shapely.get_type_id(footprints) == 3
            bounds = self._static_collision_prism_bounds = (footprints, box, exact, polygon)
        _, box, exact, polygon = bounds
        if exact:
            return _prism_min_distance(footprints, query, z)
        below = box[:, :2] - point[:2]
        above = point[:2] - box[:, 2:]
        outside = np.maximum(np.maximum(below, above), 0.0)
        # Inside its box a polygon's boundary is no farther than the box's;
        # on a segment footprint the full scan measures to its end points,
        # so there only the vertical gap bounds the distance.
        within = np.all(outside == 0.0, axis=1)
        box_xy = np.where(within, np.where(polygon, np.max(np.maximum(below, above), axis=1), -np.inf),
                          np.hypot(outside[:, 0], outside[:, 1]))
        lower = np.hypot(np.maximum(box_xy, 0), np.maximum(z, 0)) + np.minimum(np.maximum(box_xy, z), 0)
        first = np.argpartition(lower, min(8, len(lower) - 1))[:8]
        best = _prism_min_distance(footprints[first], query, z[first])
        chosen = np.union1d(first, np.flatnonzero(lower <= best + 1e-9))
        value = _prism_min_distance(footprints[chosen], query, z[chosen])
        if os.environ.get("MOMANIP_STATIC_PRISM_PRUNE_CHECK") == "1":
            full = _prism_min_distance(footprints, query, z)
            if not (full == value or (np.isnan(full) and np.isnan(value))):
                raise AssertionError(f"static prism pruning changed {full!r} to {value!r}")
        return value

    def _freemap_obstacle_clearance_at(
        self,
        point_xy: Sequence[float] | np.ndarray,
    ) -> float:
        """Exact signed XY distance to format-v2 axis-aligned proxy boxes."""
        if self._freemap_obstacle_min_xy.shape[0] == 0:
            return float("inf")
        point = np.asarray(point_xy, dtype=float)[:2]
        below = self._freemap_obstacle_min_xy - point
        above = point - self._freemap_obstacle_max_xy
        outside_axis = np.maximum(np.maximum(below, above), 0.0)
        outside_distance = np.linalg.norm(outside_axis, axis=1)
        inside = np.all(outside_axis <= 0.0, axis=1)
        signed = outside_distance
        if bool(np.any(inside)):
            inside_distance = np.minimum(
                point - self._freemap_obstacle_min_xy[inside],
                self._freemap_obstacle_max_xy[inside] - point,
            ).min(axis=1)
            signed = signed.copy()
            signed[inside] = -inside_distance
        return float(np.min(signed))

    def is_position_valid(
        self,
        point_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
        use_mujoco_projection: bool = False,
    ) -> bool:
        required = max(float(footprint_radius), 0.0) + max(
            float(obstacle_clearance), 0.0
        )
        clearance = (
            self.mujoco_projection_clearance_at(point_xy)
            if use_mujoco_projection
            else self.clearance_at(point_xy)
        )
        return clearance > 0.0 and clearance + 1e-9 >= required

    def are_points_valid(
        self,
        points_xy: np.ndarray,
        *,
        obstacle_clearance: float = 0.05,
        use_mujoco_projection: bool = False,
    ) -> bool:
        clearance_at = (
            self.mujoco_projection_clearance_at
            if use_mujoco_projection
            else self.clearance_at
        )
        required = max(float(obstacle_clearance), 0.0)
        clearances = (
            clearance_at(point) for point in np.asarray(points_xy, dtype=float)
        )
        return all(
            clearance > 0.0 and clearance + 1e-9 >= required
            for clearance in clearances
        )

    def is_segment_valid(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
        step: float = 0.05,
        use_mujoco_projection: bool = False,
    ) -> bool:
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        distance = float(np.linalg.norm(goal - start))
        count = max(1, int(np.ceil(distance / max(float(step), 1e-3))))
        return all(
            self.is_position_valid(
                (1.0 - alpha) * start + alpha * goal,
                footprint_radius=footprint_radius,
                obstacle_clearance=obstacle_clearance,
                use_mujoco_projection=use_mujoco_projection,
            )
            for alpha in np.linspace(0.0, 1.0, count + 1)
        )

    def _segment_valid_batched(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
        step: float = 0.05,
        use_mujoco_projection: bool = False,
    ) -> bool:
        """``is_segment_valid`` (static and dynamic clearance) on all samples at once.

        The samples, their cells and the static test are the scalar code's
        elementwise operations. A failed static test fails the point whatever
        the platforms. The platform distance is recomputed in batch; only
        points within 1e-6 m of ``required`` (far beyond the batch's rounding
        difference) are decided by the scalar dynamic clearance.
        """
        if use_mujoco_projection:
            raise ValueError("batched segment check covers the navigation clearance only")
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        distance = float(np.linalg.norm(goal - start))
        count = max(1, int(np.ceil(distance / max(float(step), 1e-3))))
        alphas = np.linspace(0.0, 1.0, count + 1)[:, None]
        points = (1.0 - alphas) * start + alphas * goal
        required = max(float(footprint_radius), 0.0) + max(float(obstacle_clearance), 0.0)
        columns = np.rint((points[:, 0] - self._world_min_xy[0]) / self.resolution).astype(np.int64)
        rows = self._ny - 1 - np.rint(
            (points[:, 1] - self._world_min_xy[1]) / self.resolution
        ).astype(np.int64)
        if not np.all((rows >= 0) & (rows < self._ny) & (columns >= 0) & (columns < self._nx)):
            return False
        # float64 as the scalar code's float(): the field may be float32.
        static = self._static_clearance[rows, columns].astype(np.float64)
        if not np.all((static > 0.0) & (static + 1e-9 >= required)):
            return False
        unsure = np.zeros(len(points), dtype=bool)
        for center, axes, half in self._dynamic_obbs:
            local = (points - center) @ axes
            outside = np.linalg.norm(np.maximum(np.abs(local) - half, 0.0), axis=1)
            if required > 1e-5 and np.any(outside <= required - 1e-6):
                return False
            unsure |= outside < required + 1e-6
        for point in points[unsure]:
            dynamic = self._dynamic_clearance(point)
            if not (dynamic > 0.0 and dynamic + 1e-9 >= required):
                return False
        return True

    def sample_positions(
        self,
        rng: np.random.Generator,
        *,
        count: int,
        footprint_radius: float,
        obstacle_clearance: float,
        target_xy: np.ndarray,
        distance_min: float,
        distance_max: float,
        spacing: float,
        preferred_clearance: float | None = None,
        allowed_component_ids: set[int] | None = None,
    ) -> list[np.ndarray]:
        required = float(footprint_radius) + float(obstacle_clearance)
        sampling_clearance = max(
            required,
            float(preferred_clearance)
            if preferred_clearance is not None
            else required,
        )
        rows, columns = np.nonzero(self._static_clearance >= sampling_clearance)
        if rows.size == 0:
            return []
        component_labels: np.ndarray | None = None
        if allowed_component_ids is not None:
            _valid, _count, component_labels = self._path_components(required)
        order = rng.permutation(rows.size)
        buckets: set[tuple[int, int]] = set()
        result: list[np.ndarray] = []
        spacing = max(float(spacing), self.resolution)
        target = np.asarray(target_xy, dtype=float)[:2]
        for raw_index in order:
            point = self._cell_to_point(
                (int(rows[int(raw_index)]), int(columns[int(raw_index)]))
            )
            row = int(rows[int(raw_index)])
            column = int(columns[int(raw_index)])
            if (
                component_labels is not None
                and int(component_labels[row, column]) not in allowed_component_ids
            ):
                continue
            if self._dynamic_clearance(point) < sampling_clearance:
                continue
            distance = float(np.linalg.norm(point - target))
            if distance < float(distance_min) or distance > float(distance_max):
                continue
            bucket = tuple(np.floor(point / spacing).astype(int).tolist())
            if bucket in buckets:
                continue
            buckets.add(bucket)
            result.append(point)
            if len(result) >= int(count):
                break
        return result

    def component_ids_within_distance(
        self,
        target_xy: Sequence[float] | np.ndarray,
        *,
        distance_max: float,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
    ) -> tuple[set[int], dict[str, Any]]:
        """Return hard-traversable components that approach a target region."""
        required = float(footprint_radius) + float(obstacle_clearance)
        valid, component_count, labels = self._path_components(required)
        rows, columns = np.nonzero(valid)
        target = np.asarray(target_xy, dtype=float)[:2]
        component_ids: set[int] = set()
        nearest_distance: dict[int, float] = {}
        for row, column in zip(rows, columns, strict=True):
            label = int(labels[int(row), int(column)])
            if label <= 0:
                continue
            distance = float(
                np.linalg.norm(
                    self._cell_to_point((int(row), int(column))) - target
                )
            )
            nearest_distance[label] = min(
                distance,
                nearest_distance.get(label, float("inf")),
            )
            if distance <= float(distance_max):
                component_ids.add(label)
        return component_ids, {
            "component_count": max(0, int(component_count) - 1),
            "allowed_component_ids": sorted(component_ids),
            "distance_max_m": float(distance_max),
            "required_clearance_m": float(required),
            "component_nearest_target_distance_m": {
                str(key): float(value)
                for key, value in sorted(nearest_distance.items())
            },
        }

    def component_ids_at_points(
        self,
        points_xy: Sequence[Sequence[float] | np.ndarray],
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
        snap_tolerance: float = 0.6,
    ) -> tuple[set[int], dict[str, Any]]:
        """Return hard-traversable components containing validated anchors."""
        required = float(footprint_radius) + float(obstacle_clearance)
        if getattr(self, "navigation_source", "mujoco_projection") == "astra_freemap":
            snap_tolerance = min(float(snap_tolerance), 0.5)
        valid, component_count, labels = self._path_components(required)
        component_ids: set[int] = set()
        anchor_components: list[int | None] = []
        anchor_snap_distances: list[float | None] = []
        for point_raw in points_xy:
            point = np.asarray(point_raw, dtype=float)[:2]
            cell = self._nearest_valid_cell(
                point,
                valid,
                tolerance=float(snap_tolerance),
            )
            if cell is None:
                anchor_components.append(None)
                anchor_snap_distances.append(None)
                continue
            component_id = int(labels[cell])
            snap_distance = float(np.linalg.norm(self._cell_to_point(cell) - point))
            anchor_components.append(component_id if component_id > 0 else None)
            anchor_snap_distances.append(snap_distance)
            if component_id > 0:
                component_ids.add(component_id)
        return component_ids, {
            "component_count": max(0, int(component_count) - 1),
            "allowed_component_ids": sorted(component_ids),
            "anchor_components": anchor_components,
            "anchor_snap_distances_m": anchor_snap_distances,
            "required_clearance_m": float(required),
        }

    def _nearest_valid_cell(
        self,
        point_xy: np.ndarray,
        valid: np.ndarray,
        *,
        tolerance: float = 0.6,
    ) -> tuple[int, int] | None:
        preferred = self._point_to_cell(point_xy)
        max_cells = int(np.ceil(float(tolerance) / self.resolution))
        best: tuple[float, tuple[int, int]] | None = None
        for dr in range(-max_cells, max_cells + 1):
            for dc in range(-max_cells, max_cells + 1):
                cell = (preferred[0] + dr, preferred[1] + dc)
                if not (
                    0 <= cell[0] < self._ny
                    and 0 <= cell[1] < self._nx
                    and bool(valid[cell])
                ):
                    continue
                distance = float(np.linalg.norm(self._cell_to_point(cell) - point_xy))
                if distance <= float(tolerance) and (best is None or distance < best[0]):
                    best = (distance, cell)
        return best[1] if best is not None else None

    def _astra_free_mask(self) -> np.ndarray:
        """Rasterized static and dynamic obstacles used by Astra A*."""
        free_mask = np.asarray(self._navigation_free_mask, dtype=bool).copy()
        if self._dynamic_obbs:
            rows, columns = np.nonzero(free_mask)
            points = np.column_stack((
                self._world_min_xy[0] + columns * self.resolution,
                self._world_min_xy[1] + (self._ny - 1 - rows) * self.resolution,
            ))
            blocked = np.zeros(len(rows), dtype=bool)
            for center, axes, half in self._dynamic_obbs:
                local = (points - center) @ axes
                blocked |= np.all(np.abs(local) <= half, axis=1)
            free_mask[rows[blocked], columns[blocked]] = False
        return free_mask

    def _astra_traversable_mask(self, free_mask: np.ndarray, radius: float) -> np.ndarray:
        """Intersect raster inflation with the exact dynamic-OBB point check.

        Rasterizing an off-grid platform can move its boundary inward. A cell
        accepted by inflation may then fail the later analytic clearance check.
        Keep static Astra inflation and additionally reject those dynamic cells.
        Swept routes still require the existing projection validation.
        """
        valid = _astra_inflate_free_mask(
            free_mask, radius_m=radius, scale=self.resolution,
        )
        if not getattr(self, "exact_dynamic_clearance", False) or not self._dynamic_obbs:
            return valid
        rows, columns = np.nonzero(valid)
        points = np.column_stack((
            self._world_min_xy[0] + columns * self.resolution,
            self._world_min_xy[1] + (self._ny - 1 - rows) * self.resolution,
        ))
        for center, axes, half in self._dynamic_obbs:
            local = (points - center) @ axes
            outside = np.maximum(np.abs(local) - half, 0.0)
            distances = np.linalg.norm(outside, axis=1)
            rejected = (distances <= 0.0) | (distances + 1e-5 < radius)
            valid[rows[rejected], columns[rejected]] = False
        return valid

    def _path_components(self, required_clearance: float):
        """Use the same cells and adjacency as the selected path planner.

        Thresholding the octile clearance field is not equivalent to Astra's
        disk inflation: a narrow doorway can join components in one and be
        blocked in the other. The projection planner also forbids diagonal
        corner cuts, so its reachability components are four-connected.
        """
        astra = getattr(self, "navigation_source", "mujoco_projection") == "astra_freemap"
        if astra:
            valid = self._astra_traversable_mask(self._astra_free_mask(), required_clearance)
        else:
            valid = self._valid_grid(required_clearance)
        count, labels = cv2.connectedComponents(valid.astype(np.uint8), connectivity=8 if astra else 4)
        return valid, count, labels

    def _valid_grid(
        self,
        required_clearance: float,
        *,
        use_mujoco_projection: bool = False,
    ) -> np.ndarray:
        valid = self._static_clearance >= float(required_clearance)
        if use_mujoco_projection:
            valid &= self._mujoco_static_clearance >= float(required_clearance)
        if not self._dynamic_obbs:
            return valid
        rows, columns = np.nonzero(valid)
        for row, column in zip(rows, columns, strict=True):
            point = self._cell_to_point((int(row), int(column)))
            if self._dynamic_clearance(point) < float(required_clearance):
                valid[row, column] = False
        return valid

    def _planner_cache(self) -> dict[str, Any]:
        """Projection planner inputs memoized for the current obstacle state.

        ``plan_path`` rebuilt the valid grid (a Python loop over every free
        cell once a platform obstacle is set) and each expanded cell's
        clearance on every call; the benchmark layout rules plan hundreds of
        routes around one platform. Entries are the uncached functions' own
        results and are dropped as soon as the obstacles change.
        """
        key = (
            id(self._static_clearance),
            id(self._mujoco_static_clearance),
            tuple(
                (center.tobytes(), axes.tobytes(), half.tobytes())
                for center, axes, half in self._dynamic_obbs
            ),
        )
        cache = getattr(self, "_planner_cache_entry", None)
        if cache is None or cache["key"] != key:
            cache = {"key": key, "valid": {}, "clearance": {}, "nearest": {}, "components": {}}
            self._planner_cache_entry = cache
        return cache

    def _planner_valid_grid(
        self,
        required_clearance: float,
        *,
        use_mujoco_projection: bool = False,
    ) -> np.ndarray:
        """``_valid_grid`` of the current obstacles, read-only and shared."""
        grids = self._planner_cache()["valid"]
        key = (float(required_clearance), bool(use_mujoco_projection))
        if key not in grids:
            valid = self._valid_grid(
                required_clearance, use_mujoco_projection=use_mujoco_projection
            )
            valid.flags.writeable = False
            grids[key] = valid
        return grids[key]

    def _planner_nearest_cell(
        self, point_xy: np.ndarray, valid: np.ndarray
    ) -> tuple[int, int] | None:
        """``_nearest_valid_cell`` with its default tolerance on a planner grid."""
        nearest = self._planner_cache()["nearest"]
        key = (id(valid), np.asarray(point_xy, dtype=float)[:2].tobytes())
        if key not in nearest:
            nearest[key] = self._nearest_valid_cell(point_xy, valid)
        return nearest[key]

    def projection_route_impossible(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
    ) -> bool:
        """True when ``plan_path`` on the projection grid must return None.

        Its A* moves between valid cells and never cuts a corner, so it
        reaches exactly the start cell's four-connected component of the same
        valid grid: a goal cell outside it (or no start or goal cell) exhausts
        the search. False for the Astra backend and whenever a route may exist.
        """
        if getattr(self, "navigation_source", "mujoco_projection") == "astra_freemap":
            return False
        required = float(footprint_radius) + float(obstacle_clearance)
        valid = self._planner_valid_grid(required)
        start_cell = self._planner_nearest_cell(np.asarray(start_xy, dtype=float)[:2], valid)
        goal_cell = self._planner_nearest_cell(np.asarray(goal_xy, dtype=float)[:2], valid)
        if start_cell is None or goal_cell is None:
            return True
        components = self._planner_cache()["components"]
        if required not in components:
            components[required] = cv2.connectedComponents(
                valid.astype(np.uint8), connectivity=4
            )[1]
        labels = components[required]
        return bool(labels[start_cell] != labels[goal_cell])

    def connected_to_any(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_points_xy: Sequence[Sequence[float] | np.ndarray],
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
        snap_tolerance: float = 0.6,
    ) -> tuple[list[bool], dict[str, Any]]:
        """Classify goals by planner-consistent reachability before running A*.

        This prevents a sampled start in a disconnected room from consuming
        the whole episode planning budget while A* exhausts that component.
        The component grid uses exactly the same footprint, clearance and
        dynamic platform OBB as :meth:`plan_path`.
        """
        required = float(footprint_radius) + float(obstacle_clearance)
        if getattr(self, "navigation_source", "mujoco_projection") == "astra_freemap":
            snap_tolerance = min(float(snap_tolerance), 0.5)
        valid, component_count, labels = self._path_components(required)
        start_cell = self._nearest_valid_cell(
            np.asarray(start_xy, dtype=float)[:2],
            valid,
            tolerance=float(snap_tolerance),
        )
        start_component = (
            int(labels[start_cell]) if start_cell is not None else 0
        )
        matches: list[bool] = []
        goal_components: list[int] = []
        for goal_xy in goal_points_xy:
            goal_cell = self._nearest_valid_cell(
                np.asarray(goal_xy, dtype=float)[:2],
                valid,
                tolerance=float(snap_tolerance),
            )
            goal_component = int(labels[goal_cell]) if goal_cell is not None else 0
            goal_components.append(goal_component)
            matches.append(
                start_component > 0 and goal_component == start_component
            )
        return matches, {
            "component_count": max(0, int(component_count) - 1),
            "start_component": int(start_component),
            "goal_components": goal_components,
            "same_component_count": int(sum(matches)),
            "required_clearance_m": float(required),
        }

    def plan_path(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
        max_expansions: int = 50000,
        edge_step: float = 0.05,
        shortcut_max_dist: float = 3.0,
        clearance_cost_weight: float = 2.0,
        preferred_clearance: float = 0.55,
        heuristic_weight: float = 1.05,
        require_mujoco_projection_clearance: bool = False,
    ) -> list[np.ndarray] | None:
        if (
            getattr(self, "navigation_source", "mujoco_projection")
            == "astra_freemap"
            and not require_mujoco_projection_clearance
        ):
            return self._plan_path_astra_exact(
                start_xy,
                goal_xy,
                hard_clearance_margin=float(footprint_radius)
                + float(obstacle_clearance),
                preferred_clearance_margin=float(preferred_clearance),
                clearance_weight=float(clearance_cost_weight),
                heuristic_weight=float(heuristic_weight),
                snap_radius=0.5,
                max_expansions=int(max_expansions),
            )
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        required = float(footprint_radius) + float(obstacle_clearance)
        preferred = max(required, float(preferred_clearance))
        valid = self._planner_valid_grid(
            required,
            use_mujoco_projection=bool(require_mujoco_projection_clearance),
        )
        start_cell = self._planner_nearest_cell(start, valid)
        goal_cell = self._planner_nearest_cell(goal, valid)
        cell_clearance = self._planner_cache()["clearance"].setdefault(
            bool(require_mujoco_projection_clearance),
            np.full((self._ny, self._nx), np.nan),
        )
        navigation_source = getattr(self, "navigation_source", "mujoco_projection")
        self.last_path_metrics = {
            "planner": (
                "astra_freemap_grid_astar"
                if navigation_source == "astra_freemap"
                else "mujoco_exact_mesh_grid_astar"
            ),
            "navigation_source": navigation_source,
            "require_mujoco_projection_clearance": bool(
                require_mujoco_projection_clearance
            ),
            "grid_resolution": float(self.resolution),
            "required_clearance_m": float(required),
            "preferred_clearance_m": float(preferred),
            "clearance_cost_weight": float(clearance_cost_weight),
            "heuristic_weight": float(heuristic_weight),
            "exact_start_valid": bool(
                self.is_position_valid(
                    start,
                    footprint_radius=footprint_radius,
                    obstacle_clearance=obstacle_clearance,
                )
            ),
            "exact_goal_valid": bool(
                self.is_position_valid(
                    goal,
                    footprint_radius=footprint_radius,
                    obstacle_clearance=obstacle_clearance,
                )
            ),
        }
        if start_cell is None or goal_cell is None:
            self.last_path_metrics["failure_reason"] = (
                "invalid_start" if start_cell is None else "invalid_goal"
            )
            return None

        neighbors = (
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, float(np.sqrt(2.0))),
            (-1, 1, float(np.sqrt(2.0))),
            (1, -1, float(np.sqrt(2.0))),
            (1, 1, float(np.sqrt(2.0))),
        )
        open_heap: list[tuple[float, float, tuple[int, int]]] = []
        heappush(open_heap, (0.0, 0.0, start_cell))
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score = {start_cell: 0.0}
        expansions = 0
        reached = False
        while open_heap and expansions < int(max_expansions):
            _priority, current_cost, current = heappop(open_heap)
            if current_cost > g_score.get(current, float("inf")) + 1e-9:
                continue
            if current == goal_cell:
                reached = True
                break
            expansions += 1
            for dr, dc, scale in neighbors:
                nxt = (current[0] + dr, current[1] + dc)
                if not (
                    0 <= nxt[0] < self._ny
                    and 0 <= nxt[1] < self._nx
                    and bool(valid[nxt])
                ):
                    continue
                if dr != 0 and dc != 0:
                    if not valid[current[0] + dr, current[1]] or not valid[
                        current[0], current[1] + dc
                    ]:
                        continue
                step_cost = float(scale) * self.resolution
                clearance = float(cell_clearance[nxt])
                if clearance != clearance:  # not yet computed under these obstacles
                    point = self._cell_to_point(nxt)
                    clearance = self.clearance_at(point)
                    if require_mujoco_projection_clearance:
                        clearance = min(
                            clearance,
                            self.mujoco_projection_clearance_at(point),
                        )
                    cell_clearance[nxt] = clearance
                deficit = max(0.0, preferred - clearance)
                tentative = current_cost + step_cost * (
                    1.0
                    + float(clearance_cost_weight)
                    * deficit
                    / max(preferred, 1e-6)
                )
                if tentative + 1e-9 >= g_score.get(nxt, float("inf")):
                    continue
                came_from[nxt] = current
                g_score[nxt] = tentative
                # The norm of an integer offset: exact squares and sum, one
                # correctly rounded root (bit-identical to np.linalg.norm).
                heuristic = math.sqrt(
                    float((nxt[0] - goal_cell[0]) ** 2 + (nxt[1] - goal_cell[1]) ** 2)
                ) * self.resolution
                heappush(
                    open_heap,
                    (
                        tentative + float(heuristic_weight) * heuristic,
                        tentative,
                        nxt,
                    ),
                )
        if not reached:
            self.last_path_metrics.update(
                {"failure_reason": "astar_exhausted", "expansions": int(expansions)}
            )
            return None

        cells = [goal_cell]
        while cells[-1] != start_cell:
            cells.append(came_from[cells[-1]])
        cells.reverse()
        points = [self._cell_to_point(cell) for cell in cells]
        points[0] = start.copy()
        points[-1] = goal.copy()
        shortcut: list[np.ndarray] = [points[0]]
        cursor = 0
        max_shortcut = max(float(shortcut_max_dist), self.resolution)
        segment_valid = (
            self.is_segment_valid
            if require_mujoco_projection_clearance
            else self._segment_valid_batched
        )
        while cursor < len(points) - 1:
            # Candidates up to the first one beyond the shortcut distance; the
            # farthest valid one wins, so they are tried from the far end.
            reach = cursor + 2
            while (
                reach < len(points)
                and float(np.linalg.norm(points[reach] - points[cursor])) <= max_shortcut
            ):
                reach += 1
            chosen = cursor + 1
            for candidate in range(reach - 1, cursor + 1, -1):
                if segment_valid(
                    points[cursor],
                    points[candidate],
                    footprint_radius=footprint_radius,
                    obstacle_clearance=max(
                        float(obstacle_clearance),
                        preferred - float(footprint_radius),
                    ),
                    step=edge_step,
                    use_mujoco_projection=bool(
                        require_mujoco_projection_clearance
                    ),
                ):
                    chosen = candidate
                    break
            shortcut.append(points[chosen])
            cursor = chosen
        clearances = [self.clearance_at(point) for point in shortcut]
        if require_mujoco_projection_clearance:
            clearances = [
                min(clearance, self.mujoco_projection_clearance_at(point))
                for point, clearance in zip(shortcut, clearances, strict=True)
            ]
        self.last_path_metrics.update(
            {
                "success": True,
                "expansions": int(expansions),
                "raw_waypoint_count": len(points),
                "waypoint_count": len(shortcut),
                "mean_clearance": float(np.mean(clearances)),
                "min_clearance": float(np.min(clearances)),
                "preferred_shortcut_validation": True,
            }
        )
        return shortcut

    def plan_path_se2_rectangle(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        footprint_local_xy: np.ndarray,
        final_yaw: float,
        start_yaw: float | None = None,
        heading_bins: int = 8,
        max_expansions: int = 120000,
        deadline: float | None = None,
        clearance_cost_weight: float = 2.0,
        preferred_clearance: float = 0.55,
        heuristic_weight: float = 1.05,
        turn_cost: float = 0.12,
        max_omni_adjust_distance: float = 0.10,
    ) -> list[np.ndarray] | None:
        """Plan a MuJoCo-safe SE(2) fallback for Galbot's rectangular base.

        Astra's occupancy A* remains the primary planner.  This lattice is
        used only when the circular route cannot be executed by the larger,
        asymmetric Galbot footprint in a narrow passage.
        """
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        footprint = np.asarray(footprint_local_xy, dtype=float).reshape(-1, 2)
        bins = max(8, int(heading_bins))
        angle_step = 2.0 * math.pi / float(bins)
        preferred = max(0.0, float(preferred_clearance))
        self.last_se2_path_yaw = None
        center_valid = np.asarray(self._floor_mask > 0, dtype=bool)
        start_cell = self._nearest_valid_cell(start, center_valid, tolerance=0.5)
        goal_cell = self._nearest_valid_cell(goal, center_valid, tolerance=0.5)
        self.last_path_metrics = {
            "planner": "astranavsim_global_with_galbot_se2_fallback",
            "implementation": "mujoco_rectangle_orientation_lattice",
            "navigation_source": self.navigation_source,
            "grid_resolution": float(self.resolution),
            "heading_bins": int(bins),
            "preferred_clearance_m": float(preferred),
            "clearance_cost_weight": float(clearance_cost_weight),
            "heuristic_weight": float(heuristic_weight),
            "turn_cost_m": float(turn_cost),
            "max_omni_adjust_distance_m": float(max_omni_adjust_distance),
            "start_yaw_rad": (
                float(start_yaw) if start_yaw is not None else None
            ),
        }
        if start_cell is None or goal_cell is None:
            self.last_path_metrics["failure_reason"] = (
                "invalid_start" if start_cell is None else "invalid_goal"
            )
            return None

        mask_started = time.monotonic()
        footprint_hull = cv2.convexHull(
            np.asarray(footprint, dtype=np.float32)
        ).reshape(-1, 2)
        static_center_free = np.asarray(
            (self._floor_mask > 0) & (self._mujoco_static_clearance > 0.0),
            dtype=np.uint8,
        )
        center_clearance_grid = np.minimum(
            self._static_clearance,
            self._mujoco_static_clearance,
        ).copy()
        for dynamic_center, dynamic_axes, dynamic_half in self._dynamic_obbs:
            signs = np.asarray(
                ((-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0), (1.0, -1.0)),
                dtype=float,
            )
            dynamic_polygon = (
                dynamic_center + (signs * dynamic_half) @ dynamic_axes.T
            )
            cv2.fillConvexPoly(
                static_center_free,
                self._points_to_pixels(dynamic_polygon),
                0,
                lineType=cv2.LINE_8,
            )
            world_x = self._world_min_xy[0] + np.arange(self._nx) * self.resolution
            world_y = self._world_max_xy[1] - np.arange(self._ny) * self.resolution
            delta_x = world_x[None, :] - float(dynamic_center[0])
            delta_y = world_y[:, None] - float(dynamic_center[1])
            local_x = (
                float(dynamic_axes[0, 0]) * delta_x
                + float(dynamic_axes[1, 0]) * delta_y
            )
            local_y = (
                float(dynamic_axes[0, 1]) * delta_x
                + float(dynamic_axes[1, 1]) * delta_y
            )
            outside_x = np.maximum(np.abs(local_x) - float(dynamic_half[0]), 0.0)
            outside_y = np.maximum(np.abs(local_y) - float(dynamic_half[1]), 0.0)
            dynamic_clearance = np.hypot(outside_x, outside_y)
            inside = (outside_x <= 0.0) & (outside_y <= 0.0)
            dynamic_clearance[inside] = -np.minimum(
                float(dynamic_half[0]) - np.abs(local_x[inside]),
                float(dynamic_half[1]) - np.abs(local_y[inside]),
            )
            center_clearance_grid = np.minimum(
                center_clearance_grid,
                dynamic_clearance,
            )

        def rotated_hull(yaw: float) -> np.ndarray:
            c, s = math.cos(yaw), math.sin(yaw)
            rotation = np.asarray(((c, -s), (s, c)), dtype=float)
            return np.asarray(footprint_hull @ rotation.T, dtype=float)

        def valid_center_mask(polygons_xy: Sequence[np.ndarray]) -> np.ndarray:
            """Return centers whose complete swept polygon stays collision-free."""
            polygons_px: list[np.ndarray] = []
            max_offset = 0.0
            for polygon in polygons_xy:
                points = np.asarray(polygon, dtype=float).reshape(-1, 2)
                pixels = np.column_stack(
                    (points[:, 0] / self.resolution, -points[:, 1] / self.resolution)
                )
                polygons_px.append(pixels)
                max_offset = max(max_offset, float(np.max(np.abs(pixels))))
            radius = max(1, int(math.ceil(max_offset)) + 1)
            kernel = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
            for polygon in polygons_px:
                raster = np.rint(polygon + float(radius)).astype(np.int32)
                cv2.fillConvexPoly(kernel, raster, 1, lineType=cv2.LINE_8)
            # Erosion with an explicit central anchor evaluates the complete
            # filled footprint (or swept union), rather than sparse perimeter
            # samples. It also reduces an O(states * obstacle_boxes) query to
            # an O(1) mask lookup during A*.
            return cv2.erode(
                static_center_free,
                kernel,
                anchor=(radius, radius),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            ).astype(bool)

        pose_polygons = [rotated_hull(float(heading) * angle_step) for heading in range(bins)]
        pose_valid_masks = [valid_center_mask([polygon]) for polygon in pose_polygons]

        translation_valid_masks: dict[tuple[int, int, int], np.ndarray] = {}
        rotation_valid_masks: dict[tuple[int, int], np.ndarray] = {}
        for heading, polygon in enumerate(pose_polygons):
            yaw = float(heading) * angle_step
            for drow, dcol, _distance_scale in _ASTRA_NEIGHBORS_8:
                delta_xy = np.asarray(
                    [float(dcol) * self.resolution, -float(drow) * self.resolution],
                    dtype=float,
                )
                swept = cv2.convexHull(
                    np.asarray(
                        np.vstack((polygon, polygon + delta_xy)),
                        dtype=np.float32,
                    )
                ).reshape(-1, 2)
                translation_valid_masks[(heading, drow, dcol)] = (
                    valid_center_mask([swept])
                )
            for turn_direction in (-1, 1):
                delta = float(turn_direction) * angle_step
                sample_count = max(
                    1, int(math.ceil(abs(delta) / math.radians(5.0)))
                )
                swept_rotation = [
                    rotated_hull(yaw + float(alpha) * delta)
                    for alpha in np.linspace(0.0, 1.0, sample_count + 1)
                ]
                rotation_valid_masks[(heading, turn_direction)] = valid_center_mask(
                    swept_rotation
                )

        self.last_path_metrics.update(
            {
                "implementation": "filled_rectangle_swept_mask_se2_lattice",
                "filled_footprint_validation": True,
                "translation_swept_validation": True,
                "translation_model": "forward_reverse_with_bounded_omni_adjustment",
                "mask_precompute_s": float(time.monotonic() - mask_started),
            }
        )

        pose_valid_cache: dict[tuple[int, int, int], bool] = {}

        def pose_valid(state: tuple[int, int, int]) -> bool:
            cached = pose_valid_cache.get(state)
            if cached is not None:
                return cached
            row, col, heading = state
            if not (0 <= row < self._ny and 0 <= col < self._nx):
                return False
            valid = bool(pose_valid_masks[heading][row, col])
            pose_valid_cache[state] = bool(valid)
            return bool(valid)

        rotation_valid_cache: dict[
            tuple[tuple[int, int, int], tuple[int, int, int]], bool
        ] = {}

        def transition_valid(
            current: tuple[int, int, int],
            nxt: tuple[int, int, int],
        ) -> bool:
            key = (current, nxt)
            cached = rotation_valid_cache.get(key)
            if cached is not None:
                return cached
            row, col = current[:2]
            if current[:2] != nxt[:2]:
                drow = int(nxt[0] - current[0])
                dcol = int(nxt[1] - current[1])
                mask = translation_valid_masks[(current[2], drow, dcol)]
                valid = bool(mask[row, col])
            else:
                raw_heading_delta = (int(nxt[2]) - int(current[2])) % bins
                turn_direction = 1 if raw_heading_delta == 1 else -1
                mask = rotation_valid_masks[(current[2], turn_direction)]
                valid = bool(mask[row, col])
            rotation_valid_cache[key] = bool(valid)
            return bool(valid)

        goal_heading = int(round(float(final_yaw) / angle_step)) % bins
        goal_pose = (int(goal_cell[0]), int(goal_cell[1]), int(goal_heading))
        if not pose_valid(goal_pose):
            self.last_path_metrics["failure_reason"] = "invalid_goal_pose"
            return None

        # The fourth state component tracks omni-directional adjustment used
        # since the last body rotation.  It prevents a sequence of individually
        # short lateral/diagonal steps from becoming a long sideways route.
        max_adjust_units = max(
            0,
            int(math.floor(float(max_omni_adjust_distance) / self.resolution + 1e-9)),
        )
        State = tuple[int, int, int, int]
        open_heap: list[tuple[float, float, State]] = []
        g_score: dict[State, float] = {}
        came_from: dict[State, State] = {}
        # Distant reset sampling may choose any collision-free initial heading,
        # while an online local approach must preserve the measured chassis
        # heading at hand-off.  Quantize that measured yaw to the lattice and
        # let the caller validate the small exact-to-lattice rotation sweep.
        start_headings = (
            [int(round(float(start_yaw) / angle_step)) % bins]
            if start_yaw is not None
            else list(range(bins))
        )
        for heading in start_headings:
            state = (int(start_cell[0]), int(start_cell[1]), int(heading), 0)
            if not pose_valid(state[:3]):
                continue
            g_score[state] = 0.0
            heuristic = float(
                math.hypot(
                    state[0] - goal_pose[0],
                    state[1] - goal_pose[1],
                )
                * self.resolution
            )
            heappush(
                open_heap,
                (float(heuristic_weight) * heuristic, 0.0, state),
            )
        if not open_heap:
            self.last_path_metrics["failure_reason"] = "invalid_start_pose"
            return None

        expansions = 0
        reached = False
        closed: set[State] = set()
        while (
            open_heap
            and expansions < int(max_expansions)
            and (deadline is None or time.monotonic() < float(deadline))
        ):
            _priority, current_g, current = heappop(open_heap)
            if current in closed:
                continue
            if current_g > g_score.get(current, float("inf")) + 1e-9:
                continue
            closed.add(current)
            if current[:3] == goal_pose:
                reached = True
                break
            expansions += 1
            row, col, heading, adjust_units = current
            yaw = float(heading) * angle_step
            neighbors: list[tuple[State, float]] = [
                ((row, col, (heading - 1) % bins, 0), float(turn_cost)),
                ((row, col, (heading + 1) % bins, 0), float(turn_cost)),
            ]
            forward = np.asarray((math.cos(yaw), math.sin(yaw)), dtype=float)
            for drow, dcol, distance_scale in _ASTRA_NEIGHBORS_8:
                direction_xy = np.asarray((float(dcol), -float(drow)), dtype=float)
                direction_xy /= max(float(np.linalg.norm(direction_xy)), 1e-9)
                alignment = float(
                    np.clip(np.dot(forward, direction_xy), -1.0, 1.0)
                )
                is_longitudinal = abs(alignment) >= math.cos(math.radians(22.5))
                next_adjust_units = int(adjust_units)
                if is_longitudinal:
                    motion_penalty = 1.0 if alignment > 0.0 else 1.15
                else:
                    adjustment_units = max(1, int(math.ceil(float(distance_scale))))
                    next_adjust_units += adjustment_units
                    if next_adjust_units > max_adjust_units:
                        continue
                    motion_penalty = 1.5
                neighbors.append(
                    (
                        (row + drow, col + dcol, heading, next_adjust_units),
                        self.resolution * float(distance_scale) * motion_penalty,
                    )
                )
            for nxt, step_cost in neighbors:
                if (
                    nxt in closed
                    or not pose_valid(nxt[:3])
                    or not transition_valid(current[:3], nxt[:3])
                ):
                    continue
                next_row, next_col = nxt[:2]
                clearance = float(center_clearance_grid[next_row, next_col])
                shortage = max(0.0, preferred - float(clearance))
                clearance_penalty = (
                    float(clearance_cost_weight)
                    * shortage
                    / max(preferred, 1e-6)
                )
                tentative = current_g + float(step_cost) * (
                    1.0 + clearance_penalty
                )
                if tentative + 1e-9 >= g_score.get(nxt, float("inf")):
                    continue
                g_score[nxt] = tentative
                came_from[nxt] = current
                heuristic = float(
                    math.hypot(
                        nxt[0] - goal_pose[0],
                        nxt[1] - goal_pose[1],
                    )
                    * self.resolution
                )
                heappush(
                    open_heap,
                    (
                        tentative + float(heuristic_weight) * heuristic,
                        tentative,
                        nxt,
                    ),
                )
        if not reached:
            failure_reason = (
                "se2_timeout"
                if deadline is not None and time.monotonic() >= float(deadline)
                else "se2_astar_exhausted"
            )
            self.last_path_metrics.update(
                {"failure_reason": failure_reason, "expansions": expansions}
            )
            return None

        goal_states = [state for state in g_score if state[:3] == goal_pose]
        if not goal_states:
            self.last_path_metrics["failure_reason"] = "goal_state_missing"
            return None
        states = [min(goal_states, key=g_score.__getitem__)]
        while states[-1] not in g_score or g_score[states[-1]] > 1e-9:
            parent = came_from.get(states[-1])
            if parent is None:
                self.last_path_metrics["failure_reason"] = "parent_missing"
                return None
            states.append(parent)
        states.reverse()
        raw_state_count = len(states)
        omni_adjust_distance = 0.0
        max_omni_adjust_run = 0.0
        current_omni_adjust_run = 0.0
        for begin, end in zip(states, states[1:]):
            if begin[:2] == end[:2]:
                current_omni_adjust_run = 0.0
                continue
            yaw = float(begin[2]) * angle_step
            delta_xy = np.asarray(
                (float(end[1] - begin[1]), float(-(end[0] - begin[0]))),
                dtype=float,
            )
            distance = float(np.linalg.norm(delta_xy) * self.resolution)
            direction = delta_xy / max(float(np.linalg.norm(delta_xy)), 1e-9)
            alignment = float(np.dot((math.cos(yaw), math.sin(yaw)), direction))
            if abs(alignment) < math.cos(math.radians(22.5)):
                omni_adjust_distance += distance
                current_omni_adjust_run += distance
                max_omni_adjust_run = max(
                    max_omni_adjust_run, current_omni_adjust_run
                )
        compact_states = [states[0]]
        for index in range(1, len(states) - 1):
            previous = compact_states[-1]
            current = states[index]
            following = states[index + 1]
            same_heading = previous[2] == current[2] == following[2]
            first_delta = np.asarray(current[:2]) - np.asarray(previous[:2])
            second_delta = np.asarray(following[:2]) - np.asarray(current[:2])
            same_translation = (
                bool(np.any(first_delta))
                and bool(np.any(second_delta))
                and int(first_delta[0] * second_delta[1])
                == int(first_delta[1] * second_delta[0])
                and int(np.dot(first_delta, second_delta)) > 0
            )
            if same_heading and same_translation:
                continue
            compact_states.append(current)
        compact_states.append(states[-1])
        states = compact_states
        points = [self._cell_to_point((row, col)) for row, col, _, _ in states]
        path_yaw = [float(heading) * angle_step for _, _, heading, _ in states]
        if len(points) < 2:
            self.last_path_metrics["failure_reason"] = "empty_translation_path"
            return None
        points[0] = start.copy()
        points[-1] = goal.copy()
        self.last_se2_path_yaw = path_yaw
        self.last_path_metrics.update(
            {
                "success": True,
                "expansions": int(expansions),
                "raw_state_count": int(raw_state_count),
                "omni_adjust_distance_m": float(omni_adjust_distance),
                "max_consecutive_omni_adjust_distance_m": float(
                    max_omni_adjust_run
                ),
                "state_count": int(len(states)),
                "waypoint_count": int(len(points)),
                "path_length_m": float(
                    sum(
                        np.linalg.norm(end - begin)
                        for begin, end in zip(points, points[1:])
                    )
                ),
                "pose_validity_cache_size": int(len(pose_valid_cache)),
                "rotation_validity_cache_size": int(
                    len(rotation_valid_cache)
                ),
            }
        )
        return points

    def _plan_path_astra_exact(
        self,
        start_xy: Sequence[float] | np.ndarray,
        goal_xy: Sequence[float] | np.ndarray,
        *,
        hard_clearance_margin: float,
        preferred_clearance_margin: float,
        clearance_weight: float,
        heuristic_weight: float,
        snap_radius: float,
        max_expansions: int,
    ) -> list[np.ndarray] | None:
        """Port of AstraNavSim's OccupancyGridGlobalPlanner.plan()."""
        start = np.asarray(start_xy, dtype=float)[:2]
        goal = np.asarray(goal_xy, dtype=float)[:2]
        hard = max(0.0, float(hard_clearance_margin))
        preferred = max(hard, float(preferred_clearance_margin))

        free_mask = self._astra_free_mask()
        traversable = self._astra_traversable_mask(free_mask, hard)
        preferred_mask = self._astra_traversable_mask(free_mask, preferred)
        clearance_m = _astra_clearance_distance_m(
            free_mask,
            scale=self.resolution,
        )
        start_cell = self._nearest_valid_cell(
            start,
            traversable,
            tolerance=float(snap_radius),
        )
        goal_cell = self._nearest_valid_cell(
            goal,
            traversable,
            tolerance=float(snap_radius),
        )
        self.last_path_metrics = {
            "planner": "astranavsim_occupancy_grid_global_planner",
            "implementation": "direct_port",
            "navigation_source": self.navigation_source,
            "grid_resolution": float(self.resolution),
            "hard_clearance_m": float(hard),
            "preferred_clearance_m": float(preferred),
            "clearance_weight": float(clearance_weight),
            "heuristic_weight": float(heuristic_weight),
            "snap_radius_m": float(snap_radius),
            "simplify_path": True,
            "exact_dynamic_clearance": bool(getattr(self, "exact_dynamic_clearance", False)),
        }
        if start_cell is None or goal_cell is None:
            self.last_path_metrics["failure_reason"] = (
                "invalid_start" if start_cell is None else "invalid_goal"
            )
            return None

        height, width = traversable.shape
        g_score = np.full((height, width), np.inf, dtype=np.float64)
        parent_row = np.full((height, width), -1, dtype=np.int32)
        parent_col = np.full((height, width), -1, dtype=np.int32)
        closed = np.zeros((height, width), dtype=bool)
        g_score[start_cell] = 0.0
        open_heap: list[tuple[float, float, int, int]] = []

        def heuristic(cell: tuple[int, int]) -> float:
            return (
                float(heuristic_weight)
                * math.hypot(
                    float(cell[0] - goal_cell[0]),
                    float(cell[1] - goal_cell[1]),
                )
                * self.resolution
            )

        heappush(
            open_heap,
            (heuristic(start_cell), 0.0, int(start_cell[0]), int(start_cell[1])),
        )
        expansions = 0
        reached = False
        while open_heap and expansions < int(max_expansions):
            _priority, current_g, row, col = heappop(open_heap)
            if closed[row, col] or current_g > g_score[row, col]:
                continue
            if (row, col) == goal_cell:
                reached = True
                break
            closed[row, col] = True
            expansions += 1
            for drow, dcol, neighbor_cost in _ASTRA_NEIGHBORS_8:
                next_row, next_col = row + drow, col + dcol
                if (
                    not (0 <= next_row < height and 0 <= next_col < width)
                    or closed[next_row, next_col]
                    or not traversable[next_row, next_col]
                ):
                    continue
                movement = float(neighbor_cost) * self.resolution
                clearance = float(clearance_m[next_row, next_col])
                shortage = max(0.0, preferred - clearance)
                penalty = (
                    float(clearance_weight)
                    * shortage
                    / max(preferred, 1e-6)
                )
                tentative = current_g + movement * (1.0 + penalty)
                if tentative >= g_score[next_row, next_col]:
                    continue
                g_score[next_row, next_col] = tentative
                parent_row[next_row, next_col] = row
                parent_col[next_row, next_col] = col
                heappush(
                    open_heap,
                    (
                        tentative + heuristic((next_row, next_col)),
                        tentative,
                        int(next_row),
                        int(next_col),
                    ),
                )
        if not reached:
            self.last_path_metrics.update(
                {"failure_reason": "astar_exhausted", "expansions": expansions}
            )
            return None

        cells = [goal_cell]
        while cells[-1] != start_cell:
            row, col = cells[-1]
            previous = (int(parent_row[row, col]), int(parent_col[row, col]))
            if previous[0] < 0 or previous[1] < 0:
                self.last_path_metrics["failure_reason"] = "parent_missing"
                return None
            cells.append(previous)
        cells.reverse()

        simplified = [cells[0]]
        start_index = 0
        while start_index < len(cells) - 1:
            end_index = len(cells) - 1
            while end_index > start_index + 1:
                line = _bresenham_cells(cells[start_index], cells[end_index])
                if all(traversable[cell] for cell in line) and all(
                    preferred_mask[cell] for cell in line
                ):
                    break
                end_index -= 1
            simplified.append(cells[end_index])
            start_index = end_index
        points = [self._cell_to_point(cell) for cell in simplified]
        self.last_path_metrics.update(
            {
                "success": True,
                "expansions": int(expansions),
                "raw_waypoint_count": len(cells),
                "waypoint_count": len(points),
                "path_length_m": float(
                    sum(
                        np.linalg.norm(points[index + 1] - points[index])
                        for index in range(len(points) - 1)
                    )
                ),
            }
        )
        return points

    def line_of_sight(
        self,
        start_xyz: Sequence[float] | np.ndarray,
        goal_xyz: Sequence[float] | np.ndarray,
        *,
        tolerance: float = 0.05,
    ) -> tuple[bool, dict[str, Any]]:
        start = np.asarray(start_xyz, dtype=float)[:3]
        goal = np.asarray(goal_xyz, dtype=float)[:3]
        delta = goal - start
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-8:
            return True, {"ray_distance_m": 0.0, "hit_distance_m": None}
        direction = delta / distance
        geom_id = np.asarray([-1], dtype=np.int32)
        hit_distance = float(
            mujoco.mj_ray(
                self._model,
                self._data,
                start,
                direction,
                None,
                1,
                -1,
                geom_id,
            )
        )
        visible = hit_distance < 0.0 or hit_distance >= distance - float(tolerance)
        hit_name = (
            mujoco.mj_id2name(
                self._model,
                mujoco.mjtObj.mjOBJ_GEOM,
                int(geom_id[0]),
            )
            if int(geom_id[0]) >= 0
            else None
        )
        return visible, {
            "method": "mujoco_exact_mesh_ray",
            "ray_distance_m": distance,
            "hit_distance_m": hit_distance if hit_distance >= 0.0 else None,
            "hit_geom_id": int(geom_id[0]),
            "hit_geom_name": hit_name,
        }

    def debug_grid(
        self,
        *,
        footprint_radius: float,
        obstacle_clearance: float = 0.05,
    ) -> dict[str, Any]:
        valid_image = self._valid_grid(
            float(footprint_radius) + float(obstacle_clearance)
        )
        # PickV0 debug maps use [x, y] with y ascending from grid_min.
        free_xy = np.flipud(valid_image).T
        return {
            "free_grid": free_xy,
            "clearance_grid": np.flipud(self._static_clearance).T,
            "grid_min": self._world_min_xy.copy(),
            "grid_res": float(self.resolution),
            "navigation_source": self.navigation_source,
        }


__all__ = ["MujocoTraversabilityGrid"]
