from __future__ import annotations

import json
import math
from copy import deepcopy
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow.parquet as pq
from long_horizon_vla.runtime.pick_success import frozen_distractors
from long_horizon_vla.utils.physics_snapshot_io import SnapshotReaderHDF5

from long_horizon_vla.env.momanip_env import MomanipSceneEnv
from long_horizon_vla.utils.momanip_pair_retention import CLUTTER_TASK_VERSIONS, VLN_CLUTTER_TASK_VERSIONS
from long_horizon_vla.task.common import FurnitureSurfaceSampler
from long_horizon_vla.task.momanip import MomanipPickV0Task
from long_horizon_vla.task.momanip.momanip_clutter_layout import (
    ClutterObjectPlacement,
    ClutterPlatformPlacement,
)


_TRAIN_EXACT_CONTRACT_FORMAT = "momanip_train_exact_restored"
_SOURCE_STATE_CONTRACT_FORMATS = {_TRAIN_EXACT_CONTRACT_FORMAT, "momanip_v06_source_first_non_settle_v1", "momanip_v149_source_first_non_settle_v1"}
_V125_ACTION_PROTOCOL_FORMAT = "momanip_v125_measured_delta_execution_v2"
_V149_ACTION_PROTOCOL_FORMAT = "momanip_v149_measured_delta_execution_v1"
_TRAINING_ACTION_PROTOCOL_CACHE: dict[tuple[str, int, str | None], dict[str, Any]] = {}


@dataclass(frozen=True)
class MomanipDatasetEpisode:
    dataset_root: Path
    episode_index: int
    metadata: dict[str, Any]

    @property
    def episode_name(self) -> str:
        return f"episode_{self.episode_index:06d}"

    @property
    def extra_root(self) -> Path:
        return self.dataset_root / "extras" / self.episode_name

    @property
    def episode_init(self) -> dict[str, Any]:
        return self.metadata["episode_init"]

    @property
    def episode_uuid(self) -> str | None:
        value = self.metadata.get("episode_uuid")
        return str(value) if value is not None else None

    @property
    def evaluation_contract(self) -> dict[str, Any]:
        value = self.metadata.get("evaluation_contract") or {}
        if not isinstance(value, dict):
            raise ValueError(
                f"Invalid evaluation contract in {self.episode_name}"
            )
        if value and value.get("format") not in _SOURCE_STATE_CONTRACT_FORMATS:
            raise ValueError(
                f"Unsupported evaluation contract in {self.episode_name}: "
                f"{value.get('format')!r}"
            )
        return value

    @property
    def evaluation_contract_format(self) -> str | None:
        value = self.evaluation_contract.get("format")
        return str(value) if value is not None else None

    @property
    def training_source_episode_index(self) -> int | None:
        value = self.evaluation_contract.get("source_episode_index")
        return int(value) if value is not None else None

    @property
    def data_path(self) -> Path:
        info_path = self.dataset_root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(
                f"Dataset metadata is missing for {self.episode_name}: {info_path}"
            )
        info = json.loads(info_path.read_text(encoding="utf-8"))
        chunk_size = int(info["chunks_size"])
        if chunk_size <= 0:
            raise ValueError(f"Invalid chunks_size in {info_path}: {chunk_size}")
        data_template = str(info["data_path"])
        relative_path = data_template.format(
            episode_chunk=self.episode_index // chunk_size,
            episode_index=self.episode_index,
        )
        data_path = self.dataset_root / relative_path
        if not data_path.is_file():
            raise FileNotFoundError(
                f"Dataset table is missing for {self.episode_name}: {data_path}"
            )
        return data_path

    def first_non_settle_frame(self) -> int:
        phases = pq.read_table(self.data_path, columns=["phase"])["phase"].to_pylist()
        for frame_index, phase in enumerate(phases):
            if str(phase).strip().lower() != "settle":
                contract = self.evaluation_contract
                if contract:
                    expected_frame = int(contract["source_snapshot_index"])
                    expected_phase = str(contract["source_phase"]).strip().lower()
                    if expected_frame != frame_index or expected_phase != str(
                        phase
                    ).strip().lower():
                        raise RuntimeError(
                            "Train-exact contract does not match source parquet for "
                            f"{self.episode_name}: contract=({expected_frame}, "
                            f"{expected_phase!r}), source=({frame_index}, {phase!r})"
                        )
                return frame_index
        raise RuntimeError(
            f"{self.episode_name} has no non-settle frame in {self.data_path}"
        )

    def source_model_state(self, schema: str) -> np.ndarray | None:
        """Return the exact pre-normalization state in the train-exact contract."""
        contract = self.evaluation_contract
        if not contract:
            return None
        states = contract.get("source_model_states")
        names_by_schema = contract.get("source_model_state_names")
        if not isinstance(states, dict) or not isinstance(names_by_schema, dict):
            raise ValueError(
                f"Incomplete train-exact state contract: {self.episode_name}"
            )
        value = np.asarray(states.get(schema), dtype=np.float32)
        names = names_by_schema.get(schema)
        if not isinstance(names, list) or value.shape != (len(names),):
            raise ValueError(
                f"Invalid {schema} source model state in {self.episode_name}: "
                f"shape={value.shape}, names={names!r}"
            )
        if not np.isfinite(value).all():
            raise ValueError(
                f"Non-finite {schema} source model state in {self.episode_name}"
            )
        return value

    def source_base_velocity(self, frame_index: int) -> np.ndarray:
        """Compute the training-time body velocity for a full dataset episode."""
        if frame_index <= 0:
            return np.zeros(3, dtype=np.float32)
        info = json.loads(
            (self.dataset_root / "meta/info.json").read_text(encoding="utf-8")
        )
        joint_names = [
            str(value)
            for value in info["features"]["observation.state"]["names"]["axes"]
        ]
        indices = {name: index for index, name in enumerate(joint_names)}
        required = ("omni_chassis_x", "omni_chassis_y", "omni_chassis_yaw")
        missing = [name for name in required if name not in indices]
        if missing:
            raise KeyError(f"Source state has no base fields: {missing}")
        table = pq.read_table(
            self.data_path,
            columns=["observation.state", "timestamp"],
        )
        if frame_index >= len(table):
            raise IndexError(
                f"Source frame {frame_index} is outside {self.episode_name}"
            )
        previous = np.asarray(
            table["observation.state"][frame_index - 1].as_py(), dtype=np.float64
        )
        current = np.asarray(
            table["observation.state"][frame_index].as_py(), dtype=np.float64
        )
        dt = max(
            float(table["timestamp"][frame_index].as_py())
            - float(table["timestamp"][frame_index - 1].as_py()),
            1e-6,
        )
        x, y, yaw = (indices[name] for name in required)
        world_vx = (current[x] - previous[x]) / dt
        world_vy = (current[y] - previous[y]) / dt
        current_yaw = float(current[yaw])
        yaw_delta = (
            float(current[yaw] - previous[yaw]) + math.pi
        ) % (2.0 * math.pi) - math.pi
        value = np.asarray(
            [
                math.cos(current_yaw) * world_vx
                + math.sin(current_yaw) * world_vy,
                -math.sin(current_yaw) * world_vx
                + math.cos(current_yaw) * world_vy,
                yaw_delta / dt,
            ],
            dtype=np.float32,
        )
        if not np.isfinite(value).all():
            raise ValueError(
                f"Non-finite source base velocity in {self.episode_name}"
            )
        return value

    @property
    def source_state_urdf_sha256(self) -> str | None:
        value = self.evaluation_contract.get("source_state_urdf_sha256")
        return str(value) if value is not None else None

    @property
    def training_render_protocol(self) -> dict[str, Any] | None:
        value = self.evaluation_contract.get("training_render_protocol")
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(
                f"Invalid training_render_protocol in {self.episode_name}"
            )
        return value

    def training_action_protocol(self) -> dict[str, Any]:
        """Return and validate the source execution contract used by v1.2.5.

        Full exported episodes retain the 40 Hz planner-command stream. The
        unified train-exact contract also freezes the validated result so that
        launch-time and runtime checks use one canonical record.
        """
        cache_key = (str(self.dataset_root), self.episode_index, self.episode_uuid)
        cached = _TRAINING_ACTION_PROTOCOL_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
        frozen = self.evaluation_contract.get("training_action_protocol")
        if frozen is not None:
            if not isinstance(frozen, dict):
                raise ValueError(
                    f"Invalid training_action_protocol in {self.episode_name}"
                )
            self._validate_training_action_protocol(frozen)
            _TRAINING_ACTION_PROTOCOL_CACHE[cache_key] = dict(frozen)
            return dict(frozen)

        planner = self.metadata.get("planner_commands") or {}
        if not isinstance(planner, dict):
            raise ValueError(
                f"Invalid planner_commands metadata in {self.episode_name}"
            )
        command_file = str((planner.get("files") or {}).get("commands", "")).strip()
        command_path = self.extra_root / command_file
        if not command_file or not command_path.is_file():
            raise FileNotFoundError(
                "Dataset episode does not contain the planner-command stream "
                f"needed to prove its action protocol: {self.episode_name}"
            )

        phase_counts: dict[str, int] = {}
        transition_command_count = 0
        transition_world_poses: list[tuple[np.ndarray, float]] = []
        vln_metadata: list[dict[str, Any]] = []
        base_nav_metadata: list[dict[str, Any]] = []
        with h5py.File(command_path, "r") as root:
            try:
                commands = root["agent_command/agent_commands_binary"]
            except KeyError as error:
                raise KeyError(
                    f"Missing planner command group in {command_path}"
                ) from error
            keys = sorted(
                commands,
                key=lambda key: int(str(key).rsplit("_", 1)[-1]),
            )
            for key in keys:
                try:
                    encoded = commands[key]["metadata"][()]
                except KeyError as error:
                    raise KeyError(
                        f"Planner command has no metadata: {command_path}:{key}"
                    ) from error
                if isinstance(encoded, bytes):
                    encoded = encoded.decode("utf-8")
                metadata = json.loads(str(encoded))
                if not isinstance(metadata, dict):
                    raise ValueError(
                        f"Invalid planner metadata: {command_path}:{key}"
                    )
                phase = str(metadata.get("phase", "")).strip().lower()
                phase_counts[phase] = phase_counts.get(phase, 0) + 1
                if phase == "vln_nav":
                    vln_metadata.append(metadata)
                    if bool(metadata.get("vln_transition_stage_complete", False)):
                        transition_command_count += 1
                        encoded_command = commands[key]["command"][()]
                        if isinstance(encoded_command, bytes):
                            encoded_command = encoded_command.decode("utf-8")
                        command = json.loads(str(encoded_command))
                        rigid_body_states = command.get("rigid_body_states", [])
                        matching_states = []
                        for item in rigid_body_states:
                            data = item.get("data", item) if isinstance(item, dict) else {}
                            if data.get("name") == "omni_chassis_base_link":
                                matching_states.append(data)
                        if len(matching_states) != 1:
                            raise ValueError(
                                "VLN transition command must contain exactly one "
                                "omni_chassis_base_link target: "
                                f"{command_path}:{key}"
                            )
                        state = matching_states[0]
                        position = np.asarray(state.get("position"), dtype=np.float64)
                        quaternion = np.asarray(
                            state.get("orientation"), dtype=np.float64
                        )
                        if (
                            position.shape != (3,)
                            or quaternion.shape != (4,)
                            or not np.isfinite(position).all()
                            or not np.isfinite(quaternion).all()
                        ):
                            raise ValueError(
                                "Invalid VLN transition world pose: "
                                f"{command_path}:{key}"
                            )
                        qx, qy, qz, qw = quaternion
                        yaw = float(
                            math.atan2(
                                2.0 * (qw * qz + qx * qy),
                                1.0 - 2.0 * (qy * qy + qz * qz),
                            )
                        )
                        metadata_xy_value = metadata.get("vln_transition_xy")
                        if metadata_xy_value is not None:
                            metadata_xy = np.asarray(
                                metadata_xy_value, dtype=np.float64
                            )
                            if (
                                metadata_xy.shape != (2,)
                                or not np.allclose(
                                    metadata_xy,
                                    position[:2],
                                    rtol=0.0,
                                    atol=1e-5,
                                )
                            ):
                                raise ValueError(
                                    "VLN transition metadata/command world coordinates "
                                    f"do not match: {command_path}:{key}"
                                )
                        transition_world_poses.append((position[:2].copy(), yaw))
                elif phase == "base_nav":
                    base_nav_metadata.append(metadata)

        if not vln_metadata:
            raise ValueError(
                "v1.2.5 action protocol requires vln_nav "
                f"commands: {self.episode_name}, phases={phase_counts}"
            )
        if len(transition_world_poses) != 1:
            raise ValueError(
                "v1.2.5 action protocol requires exactly one world-frame VLN "
                f"transition pose: {self.episode_name}, found={len(transition_world_poses)}"
            )
        transition_world_xy, transition_world_yaw = transition_world_poses[0]
        protocol = {
            "format": self.action_protocol_format,
            "observation_fps": float(planner.get("observation_fps", float("nan"))),
            "observation_record_dt_s": float(
                planner.get("observation_record_dt_s", float("nan"))
            ),
            "control_hz": float(planner.get("command_hz", float("nan"))),
            "control_dt_s": float(planner.get("control_dt_s", float("nan"))),
            "commands_per_record_frame": float(
                planner.get("commands_per_record_frame", float("nan"))
            ),
            "vln_command_count": len(vln_metadata),
            "vln_transition_command_count": transition_command_count,
            "vln_transition_world_xy": transition_world_xy.tolist(),
            "vln_transition_world_yaw_rad": transition_world_yaw,
            "vln_kinematic_chassis_pose": all(
                bool(value.get("kinematic_chassis_pose", False))
                for value in vln_metadata
            ),
            "vln_ghost_navigation": all(
                bool(value.get("vln_ghost_navigation", False))
                for value in vln_metadata
            ),
            "vln_lock_non_chassis_joints": all(
                bool(value.get("lock_non_chassis_joints", False))
                for value in vln_metadata
            ),
            "base_nav_command_count": len(base_nav_metadata),
            "base_nav_kinematic_chassis_pose": (
                all(
                    bool(value.get("kinematic_chassis_pose", False))
                    for value in base_nav_metadata
                )
                if base_nav_metadata
                else None
            ),
            "base_nav_ghost_navigation": any(
                bool(value.get("vln_ghost_navigation", False))
                for value in base_nav_metadata
            ),
        }
        self._validate_training_action_protocol(protocol)
        _TRAINING_ACTION_PROTOCOL_CACHE[cache_key] = dict(protocol)
        return protocol

    @property
    def action_protocol_format(self) -> str:
        return (_V149_ACTION_PROTOCOL_FORMAT
                if self.episode_init.get("task_version") in VLN_CLUTTER_TASK_VERSIONS
                else _V125_ACTION_PROTOCOL_FORMAT)

    def _validate_training_action_protocol(self, value: dict[str, Any]) -> None:
        if value.get("format") != self.action_protocol_format:
            raise ValueError(
                f"Unsupported training action protocol for {self.episode_name}: "
                f"{value.get('format')!r}"
            )
        expected_numbers = {
            "observation_fps": 20.0,
            "observation_record_dt_s": 0.05,
            "control_hz": 40.0,
            "control_dt_s": 0.025,
            "commands_per_record_frame": 2.0,
            "vln_transition_command_count": 1.0,
        }
        mismatched = {
            key: value.get(key)
            for key, expected in expected_numbers.items()
            if not np.isclose(
                float(value.get(key, float("nan"))),
                expected,
                rtol=0.0,
                atol=1e-9,
            )
        }
        required_true = (
            "vln_kinematic_chassis_pose",
            "vln_ghost_navigation",
            "vln_lock_non_chassis_joints",
        )
        invalid_flags = [key for key in required_true if value.get(key) is not True]
        transition_world_xy = np.asarray(
            value.get("vln_transition_world_xy"), dtype=np.float64
        )
        transition_world_yaw = float(
            value.get("vln_transition_world_yaw_rad", float("nan"))
        )
        if (
            transition_world_xy.shape != (2,)
            or not np.isfinite(transition_world_xy).all()
            or not np.isfinite(transition_world_yaw)
        ):
            invalid_flags.append("vln_transition_world_pose")
        if (
            int(value.get("base_nav_command_count", 0)) > 0
            and value.get("base_nav_kinematic_chassis_pose") is not (
                self.action_protocol_format == _V125_ACTION_PROTOCOL_FORMAT
            )
        ):
            invalid_flags.append("base_nav_kinematic_chassis_pose")
        if value.get("base_nav_ghost_navigation") is not False:
            invalid_flags.append("base_nav_ghost_navigation")
        if int(value.get("vln_command_count", 0)) <= 0:
            invalid_flags.append("vln_command_count")
        if mismatched or invalid_flags:
            raise ValueError(
                "Source action protocol does not match the recorded task version "
                f"for {self.episode_name}: numeric={mismatched}, "
                f"flags={invalid_flags}, protocol={value!r}"
            )

    def load_snapshot(self, index: int = 0) -> Any:
        snapshot_path = self.extra_root / "physics.h5"
        reader = SnapshotReaderHDF5(snapshot_path)
        try:
            return reader.get(index)
        finally:
            reader.close()

    def load_initial_snapshot(self) -> Any:
        return self.load_snapshot(0)


def load_dataset_episodes(
    dataset_root: Path, episode_indices: Iterable[int]
) -> list[MomanipDatasetEpisode]:
    root = dataset_root.expanduser().resolve()
    episodes: list[MomanipDatasetEpisode] = []
    for episode_index in episode_indices:
        if episode_index < 0:
            raise ValueError(f"Episode index must be non-negative: {episode_index}")
        episode_name = f"episode_{episode_index:06d}"
        extra_root = root / "extras" / episode_name
        metadata_path = extra_root / "ep_meta.json"
        snapshot_path = extra_root / "physics.h5"
        missing = [
            path
            for path in (metadata_path, snapshot_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Dataset episode {episode_name} is incomplete; missing: {missing}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "episode_init" not in metadata:
            raise KeyError(f"{metadata_path} does not contain episode_init")
        contract_path = extra_root / "evaluation_contract.json"
        if contract_path.is_file():
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if not isinstance(contract, dict):
                raise ValueError(f"Invalid evaluation contract: {contract_path}")
            if contract.get("format") not in _SOURCE_STATE_CONTRACT_FORMATS:
                raise ValueError(
                    f"Unsupported evaluation contract in {contract_path}: "
                    f"{contract.get('format')!r}"
                )
            if (
                int(contract.get("source_episode_index", -1)) != episode_index
                or str(contract.get("episode_uuid", ""))
                != str(metadata.get("episode_uuid", ""))
            ):
                raise ValueError(
                    f"Evaluation contract identity mismatch: {contract_path}"
                )
            metadata["evaluation_contract"] = contract
        episodes.append(
            MomanipDatasetEpisode(
                dataset_root=root,
                episode_index=episode_index,
                metadata=metadata,
            )
        )
    if not episodes:
        raise ValueError("At least one dataset episode is required")
    return episodes


def validate_dataset_scene_config(
    episodes: Iterable[MomanipDatasetEpisode], scene_config_path: Path
) -> str:
    """Reject exact-reset evaluations that silently load another scene."""
    episode_list = list(episodes)
    scenes = {
        str(episode.metadata.get("scene", "")).strip()
        for episode in episode_list
    }
    if "" in scenes:
        raise KeyError("Dataset episode metadata is missing the scene name")
    if len(scenes) != 1:
        raise ValueError(
            "One evaluator process cannot load episodes from multiple scenes: "
            f"{sorted(scenes)}"
        )
    expected_scene = next(iter(scenes))
    payload = json.loads(
        scene_config_path.expanduser().resolve().read_text(encoding="utf-8")
    )
    configured_name = str(payload.get("name", "")).strip()
    if expected_scene not in configured_name:
        raise ValueError(
            "Dataset/scene-config mismatch: "
            f"dataset scene={expected_scene!r}, configured scene "
            f"name={configured_name!r}, "
            f"path={scene_config_path}"
        )
    return expected_scene


def dataset_asset_selection(
    episodes: Iterable[MomanipDatasetEpisode],
) -> tuple[set[str], set[str]]:
    object_ids: set[str] = set()
    platform_prims: set[str] = set()
    for episode in episodes:
        episode_init = episode.episode_init
        objects = list(episode_init.get("objects", []))
        target = next(
            (value for value in objects if value.get("is_target", False)),
            None,
        )
        if target is None:
            raise KeyError(f"{episode.episode_name} episode_init has no target object")
        object_ids.update(str(value["object_id"]) for value in objects)
        active_platform = episode_init.get("active_platform")
        if not active_platform or not active_platform.get("prim_path"):
            raise KeyError(f"{episode.episode_name} has no active platform prim_path")
        platform_prims.add(str(active_platform["prim_path"]))
        platform_prims.update(
            str(value["prim_path"])
            for value in episode_init.get("platforms", [])
            if value.get("prim_path")
        )
    return object_ids, platform_prims


def prepare_dataset_episode(
    task: MomanipPickV0Task,
    episode: MomanipDatasetEpisode,
) -> None:
    """Select dataset-owned task entities before resetting from its snapshot."""
    episode_init = episode.episode_init
    objects = list(episode_init.get("objects", []))
    target_object = next(
        (value for value in objects if value.get("is_target", False)), None
    )
    if target_object is None:
        raise KeyError(f"{episode.episode_name} episode_init has no target object")
    target_prim_path = str(target_object["prim_path"])
    distractor = next(
        (value for value in objects if not value.get("is_target", False)), None
    )
    platform = dict(episode_init["active_platform"])
    platform_prim_path = str(platform["prim_path"])
    if target_prim_path not in task._spec_by_prim:
        raise KeyError(f"Target is not configured in the task: {target_prim_path}")
    if platform_prim_path not in task._platform_spec_by_prim:
        raise KeyError(f"Platform is not configured in the task: {platform_prim_path}")

    task._target_prim_path = target_prim_path
    is_v0_6 = episode_init.get("task_version") in CLUTTER_TASK_VERSIONS
    task._distractor_prim_path = (
        None
        if is_v0_6
        else (str(distractor["prim_path"]) if distractor is not None else None)
    )
    task._active_platform_spec = task._platform_spec_by_prim[platform_prim_path]
    if is_v0_6:
        allowed_tasks = (
            {"momanip_pick_v0_6", "momanip_vln_pick_v1_4"}
            if episode_init.get("task_version") in VLN_CLUTTER_TASK_VERSIONS
            else {"momanip_pick_v0_6"}
        )
        if getattr(task, "name", None) not in allowed_tasks:
            raise ValueError(
                f"{episode_init.get('task_version')} dataset episodes require a task in {sorted(allowed_tasks)}"
            )
        platform_payloads = list(episode_init.get("platforms", []))
        context_payloads = [
            value
            for value in platform_payloads
            if value.get("role") == "context"
        ]
        missing_context_platforms = sorted(
            str(value.get("prim_path"))
            for value in context_payloads
            if str(value.get("prim_path")) not in task._platform_spec_by_prim
        )
        missing_clutter_objects = sorted(
            str(value.get("prim_path"))
            for value in objects
            if not value.get("is_target", False)
            and str(value.get("prim_path")) not in task._spec_by_prim
        )
        if missing_context_platforms or missing_clutter_objects:
            raise KeyError(
                "pick_v0.6 dataset assets are not configured in the task: "
                f"platforms={missing_context_platforms}, "
                f"objects={missing_clutter_objects}"
            )
        task._context_platform_specs = [
            task._platform_spec_by_prim[str(value["prim_path"])]
            for value in context_payloads
        ]
        task._context_platform_placements = [
            ClutterPlatformPlacement(
                prim_path=str(value["prim_path"]),
                role=str(value.get("role") or "context"),
                pose_7d=tuple(float(item) for item in value["pose_7d"]),
            )
            for value in context_payloads
            if value.get("prim_path") and value.get("pose_7d")
        ]
        task._clutter_object_placements = [
            ClutterObjectPlacement(
                spec=task._spec_by_prim[str(value["prim_path"])],
                support_platform_prim_path=str(
                    value["support_platform_prim_path"]
                ),
                role=str(value.get("role") or "distractor"),
                position=tuple(float(item) for item in value["initial_position"]),
                quaternion_xyzw=tuple(
                    float(item) for item in value["initial_quaternion_xyzw"]
                ),
                footprint_radius=float(value.get("footprint_radius") or 0.06),
            )
            for value in objects
            if not value.get("is_target", False)
        ]
        task._episode_layout = dict(episode_init.get("episode_layout") or {})


def _restore_platform_runtime(task: Any, episode: MomanipDatasetEpisode) -> None:
    """Restore planning context that physics snapshots cannot represent.

    Legacy clutter episodes without this metadata remain explicitly unknown;
    per-object access sides alone do not prove that a platform was wall-spawned.
    """
    runtime = dict(episode.episode_init.get("replay_runtime") or {})
    runtime.update(episode.metadata.get("replay_runtime") or {})
    default_mode = ("unknown" if episode.episode_init.get("task_version")
                    in CLUTTER_TASK_VERSIONS else "open_random")
    mode = str(runtime.get("active_platform_spawn_mode") or default_mode)
    direction = runtime.get("active_platform_access_dir_xy")
    axis = runtime.get("active_platform_access_axis")
    sign = runtime.get("active_platform_access_sign")
    task._active_platform_spawn_mode = mode
    task._active_platform_access_dir_xy = (
        np.asarray(direction, dtype=float) if direction is not None else None)
    task._active_platform_access_axis = int(axis) if axis is not None else None
    task._active_platform_access_sign = float(sign) if sign is not None else 1.0
    task.task_info["active_platform_spawn_mode"] = mode
    for key in ("active_platform_access_dir_xy", "active_platform_access_axis",
                "active_platform_access_sign"):
        task.task_info.pop(key, None)
        if runtime.get(key) is not None:
            task.task_info[key] = deepcopy(runtime[key])
    task.task_info["target_candidate_access_sides"] = deepcopy(
        episode.episode_init.get("target_candidate_access_sides") or {})


def restore_dataset_episode(
    task: MomanipPickV0Task,
    env: MomanipSceneEnv,
    episode: MomanipDatasetEpisode,
    snapshot_index: int = 0,
    *,
    initial_snapshot: Any | None = None,
    apply_snapshot: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if initial_snapshot is None:
        initial_snapshot = episode.load_snapshot(snapshot_index)
    if apply_snapshot:
        env.set_snapshot(initial_snapshot, sync_forward=True)

    prepare_dataset_episode(task, episode)
    episode_init = episode.episode_init
    objects = list(episode_init.get("objects", []))
    target_object = next(
        (value for value in objects if value.get("is_target", False)), None
    )
    if target_object is None:
        raise KeyError(f"{episode.episode_name} episode_init has no target object")
    target_prim_path = str(target_object["prim_path"])
    platform = dict(episode_init["active_platform"])
    platform_prim_path = str(platform["prim_path"])
    _restore_platform_runtime(task, episode)
    if episode_init.get("task_version") in CLUTTER_TASK_VERSIONS:
        # MuJoCo model activation and contact parameters are not contained in
        # the data-only physics snapshot. Restore every recorded entity before
        # measuring controller fidelity, rather than replaying disabled clutter.
        task._episode_active_candidate_prims = {
            str(value["prim_path"])
            for value in [*objects, *episode_init.get("platforms", [])]
        }
        task._configure_candidate_pool(env)
        task._furniture_sampler.bind_simulator(env._require_simulator())
        task._context_surface_samplers = {}
        for spec in task._context_platform_specs:
            sampler = FurnitureSurfaceSampler([spec.to_surface()])
            sampler.bind_simulator(env._require_simulator())
            task._context_surface_samplers[spec.prim_path] = sampler
        candidate_targets = [
            str(value["prim_path"]) for value in objects
            if value.get("is_target")
            or value.get("role") == "target_platform_distractor"
        ]
        task._target_contact_params.apply_to_targets(
            env._require_simulator(), candidate_targets,
        )
        task._clutter_settled_reference = frozen_distractors(objects, initial_snapshot)
    else:
        # Pick v0/v0.5 also suspends unselected pool assets by changing their
        # collision masks and gravity compensation.  A physics snapshot only
        # contains data, so restore the active pool before stepping the scene.
        active_candidates = {
            str(value["prim_path"]) for value in objects
        }
        active_candidates.add(platform_prim_path)
        task._episode_active_candidate_prims = (
            active_candidates & task._candidate_prim_paths()
        )
        task._configure_candidate_pool(env)
        task._target_contact_params.apply_to_target(
            env._require_simulator(), target_prim_path
        )
    task._target_center_offset_local = task._compute_target_center_offset_local(
        env._require_simulator()
    )
    # Reconstruct the lift baseline for the caller-selected source snapshot.
    # Formal evaluation selects the first non-settle frame; fixed-frame debug
    # restores may select another point. Leaving the constructor/reset default
    # here makes an object resting on a table look already lifted, so the very
    # first control step is falsely rejected as lifted_object_scene_contact.
    target_center = task._target_center_world(initial_snapshot)
    if target_center is None:
        raise RuntimeError(
            f"{episode.episode_name} snapshot is missing target rigid body "
            f"{target_prim_path}"
        )
    task._target_place_z = float(target_center[2])
    task._quality_control_object_lifted = False
    task.task_info.update(
        {
            "scene_id": episode_init.get("scene_id"),
            "platform_id": platform_prim_path,
            "target_placement_mode": platform_prim_path,
            "active_platform": platform,
            "target_prim_path": target_prim_path,
            "target_object_id": str(target_object["object_id"]),
            "target_category": episode_init.get("target_category"),
            "target_name": episode_init.get("target_name"),
            "target_color": episode_init.get("target_color"),
            "language_instruction": episode_init.get("language_instruction"),
            "language_instruction_zh": episode_init.get("language_instruction_zh"),
            "instruction_annotation": episode_init.get("instruction_annotation"),
            "used_arm": episode_init.get("used_arm", "right"),
            "robot_initial_distance_to_target": episode_init.get(
                "robot_initial_distance_to_target"
            ),
            "objects": objects,
            "platforms": episode_init.get("platforms", []),
            "episode_layout": episode_init.get("episode_layout"),
            "layout_id": episode_init.get("layout_id"),
            "task_version": episode_init.get("task_version"),
            "success": False,
            "failure_reason": None,
            "quality_control_object_lifted": False,
            "phase": "reset",
            "dataset_episode_index": episode.episode_index,
            "dataset_episode_uuid": episode.episode_uuid,
        }
    )
    task._update_active_platform_pose_from_snapshot(initial_snapshot)
    # The reset preceding a dataset replay may have selected a different
    # platform. Rebuild the navigation obstacle and furniture sampler for the
    # recorded platform pose, not that unrelated reset choice.
    if hasattr(task, "_set_active_platform_obstacle"):
        simulator = env._require_simulator()
        task._navmesh_sampler.clear_obstacle_aabbs()
        task._set_active_platform_obstacle(simulator, task._active_platform_spec)
        surface = task._active_platform_spec.to_surface()
        task._furniture_sampler = FurnitureSurfaceSampler([surface])
        task._furniture_sampler.bind_simulator(simulator)
        task._placement_modes = ["floor", surface.prim_path]
        task._mode_footprint_radius = {
            "floor": task.config.floor_footprint_radius,
            surface.prim_path: task.config.furniture_footprint_radius,
        }
    restore_navigation = getattr(task, "restore_dataset_navigation_context", None)
    if callable(restore_navigation):
        restore_navigation(env)
    observation = env.get_obs()
    return observation, env.get_info()


__all__ = [
    "MomanipDatasetEpisode",
    "dataset_asset_selection",
    "load_dataset_episodes",
    "prepare_dataset_episode",
    "restore_dataset_episode",
    "validate_dataset_scene_config",
]
