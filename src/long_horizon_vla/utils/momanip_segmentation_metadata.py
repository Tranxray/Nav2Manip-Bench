"""Episode-scoped instance labels and checks shared by rendering and export.

Raw instance IDs are scoped to a camera within one episode. A missing label
must never be inferred from another camera's numerically equal ID. Background
and unlabelled pixels are accepted through their explicit annotator labels,
not through a blanket exemption for a numeric ID (stored ID 0 is an object too).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


class SegmentationMetadataError(ValueError):
    """A segmentation track cannot be interpreted without losing information."""


_ID_FIELDS = {
    "idToLabels": "idToLabels",
    "id_to_labels": "idToLabels",
    "idToSemantics": "idToSemantics",
    "id_to_semantics": "idToSemantics",
}


def _id(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise SegmentationMetadataError(f"invalid segmentation ID: {value!r}")
    try:
        parsed = int(value)
    except ValueError as exc:
        raise SegmentationMetadataError(f"invalid segmentation ID: {value!r}") from exc
    if parsed < 0:
        raise SegmentationMetadataError(f"negative segmentation ID: {value!r}")
    return str(parsed)


def _has_label(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return any(_has_label(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_label(item) for item in value)
    return False


def merge_segmentation_info(
    accumulated: dict[str, Any], incoming: dict[str, Any], *, context: str = ""
) -> None:
    """Retain labels after objects leave view, rejecting ID reuse/alias conflicts.

    Only new entries are copied. Memory is bounded by distinct IDs, not frames;
    caller-owned (potentially reused by the annotator) dictionaries are detached.
    The caller must abort the episode if this raises.
    """
    if not isinstance(incoming, dict):
        raise SegmentationMetadataError(f"{context}: segmentation_info is not a mapping")
    for camera, info in incoming.items():
        if not isinstance(info, dict):
            raise SegmentationMetadataError(f"{context}: invalid camera metadata {camera}")
        target = accumulated.setdefault(camera, {})
        for field, value in info.items():
            canonical = _ID_FIELDS.get(field)
            if canonical is None:
                # Non-ID annotator attributes retain their latest value.
                target[field] = deepcopy(value)
                continue
            if not isinstance(value, dict):
                raise SegmentationMetadataError(
                    f"{context}: {camera}.{field} is not a mapping"
                )
            labels = target.setdefault(canonical, {})
            for raw_id, payload in value.items():
                key = _id(raw_id)
                if not _has_label(payload):
                    # An empty annotation never erases a known label. Missing
                    # labels for encoded IDs are rejected at finalization.
                    continue
                if key in labels and labels[key] != payload:
                    raise SegmentationMetadataError(
                        f"{context}: segmentation ID conflict camera={camera} "
                        f"field={canonical} raw_id={key} "
                        f"previous={labels[key]!r} incoming={payload!r}"
                    )
                if key not in labels:
                    labels[key] = deepcopy(payload)


def validate_segmentation_coverage(
    segmentation_info: dict[str, Any], visible_ids: dict[str, Any], *, context: str = ""
) -> dict[str, Any]:
    """Check actual raw IDs against same-camera labels, including reserved IDs."""
    normalized: dict[str, Any] = {}
    merge_segmentation_info(normalized, segmentation_info, context=context)
    cameras = {}
    failures = []
    for camera, ids in visible_ids.items():
        observed = {_id(value) for value in ids}
        labels = normalized.get(camera, {}).get("idToLabels", {})
        missing = sorted(observed - labels.keys(), key=int)
        cameras[camera] = {"observed_ids": len(observed), "missing_ids": missing}
        if missing:
            failures.append(f"camera={camera} missing={len(missing)} raw_ids={missing[:20]}")
    if failures:
        raise SegmentationMetadataError(
            f"{context}: incomplete segmentation labels; " + "; ".join(failures)
        )
    return {"version": 1, "complete": True, "cameras": cameras}


def validate_sensor_segmentation_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Validate the serialized FFV1 ID chain, without trusting a cached QC flag."""
    if not isinstance(metadata, dict):
        raise SegmentationMetadataError("sensor metadata is not a mapping")
    tracks = metadata.get("tracks")
    if not isinstance(tracks, list) or not tracks:
        raise SegmentationMetadataError("sensor metadata has no tracks")
    visible: dict[str, set[str]] = {}
    for track in tracks:
        if not isinstance(track, dict):
            raise SegmentationMetadataError("invalid sensor track")
        if track.get("modality") != "segmentation" and not str(
            track.get("key", "")
        ).startswith("segmentation."):
            continue
        camera = track.get("camera")
        encoding = track.get("encoding") or {}
        if not isinstance(encoding, dict):
            raise SegmentationMetadataError("invalid segmentation encoding")
        mapping = encoding.get("stored_to_raw_id")
        if (
            not isinstance(camera, str) or not camera
            or not isinstance(mapping, dict) or not mapping
        ):
            raise SegmentationMetadataError("segmentation track lacks camera or stored_to_raw_id")
        stored = [_id(key) for key in mapping]
        raw = [_id(value) for value in mapping.values()]
        if (
            set(map(int, stored)) != set(range(len(mapping)))
            or len(set(raw)) != len(raw) or len(set(stored)) != len(stored)
        ):
            raise SegmentationMetadataError(f"invalid dense segmentation ID map: camera={camera}")
        if camera in visible:
            raise SegmentationMetadataError(f"duplicate segmentation camera: {camera}")
        visible[camera] = set(raw)
    original = metadata.get("original_metadata") or {}
    if not isinstance(original, dict):
        raise SegmentationMetadataError("invalid original sensor metadata")
    return validate_segmentation_coverage(
        original.get("segmentation_info") or {}, visible, context="sensor export"
    )
