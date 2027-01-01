"""Collection lineage, independent of each branch's task/behavior version."""
import json
import os


def mixture_metadata() -> dict:
    value = os.environ.get("MOMANIP_MIXTURE_METADATA_JSON")
    if not value:
        return {}
    data = json.loads(value)
    required = {"collection_dataset_version", "collection_strategy", "collection_family_id"}
    if set(data) != required or data["collection_strategy"] not in {"legacy_v0_6_7", "legacy_v0_6_8", "native_v0_7"}:
        raise ValueError("Invalid mixture lineage metadata")
    return data
