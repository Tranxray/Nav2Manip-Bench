"""Serialization shared by the benchmark scene and snapshot records."""

from __future__ import annotations

import copy
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
import json
from pathlib import Path
from uuid import uuid4

import numpy as np


def new_id():
    return str(uuid4()).replace("-", "_")


class Record:
    @classmethod
    def model_validate(cls, value):
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise ValueError(f"{cls.__name__} expects an object")
        return cls(**value)

    def model_copy(self, *, deep=False, update=None):
        result = copy.deepcopy(self) if deep else copy.copy(self)
        for key, value in (update or {}).items():
            setattr(result, key, value)
        return result

    def model_dump(self, *, mode="python", exclude_none=False, exclude=()):
        def encode(x):
            if is_dataclass(x):
                x = {f.name: getattr(x, f.name) for f in fields(x)}
            elif isinstance(x, Record):
                x = vars(x)
            if isinstance(x, dict):
                return {k: encode(v) for k, v in x.items() if not (v is None and exclude_none)}
            if isinstance(x, (tuple, list)):
                return [encode(v) for v in x]
            if mode == "json":
                if isinstance(x, np.ndarray):
                    return x.tolist()
                if isinstance(x, np.generic):
                    return x.item()
                if isinstance(x, Enum):
                    return x.value
                if isinstance(x, Path):
                    return str(x)
                if isinstance(x, datetime):
                    return x.isoformat()
            return x

        return {k: v for k, v in encode(self).items() if k not in exclude}

    def model_dump_json(self, *, indent=None, **kwargs):
        return json.dumps(self.model_dump(mode="json", **kwargs), ensure_ascii=False, indent=indent)
