"""MsgPack encoding with non-pickle NumPy array support."""

from __future__ import annotations

import functools
from typing import Any

import msgpack
import numpy as np


def _pack_array(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in (
        "V",
        "O",
        "c",
    ):
        raise ValueError(f"Unsupported dtype: {value.dtype}")
    if isinstance(value, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": value.tobytes(),
            b"dtype": value.dtype.str,
            b"shape": value.shape,
        }
    if isinstance(value, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": value.item(),
            b"dtype": value.dtype.str,
        }
    return value


def _unpack_array(value: dict[bytes, Any]) -> Any:
    if b"__ndarray__" not in value and b"__npgeneric__" not in value:
        return value
    dtype = np.dtype(value[b"dtype"])
    if dtype.hasobject or dtype.kind in ("V", "c") or not dtype.itemsize:
        raise ValueError(f"Unsupported dtype: {dtype}")
    if b"__ndarray__" in value:
        data = value[b"data"]
        shape = value[b"shape"]
        if (not isinstance(data, bytes) or not isinstance(shape, (list, tuple))
                or any(type(n) is not int or n < 0 for n in shape)):
            raise ValueError("Invalid ndarray payload")
        return np.frombuffer(data, dtype=dtype).reshape(tuple(shape))
    return dtype.type(value[b"data"])


Packer = functools.partial(msgpack.Packer, default=_pack_array)
packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)
