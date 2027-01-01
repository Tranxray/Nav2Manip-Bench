"""Remove source filenames from a freshly written MuJoCo scene."""
from __future__ import annotations

import mmap
from pathlib import Path


def clear_source_paths(model, file: Path) -> None:
    """Blank the exact MJB path table, preserving all byte offsets and mesh data.

    MuJoCo embeds asset filenames even when geometry is self-contained. The
    table is a NUL-separated byte string. Never guess its position using
    directory prefixes or assume a particular binary header size.
    """
    paths = bytes(model.paths)
    if len(paths) != model.npaths or (paths and not paths.endswith(b"\0")):
        raise ValueError("Invalid compiled path table")
    with file.open("r+b") as stream:
        if paths and paths.strip(b"\0"):
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                start = data.find(paths)
                if start < 0 or data.find(paths, start + 1) >= 0:
                    raise ValueError("Cannot identify the unique compiled path table")
            stream.seek(start)
            stream.write(bytes(len(paths)))
            stream.flush()
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if any(data.find(p) >= 0 for p in (b"/mnt/", b"/home/", b"/tmp/", b"/Users/")):
                raise ValueError("Compiled scene still contains a local path")
