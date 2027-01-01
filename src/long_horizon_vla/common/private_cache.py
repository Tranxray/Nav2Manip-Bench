"""Private build directories for optional native workers."""
import os
import stat
from pathlib import Path


def private_cache(name, override=None):
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    root = Path(override) if override is not None else base / "nav2manip" / name
    root = root.absolute()
    if any(c in str(root) for c in ": \t\n") or ".." in root.parts:
        raise PermissionError("Use an absolute native cache path without loader separators or '..'")
    uid = os.geteuid()
    # Walk from the top down. A sticky system directory can contain a
    # user-owned private directory, but cannot itself be the build cache.
    for directory in (*reversed(root.parents), root):
        try:
            info = directory.lstat()
        except FileNotFoundError:
            directory.mkdir(mode=0o700, exist_ok=True)
            info = directory.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_uid not in (0, uid)
                or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX)
                or (directory == root and (info.st_uid != uid or info.st_mode & 0o077))):
            raise PermissionError(f"Unsafe native cache directory: {directory}")
    return root


def cache_file(root, name):
    path = root / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or info.st_mode & 0o022 or info.st_nlink != 1):
        raise PermissionError(f"Unsafe native cache file: {path}")
    return path
