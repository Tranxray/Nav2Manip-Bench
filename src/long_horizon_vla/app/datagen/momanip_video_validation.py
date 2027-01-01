from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any


def mp4_has_required_atoms(path: Path) -> bool:
    """Cheaply reject truncated MP4 files, especially files missing ``moov``."""

    try:
        file_size = path.stat().st_size
        if file_size < 24:
            return False
        atoms: set[bytes] = set()
        with path.open("rb") as handle:
            offset = 0
            while offset + 8 <= file_size:
                handle.seek(offset)
                header = handle.read(8)
                if len(header) != 8:
                    return False
                atom_size, atom_type = struct.unpack(">I4s", header)
                header_size = 8
                if atom_size == 1:
                    extended = handle.read(8)
                    if len(extended) != 8:
                        return False
                    atom_size = struct.unpack(">Q", extended)[0]
                    header_size = 16
                elif atom_size == 0:
                    atom_size = file_size - offset
                if atom_size < header_size or offset + atom_size > file_size:
                    return False
                atoms.add(atom_type)
                offset += atom_size
        return offset == file_size and {b"ftyp", b"mdat", b"moov"}.issubset(atoms)
    except OSError:
        return False


def find_ffprobe(ffmpeg_bin: str) -> str | None:
    companion = Path(ffmpeg_bin).with_name("ffprobe")
    if companion.is_file() and os.access(companion, os.X_OK):
        return companion.as_posix()
    return shutil.which("ffprobe")


def validate_mp4(
    path: Path,
    *,
    ffprobe_bin: str | None,
    expected_frames: int | None = None,
    expected_fps: float | None = None,
) -> dict[str, Any]:
    if not mp4_has_required_atoms(path):
        raise RuntimeError(f"MP4 is incomplete or missing required atoms: {path}")
    if ffprobe_bin is None:
        return {"container_atoms_valid": True, "ffprobe": False}

    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,avg_frame_rate,nb_frames,duration",
        "-of",
        "json",
        path.as_posix(),
    ]
    proc = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe rejected MP4 {path}: {proc.stderr.strip()[:500]}"
        )
    try:
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        stream = streams[0]
    except (IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"ffprobe found no readable video stream in {path}") from exc

    if not stream.get("codec_name"):
        raise RuntimeError(f"ffprobe found a video stream without codec in {path}")
    if expected_frames is not None and str(stream.get("nb_frames", "")).isdigit():
        actual_frames = int(stream["nb_frames"])
        if abs(actual_frames - int(expected_frames)) > 1:
            raise RuntimeError(
                f"unexpected MP4 frame count for {path}: "
                f"expected={expected_frames}, actual={actual_frames}"
            )
    if expected_fps is not None:
        try:
            actual_fps = float(Fraction(str(stream.get("avg_frame_rate", "0/1"))))
        except (ValueError, ZeroDivisionError):
            actual_fps = 0.0
        if actual_fps <= 0 or abs(actual_fps - float(expected_fps)) > 0.01:
            raise RuntimeError(
                f"unexpected MP4 frame rate for {path}: "
                f"expected={expected_fps}, actual={actual_fps}"
            )
    return {"container_atoms_valid": True, "ffprobe": True, "stream": stream}
