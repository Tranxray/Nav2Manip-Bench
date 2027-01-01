"""Preserve failures across Isaac Sim shutdown.

Kit may exit with status zero inside SimulationApp.close(). Check for a
pending exception before closing Kit so the caller sees a failure.
"""
from __future__ import annotations

import os
import sys
import traceback


def exit_if_failed(error: BaseException | None) -> None:
    """Print ``error`` and end the process with a failing status; no-op without one."""
    if error is None or (isinstance(error, SystemExit) and error.code in (None, 0)):
        return
    code = error.code if isinstance(error, SystemExit) and isinstance(error.code, int) else 1
    traceback.print_exception(type(error), error, error.__traceback__)
    sys.stdout.flush()
    sys.stderr.flush()
    from long_horizon_vla.common.kit_experience import cleanup_pending
    try:
        cleanup_pending()
    finally:
        os._exit(code)


def close_in_order(callbacks, *, error: BaseException | None, kit: str, log) -> BaseException | None:
    """Run ``(name, callback)`` cleanups in order, skipping ``None`` callbacks.

    Log each failure and preserve the first error. Before closing Kit, exit
    with the original exception or the first cleanup error if one occurred.
    """
    first: BaseException | None = None
    for name, callback in callbacks:
        if callback is None:
            continue
        if name == kit:
            exit_if_failed(error or first)
        try:
            callback()
        except BaseException as exc:
            log(name, exc)
            if first is None:
                first = exc
    return first
