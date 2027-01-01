"""Monitor worker progress independently of the simulator.

The benchmark CLI runs one process per episode. Stop a stalled process group
and retain its diagnostics. Only the separate model-evaluation launcher
owns a whole output directory and can archive it before retrying.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

PROGRESS_ENV = "MOMANIP_EVAL_PROGRESS_FILE"
HEARTBEAT_ENV = "MOMANIP_EVAL_HEARTBEAT"
PY_SPY_ENV = "MOMANIP_PY_SPY"
# Kit writes breakpad minidumps under its data directory when it handles SIGABRT.
KIT_DATA = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" \
    / "site-packages/isaacsim/kit/data"

_last_write = 0.0
_last_phase = None


def heartbeat(phase: str, min_interval_s: float = 5.0, **fields) -> None:
    """Record evaluator progress when the watchdog asked for it; cheap and throttled."""
    global _last_write, _last_phase
    path = os.environ.get(HEARTBEAT_ENV)
    if not path:
        return
    now = time.time()
    if phase == _last_phase and now - _last_write < min_interval_s:
        return
    _last_write, _last_phase = now, phase
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps({"phase": phase, "time": now, **fields}) + "\n")
    temporary.replace(target)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _run(command: list[str], output: Path, timeout: float) -> None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        output.write_text(result.stdout + result.stderr)
    except (OSError, subprocess.TimeoutExpired) as error:
        output.write_text(f"{type(error).__name__}: {error}\n")


def _descendants(pid: int) -> list[int]:
    children = []
    for task in Path(f"/proc/{pid}/task").glob("*"):
        try:
            children += [int(c) for c in (task / "children").read_text().split()]
        except OSError:
            pass
    return [d for c in children for d in [c, *_descendants(c)]]


def diagnose(process: subprocess.Popen, directory: Path, started: float) -> None:
    """Save every thread's state before the hung evaluator is killed."""
    directory.mkdir(parents=True, exist_ok=True)
    pids = [process.pid, *_descendants(process.pid)]
    _run(["ps", "-eLo", "pid,tid,ppid,stat,wchan:32,etime,pcpu,cmd"], directory / "ps_threads.txt", 30)
    for name in ("/proc/sys/kernel/yama/ptrace_scope",):
        _run(["cat", name], directory / "ptrace_scope.txt", 5)
    for pid in pids:
        lines = []
        for task in sorted(Path(f"/proc/{pid}/task").glob("*")):
            row = [task.name]
            for item in ("comm", "wchan", "stack"):
                try:
                    row.append(f"{item}: {(task / item).read_text().strip()}")
                except OSError as error:
                    row.append(f"{item}: <{error.strerror}>")
            lines.append("\n  ".join(row))
        (directory / f"proc_threads_{pid}.txt").write_text("\n".join(lines) + "\n")
    py_spy = os.environ.get(PY_SPY_ENV) or shutil.which("py-spy")
    if py_spy:
        for pid in pids:
            # All Python and native thread stacks; the blocked worker is not the main thread.
            _run([py_spy, "dump", "--native", "--pid", str(pid)], directory / f"py_spy_native_{pid}.txt", 180)
    else:
        (directory / "py_spy_missing.txt").write_text(f"Set {PY_SPY_ENV} or put py-spy on PATH\n")
    # Kit's crash reporter prints the main-thread backtrace and writes a minidump on SIGABRT;
    # SIGCONT lets a stopped process handle it.
    for sig in (signal.SIGABRT, signal.SIGCONT):
        try:
            os.kill(process.pid, sig)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        pass
    for dump in KIT_DATA.rglob("*.dmp") if KIT_DATA.is_dir() else ():
        if dump.stat().st_mtime >= started:
            shutil.copy2(dump, directory / dump.name)


def _kill(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait(timeout=15)


class Cancellation:
    """Only record the signal in the handler. The worker that owns Popen reaps it."""

    def __init__(self):
        self.signum = None
        self.stopped = False

    def request(self, signum, frame):
        self.signum = self.signum or signum

    def is_set(self):
        return self.stopped or self.signum is not None

    def set(self):
        self.stopped = True


@contextmanager
def cancellation_signals():
    stop = Cancellation()
    previous = {}
    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous[sig] = signal.signal(sig, stop.request)
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if stop.signum is not None:
        raise SystemExit(128 + stop.signum)


def run_episode(command, *, cwd, env, stream, progress: Path, timeout_s: float, cancelled) -> int:
    """Handle standalone launches and pool workers, including runs without a timeout."""
    with cancellation_signals() as local:
        if local.is_set() or cancelled.is_set():
            return 130
        progress = progress.resolve()
        if timeout_s:
            env = {**env, PROGRESS_ENV: str(progress)}
        proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            return _monitor(proc, stream, progress, timeout_s, local, cancelled)
        finally:
            if proc.poll() is None or local.is_set() or cancelled.is_set():
                _kill(proc)


def _monitor(proc, stream, progress, timeout_s, local, cancelled):
    """Measure inactivity from observed heartbeats using the parent's monotonic clock."""
    last_change = next_read = time.monotonic()
    last = None
    while True:
        try:
            return proc.wait(timeout=0.1)
        except subprocess.TimeoutExpired:
            pass
        if local.is_set() or cancelled.is_set():
            return 130
        now = time.monotonic()
        if not timeout_s or now < next_read:
            continue
        next_read = now + min(2.0, timeout_s / 4)
        beat = _read(progress)
        # An earlier run may have left an old progress file in this directory.
        if isinstance(beat, dict) and beat.get("pid") == proc.pid and beat != last:
            last, last_change = beat, now
        if now - last_change < timeout_s:
            continue
        if proc.poll() is not None:
            return proc.returncode
        stage = (last or {}).get("stage", "startup")
        step = (last or {}).get("step")
        message = (f"Evaluation stalled: pid={proc.pid} stage={stage} step={step} "
                   f"no progress for {now - last_change:.1f}s. Stopping worker. "
                   f"Progress file: {progress}")
        print(message, file=sys.stderr, flush=True)
        stream.write(("\n" + message + "\n").encode())
        stream.flush()
        return 124


def run_with_watchdog(
    command: list[str],
    output: Path,
    *,
    startup_timeout_s: float,
    stall_timeout_s: float,
    attempts: int = 2,
    poll_s: float = 10.0,
    on_attempt=None,
) -> list[dict]:
    """Run ``command`` (writing into ``output``); a hung attempt is diagnosed, moved aside and rerun.

    Before the first step heartbeat the evaluator may take ``startup_timeout_s``:
    the first episode's reset starts Kit and imports the scene. Afterwards any
    heartbeat gap longer than ``stall_timeout_s`` is a hang. Non-zero exits are
    not retried.
    """
    records: list[dict] = []
    for attempt in range(1, attempts + 1):
        heartbeat_path = output / "evaluator_heartbeat.json"
        heartbeat_path.unlink(missing_ok=True)
        started = time.time()
        record = {"attempt": attempt, "started_at": started, "status": "running"}
        records.append(record)
        if on_attempt:
            on_attempt(records)
        with cancellation_signals() as stop:
            process = subprocess.Popen(
                command, env={**os.environ, HEARTBEAT_ENV: str(heartbeat_path)}, start_new_session=True
            )
            try:
                stepped = False
                while process.poll() is None:
                    deadline = time.monotonic() + poll_s
                    while not stop.is_set() and process.poll() is None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        time.sleep(min(0.1, remaining))
                    if stop.is_set():
                        break
                    beat = _read(heartbeat_path)
                    stepped = stepped or bool(beat and beat.get("phase") in ("step", "finalize"))
                    last = heartbeat_path.stat().st_mtime if heartbeat_path.exists() else started
                    limit = stall_timeout_s if stepped else startup_timeout_s
                    if process.poll() is None and time.time() - last > limit:
                        record.update(status="hang", last_heartbeat=beat, detected_at=time.time(),
                                      silent_s=round(time.time() - last, 1))
                        directory = output / "watchdog" / f"attempt-{attempt}"
                        diagnose(process, directory, started)
                        _kill(process)
                        record["diagnostics"] = str(directory.relative_to(output))
                        break
            finally:
                if process.poll() is None or stop.is_set():
                    _kill(process)
        if record["status"] == "running":
            record.update(status="exited", returncode=process.returncode)
        record["ended_at"] = time.time()
        if on_attempt:
            on_attempt(records)
        if record["status"] != "hang":
            return records
        # Keep the hung attempt's partial files apart from the next attempt.
        partial = output / "watchdog" / f"attempt-{attempt}" / "partial_output"
        partial.mkdir(parents=True, exist_ok=True)
        for item in list(output.iterdir()):
            if item.name not in ("watchdog", "execution.json"):
                shutil.move(str(item), partial / item.name)
    return records
