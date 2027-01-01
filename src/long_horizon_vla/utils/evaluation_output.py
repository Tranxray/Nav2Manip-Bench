"""Finish seek-dependent evaluation files locally before archiving them."""
from __future__ import annotations

import hashlib
import contextlib
import json
from pathlib import Path
import shutil
import sys
import tempfile


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class EvaluationOutput:
    """Reserve a new destination; retain scratch files if execution/archive fails."""

    def __init__(self, destination: Path, cache_root: Path):
        self.destination = destination.expanduser().resolve()
        # Never silently merge episodes or replace an earlier evaluation.
        self.destination.mkdir(parents=True, exist_ok=False)
        scratch = cache_root.expanduser().resolve() / 'eval-staging'
        scratch.mkdir(parents=True, exist_ok=True)
        self.stage = Path(tempfile.mkdtemp(prefix='eval-', dir=scratch))
        self._status('running')

    def _status(self, status: str, **extra) -> None:
        payload = {'status': status, 'staging_directory': str(self.stage),
                   'output_directory': str(self.destination), **extra}
        (self.destination / 'archive_status.json').write_text(
            json.dumps(payload, indent=2) + '\n'
        )

    def __enter__(self) -> Path:
        return self.stage

    def _rewrite_output_paths(self) -> None:
        def visit(value):
            if isinstance(value, dict):
                return {k: visit(v) for k, v in value.items()}
            if isinstance(value, list):
                return [visit(v) for v in value]
            if isinstance(value, str):
                if value == str(self.stage):
                    return str(self.destination)
                if value.startswith(str(self.stage) + '/'):
                    return str(self.destination) + value[len(str(self.stage)):]
            return value

        # Source asset identities and the raw rollout trace remain untouched.
        for name in ('run_manifest.json', 'summary.json', 'episodes.jsonl'):
            path = self.stage / name
            if not path.exists():
                continue
            if name.endswith('.jsonl'):
                rows = [visit(json.loads(line)) for line in path.read_text().splitlines()]
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            else:
                path.write_text(json.dumps(visit(json.loads(path.read_text())), indent=2) + '\n')

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self._rewrite_output_paths()
            files = []
            for source in sorted(self.stage.rglob('*')):
                if not source.is_file():
                    continue
                relative = source.relative_to(self.stage)
                target = self.destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                digest = file_digest(source)
                if file_digest(target) != digest:
                    raise IOError(f'Archived evaluation hash mismatch: {target}')
                files.append({'path': str(relative), 'bytes': source.stat().st_size,
                              'sha256': digest})
            self._status('failed' if exc is not None else 'complete', files=files,
                         error=str(exc) if exc is not None else None)
            if exc is None:
                shutil.rmtree(self.stage)
        except Exception as archive_error:
            message = f'Archive failed; scratch retained at {self.stage}: {archive_error}'
            with contextlib.suppress(Exception):
                self._status('archive_failed', error=message)
            if exc is not None:
                print(message, file=sys.stderr)
            else:
                raise RuntimeError(message) from archive_error
        return False
