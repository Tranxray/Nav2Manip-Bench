"""Versioned policy prompts, independent of sealed scene/task definitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class InstructionSource:
    def __init__(self, manifest=None, *, field='instruction', version=None, expected_sha256=None):
        self.rows = {}
        if manifest is None:
            if version or expected_sha256 or field != 'instruction':
                raise ValueError('Instruction field/version/hash requires an instruction manifest')
            self.identity = {'source': 'package', 'version': 'sealed_problem_v1'}
            return
        path = Path(manifest).expanduser().resolve()
        if not isinstance(version, str) or not version.strip():
            raise ValueError('An explicit instruction version is required for a manifest')
        if not field or any(not key for key in field.split('.')):
            raise ValueError('Invalid instruction field path')
        content = path.read_bytes()
        checksum = sha256(content)
        if expected_sha256 is not None and checksum != expected_sha256:
            raise ValueError('Instruction manifest changed after preflight')
        self.identity = dict(source='manifest', path=str(path), sha256=checksum,
                             version=version, field=field)
        for number, line in enumerate(content.decode().splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'Instruction row {number} must be an object')
            key = (row.get('split'), row.get('problem_id'))
            if not all(isinstance(v, str) and v for v in key) or key in self.rows:
                raise ValueError(f'Duplicate or invalid instruction key at line {number}: {key}')
            value = row
            for part in field.split('.'):
                if not isinstance(value, dict) or part not in value:
                    raise ValueError(f'Missing instruction field {field!r}: {key}')
                value = value[part]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Instruction field must be a nonempty string: {key}')
            if field == 'instruction' and row.get('instruction_sha256') not in (None, sha256(value.encode())):
                raise ValueError(f'Instruction text hash mismatch: {key}')
            self.rows[key] = (row, value)
        if not self.rows:
            raise ValueError('Empty instruction manifest')

    def require_coverage(self, tasks):
        if self.identity['source'] == 'package':
            return
        expected = {(t['split'], t['problem_id']) for t in tasks}
        if set(self.rows) != expected:
            raise ValueError(f'Instruction coverage differs: missing={len(expected-set(self.rows))}, '
                             f'extra={len(set(self.rows)-expected)}')

    def resolve(self, package, problem_id):
        package = Path(package)
        path = package / 'problems' / problem_id / 'problem.json'
        content = path.read_bytes()
        problem = json.loads(content)
        packaged = str(problem['target']['language_instruction']).strip()
        if not packaged:
            raise ValueError(f'Empty packaged instruction: {problem_id}')
        text = packaged
        if self.identity['source'] == 'manifest':
            key = (problem['split'], problem_id)
            if key not in self.rows:
                raise ValueError(f'Missing instruction for {key}')
            row, text = self.rows[key]
            if row.get('track') != problem['track'] or row.get('problem_sha256') != sha256(content):
                raise ValueError(f'Instruction problem/track provenance mismatch: {key}')
            if row.get('source_meta_sha256') is not None:
                meta = package / 'datasets' / problem_id / 'extras/episode_000000/ep_meta.json'
                meta_bytes = meta.read_bytes()
                if sha256(meta_bytes) != row['source_meta_sha256']:
                    raise ValueError(f'Instruction episode metadata mismatch: {key}')
            # Preserve the selected text exactly; model-specific preprocessing
            # remains the policy server's responsibility.
        return dict(instruction=text, instruction_sha256=sha256(text.encode()),
                    instruction_source=dict(self.identity), packaged_instruction_sha256=sha256(packaged.encode()))


def cli_source(args):
    return InstructionSource(getattr(args, 'instruction_manifest', None),
                             field=getattr(args, 'instruction_field', 'instruction'),
                             version=getattr(args, 'instruction_version', None),
                             expected_sha256=getattr(args, 'instruction_manifest_sha256', None))


# Each split carries both complete, pinned instruction manifests.
TASK_VERSION = "1.0.4"
ANNOTATION_VERSION = "1.0.3"
CONTEXT_VERSION = "1.0.2"
BUDGET_VERSION = "1.0.1"
PREVIOUS_VERSION = "1.0.0"
PREVIOUS_RELEASES = {
    "fine": ("fine", "015c02c20f393482660ed7188f00a9087f73db4626d666bfada76e97c1d1b6a7"),
    "coarse": ("coarse", "7470db9b7053f0bc69bbf233ec239a6a22620b75d275cb610347f6694bf6afee"),
}
BUDGET_RELEASES = {
    "fine": ("fine", "3b54f30dee3b5653e1f2841304cbb57cdb75794816d49276183bfe76517a939c"),
    "coarse": ("coarse", "63a215c429726f712f57b13e622b04cb7e00ab9e22b9210c1cb00a3a8ed80fb1"),
}
ANNOTATION_RELEASES = {
    "fine": ("fine", "cc92beac1e09d0e8c6ec2e5f0e96354a3b14d42704d2a37967a5f4910dd91403"),
    "coarse": ("coarse", "d8e22bd663ee812debc509c60da14a8077272c154288e2ca19c9691d551779f7"),
}
PAPER_RELEASES = {
    "fine": ("fine", "4e41139547e1213112d6d4368175b2fe98608a228591a6e208e4c16e3b677b53"),
    "coarse": ("coarse", "5185b7b9faf1fd1d54469b505fb217f62666d86023db03aa7b0fea32ea42e914"),
}
CONTEXT_RELEASES = {
    "fine": ("fine", "ad81e7aa51b688b3704a7accbbce272a899557c62243c87e117e7c845cdea8d9"),
    "coarse": ("coarse", "9e405bb82c3c92b82c219ed83e5f9abcf674dd17ac71dcf6698b1638c28f5b31"),
}

# Archived task packages used dated directory names. The prompt bytes are
# unchanged, but each relocation rebinds the problem and episode hashes.
ARCHIVE_VERSION = "0.2.0"
ARCHIVE_RELEASES = {
    "fine": ("benchmark_v020_detailed_viewpoint_20261114",
             "921cd36fb6edbee1aeb50df6fb7fcd0e26fdf0bfe365973ea44a6f966cce8d51"),
    "coarse": ("benchmark_v020_daily_goal_medium_compact_20261114",
               "4e56eace800e5219fcb6c41f019a434c7eff2a7d4b46323fb30400de0a43c50f"),
}
PORTABLE_DIGESTS = {
    "fine": "662421dc509a44adea155c1d7c2cde64e6381439437eea1c340a7e8c97e0711b",
    "coarse": "c4bb682c3e25e08256f295c43c0a85de4c4b7d46dd0fb8d92d53a3a2b73dfb63",
}


TASK_RELEASES = {
    TASK_VERSION: PAPER_RELEASES,
    ANNOTATION_VERSION: ANNOTATION_RELEASES,
    CONTEXT_VERSION: CONTEXT_RELEASES,
    BUDGET_VERSION: BUDGET_RELEASES,
    PREVIOUS_VERSION: PREVIOUS_RELEASES,
}


def is_paper_version(version):
    return any(version == label for releases in (PAPER_RELEASES, ARCHIVE_RELEASES)
               for label, _ in releases.values())


def paper_manifest(package, style):
    """Resolve a pinned manifest without guessing the edition from directory names."""
    root = Path(package)
    metadata = root / "benchmark.json"
    version = json.loads(metadata.read_bytes())["version"] if metadata.is_file() else TASK_VERSION
    releases = TASK_RELEASES.get(version)
    if releases is not None:
        label, digest = releases[style]
        return root / "instructions" / label / "annotations.jsonl", label, digest
    if version != ARCHIVE_VERSION:
        raise ValueError(f"Unsupported task package version in {metadata}")
    label, digest = ARCHIVE_RELEASES[style]
    path = root / "instructions" / label / "annotations.jsonl"
    actual = sha256(path.read_bytes())
    if actual in (PORTABLE_DIGESTS[style], PREVIOUS_RELEASES[style][1],
                  CONTEXT_RELEASES[style][1], PAPER_RELEASES[style][1]):
        digest = actual
    return path, label, digest


class PaperManifests:
    """Keep all splits and prompts in one report on the same release."""

    def __init__(self):
        self._release = None

    def load(self, package, style):
        path, version, digest = paper_manifest(package, style)
        source = InstructionSource(path, version=version, expected_sha256=digest)
        if version == PAPER_RELEASES[style][0]:
            release = next(key for key, pins in TASK_RELEASES.items() if pins[style][1] == digest)
        elif digest in (PREVIOUS_RELEASES[style][1], CONTEXT_RELEASES[style][1], PAPER_RELEASES[style][1]):
            release = "preview"
        elif digest == PORTABLE_DIGESTS[style]:
            release = "portable"
        else:
            release = "original"
        if self._release is not None and self._release != release:
            raise ValueError("Cannot mix different task releases")
        self._release = release
        return source


def select_release(args):
    """Expand the benchmark instruction shortcut before either evaluation entry point runs."""
    if args.instructions is None:
        if args.instruction_manifest is None:
            raise SystemExit("Choose --instructions fine or coarse for scoring, "
                             "--instructions sealed for diagnostics, or --instruction-manifest")
        return
    if (args.instruction_manifest is not None or args.instruction_field != "instruction"
            or args.instruction_version is not None or args.instruction_manifest_sha256 is not None):
        raise SystemExit("--instructions cannot be combined with custom instruction options")
    if args.instructions == "sealed":
        return
    (args.instruction_manifest, args.instruction_version,
     args.instruction_manifest_sha256) = paper_manifest(args.package, args.instructions)


def add_cli_arguments(parser):
    parser.add_argument("--instructions", choices=(*PAPER_RELEASES, "sealed"),
                        help="Use the Fine or Coarse benchmark instructions (sealed is for diagnostics only)")
    parser.add_argument('--instruction-manifest', type=Path, help='Versioned JSONL policy instructions')
    parser.add_argument('--instruction-field', default='instruction', help='Dot-separated JSON field path')
    parser.add_argument('--instruction-version', help='Explicit name of the instruction release')
    parser.add_argument('--instruction-manifest-sha256', help='Expected frozen manifest SHA256')
