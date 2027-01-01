#!/usr/bin/env python3
"""Run model evaluation on a new dataset using only the released asset bundle."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
os.environ["MOMANIP_IGNORE_DOTENV"] = "1"  # common/env_utils.py
from long_horizon_vla.utils.momanip_eval_assets import ROBOT_PROFILES, bind_assets, robot_profile
from long_horizon_vla.utils.evaluation_output import EvaluationOutput
from long_horizon_vla.utils.momanip_eval_watchdog import run_with_watchdog

# The portable manifest uses synchronous policy requests.
# Explicit evaluator arguments still take precedence, as in the manual mode.
MANIFEST_DEFAULTS = [
    '--host', '127.0.0.1', '--port', '19600',
    '--dataset-start-mode', 'first_non_settle',
    '--zero-first-non-settle-base-velocity', '--render-profile', 'v125_exact',
    '--closed-loop-success-mode', 'eef_stable_hold',
    # The EEF rest target follows the bound robot profile (v149_compact).
    '--closed-loop-eef-base-pos-tolerance', '0.10',
    '--eef-reference-mode', 'replan', '--base-reference-mode', 'measured',
    '--ik-validation-profile', 'legacy', '--replan-steps', '5', '--max-steps', '1200',
    '--kinematic-chassis-pose', '--dataset-vln-ghost-navigation',
    '--save-rollout-trace', '--record-video', '--no-record-third-person-video',
]


def select_manifest_episode(args, parser):
    if not args.split:
        if args.eval_package is not None:
            parser.error('--eval-package requires --split')
        if not all((args.scene, args.object_split, args.platform_split,
                    args.dataset_root, args.episodes)):
            parser.error('Specify --split and its package, or all manual scene/dataset arguments')
        return None
    if any((args.scene, args.object_split, args.platform_split,
            args.dataset_root, args.episodes)):
        parser.error('Manifest selection cannot be combined with manual scene/dataset arguments')
    location = args.eval_package or os.environ.get("MOMANIP_EVAL_PACKAGE")
    if not location:
        parser.error("Specify --eval-package or set MOMANIP_EVAL_PACKAGE for a split manifest")
    package = Path(location).expanduser().resolve()
    manifest = package / 'splits' / args.split / 'manifest.json'
    rows = json.loads(manifest.read_text())['episodes']
    if not 0 <= args.row < len(rows):
        parser.error(f'--row must be in [0, {len(rows)})')
    row = rows[args.row]
    spec = json.loads((package / 'suite_definition.json').read_text())['splits'][args.split]
    args.scene = row['scene']
    args.object_split, args.platform_split = spec['object_split'], spec['platform_split']
    args.dataset_root = (manifest.parent / row['dataset_root']).resolve()
    if not args.dataset_root.is_relative_to(package):
        parser.error('Manifest dataset_root escapes the evaluation package')
    args.episodes = [row['episode_index']]
    return {'manifest': str(manifest), 'row_index': args.row, 'row': row}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot-profile", required=True, choices=sorted(ROBOT_PROFILES),
                   help="Select the robot profile that matches the dataset")
    p.add_argument("--asset-bundle", type=Path,
                   help="Defaults to the profile's mount variable (legacy: MOMANIP_ASSET_BUNDLE, "
                        "G1: MOMANIP_ASSET_BUNDLE_ROOT), then its released package")
    p.add_argument("--asset-runtime", type=Path,
                   help='Fresh runtime directory; defaults to a unique directory in the cache')
    p.add_argument("--eval-package", type=Path)
    p.add_argument("--split", choices=['id-new-route', 'object-ood', 'platform-ood', 'scene-ood', 'joint-ood'])
    p.add_argument("--row", type=int, default=0, help='Frozen manifest row, not dataset episode index')
    p.add_argument("--scene")
    p.add_argument("--object-split", choices=["train", "eval"])
    p.add_argument("--platform-split", choices=["train", "eval"])
    p.add_argument("--dataset-root", type=Path)
    p.add_argument("--episodes", type=int, nargs="+")
    p.add_argument("--output-dir", type=Path, help='New final output directory (OSS supported)')
    p.add_argument("--cache-root", type=Path,
                   default=os.environ.get('MOMANIP_CACHE_ROOT', PROJECT / '.cache/momanip'))
    p.add_argument("--gpu", type=int, help='Single physical GPU index on this host')
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--startup-timeout-sec", type=float, default=2700,
                   help='Hang limit before the first step (the first reset starts Kit and imports the scene)')
    p.add_argument("--hang-timeout-sec", type=float, default=900,
                   help='Hang limit between evaluator heartbeats after the first step')
    p.add_argument("--hang-attempts", type=int, default=2,
                   help='Evaluator runs allowed when a run hangs (a hang yields no result)')
    args, remaining = p.parse_known_args()
    if not args.preflight_only and args.output_dir is None:
        p.error('--output-dir is required for an actual evaluation')
    if args.hang_attempts < 1 or min(args.startup_timeout_sec, args.hang_timeout_sec) <= 0:
        p.error('--hang-attempts must be at least 1 and hang timeouts positive')
    if args.asset_bundle is None:
        profile = robot_profile(args.robot_profile)
        args.asset_bundle = Path(os.environ.get(profile.bundle_env) or profile.default_bundle)
        if not os.environ.get(profile.bundle_env) and not args.asset_bundle.is_dir():
            # The default lives in storage/, which a release tree does not have.
            p.error(f'No asset package: the {args.robot_profile} default {args.asset_bundle} does not exist; '
                    f'pass --asset-bundle or set {profile.bundle_env}')
    selection = select_manifest_episode(args, p)
    if args.gpu is not None:
        if args.gpu < 0:
            p.error('--gpu must be non-negative')
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
        count = int(os.environ.get('MOMANIP_CPU_AFFINITY_GPU_COUNT', '0'))
        if count > 0 and hasattr(os, 'sched_getaffinity'):
            cpus = sorted(os.sched_getaffinity(0))
            chunk = max(1, len(cpus) // count)
            os.sched_setaffinity(0, cpus[args.gpu * chunk:(args.gpu + 1) * chunk] or cpus)
    if args.asset_runtime is None:
        args.asset_runtime = args.cache_root / 'eval-assets' / uuid.uuid4().hex
    forbidden = (
        "--scene-config",
        "--navmesh-path",
        "--scene-obstacles",
        "--asset-filter-config",
    )
    if any(a.split("=")[0] in forbidden for a in remaining):
        p.error("Scene and asset paths are controlled by the verified bundle")
    metadata = [
        json.loads(
            (
                args.dataset_root / "extras" / f"episode_{i:06d}" / "ep_meta.json"
            ).read_text()
        )
        for i in args.episodes
    ]
    audit = bind_assets(
        bundle=args.asset_bundle,
        runtime=args.asset_runtime,
        scene=args.scene,
        object_split=args.object_split,
        platform_split=args.platform_split,
        metadata=metadata,
        dataset_root=args.dataset_root,
        robot=args.robot_profile,
    )
    print(json.dumps(audit, indent=2), flush=True)
    if args.preflight_only:
        return
    with EvaluationOutput(args.output_dir, args.cache_root) as output:
        # Isaac fast_shutdown can terminate the interpreter without Python
        # finally/__exit__ callbacks. Archive in a parent that never loads Kit.
        command = [
            sys.executable, '-m', 'long_horizon_vla.app.eval.momanip_pick_v0_eval_app',
            '--dataset-root', str(args.dataset_root),
            '--episodes', *map(str, args.episodes),
            '--scene-config', audit['scene_config'], '--navmesh-path', audit['navmesh'],
            '--scene-obstacles', audit['obstacles'],
            *(MANIFEST_DEFAULTS if selection is not None else []), *remaining,
            '--output-dir', str(output),
        ]
        execution = {
            'argv': sys.argv, 'evaluator_command': command, 'manifest_selection': selection,
            'robot_profile': args.robot_profile,
            'asset_runtime': str(args.asset_runtime.resolve()),
            'final_output_directory': str(args.output_dir.resolve()),
        }

        def record(attempts):
            (output / 'execution.json').write_text(json.dumps(
                {**execution, 'attempts': attempts}, indent=2) + '\n')

        attempts = run_with_watchdog(
            command, output, startup_timeout_s=args.startup_timeout_sec,
            stall_timeout_s=args.hang_timeout_sec, attempts=args.hang_attempts, on_attempt=record,
        )
        final = attempts[-1]
        if final['status'] == 'hang':
            raise RuntimeError(f'Evaluator hung on all {len(attempts)} attempts; diagnostics under watchdog/')
        if final['returncode'] != 0:
            raise subprocess.CalledProcessError(final['returncode'], command)
        if not (output / 'summary.json').is_file():
            raise RuntimeError('Evaluator exited without a completed summary; retaining partial output')
    print(f'Archived and verified evaluation: {args.output_dir.resolve()}', flush=True)


if __name__ == "__main__":
    main()
