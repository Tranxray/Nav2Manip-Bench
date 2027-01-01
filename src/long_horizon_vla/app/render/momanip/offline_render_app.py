"""Render one completed expert recording into a local directory."""

from __future__ import annotations

import argparse
from pathlib import Path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-run-root", required=True, help="Directory from render-stage produce")
    parser.add_argument("--shard-path", required=True, help="Fresh output directory")
    parser.add_argument("--offline-render-config", default="offline_render_config.json")
    parser.add_argument("--event-config-path")
    parser.add_argument("--record-fps", type=int)
    parser.add_argument("--record-per-render-step", type=int)
    parser.add_argument("--episode-warmup-render-steps", type=int)
    parser.add_argument("--record-depth", action=argparse.BooleanOptionalAction)
    parser.add_argument("--record-segmentation", action=argparse.BooleanOptionalAction)
    parser.add_argument("--producer-done-file", help="Optional completion marker from the replay driver")
    # Accepted for old replay commands. Producers now finish before rendering.
    parser.add_argument("--post-producer-completion-timeout-sec", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if "?" in args.shard_path or "://" in args.shard_path:
        parser.error("--shard-path must be a local directory")
    if args.producer_done_file and Path(args.producer_done_file).read_text().strip() != "0":
        parser.error("Producer did not finish successfully")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    from long_horizon_vla.app.render.momanip.directory_metadata_cache import enable_directory_metadata_cache

    enable_directory_metadata_cache()
    from long_horizon_vla.app.render.momanip._offline_render_runtime import run

    run(args)


if __name__ == "__main__":
    main()
