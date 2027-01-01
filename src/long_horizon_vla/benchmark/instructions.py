"""Compatibility entry point for launchers that load this file directly."""

if not __package__:
    # The batch driver loads the protocol by path, before importing the simulator.
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nav2manip_score.instructions import (
    PAPER_RELEASES, InstructionSource, add_cli_arguments, cli_source, select_release, sha256,
)

__all__ = ["PAPER_RELEASES", "InstructionSource", "add_cli_arguments", "cli_source", "select_release", "sha256"]
