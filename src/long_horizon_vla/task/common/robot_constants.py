from __future__ import annotations

DEFAULT_BASE_PRIM_PATH = "/World/robot"

# right arm rest position in base frame (used for return-to-rest metric)
RIGHT_ARM_REST_POS_IN_BASE: tuple[float, float, float] = (
    0.42485344,
    -0.25032043,
    0.34873998,
)

__all__ = ["DEFAULT_BASE_PRIM_PATH", "RIGHT_ARM_REST_POS_IN_BASE"]
