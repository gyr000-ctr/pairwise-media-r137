"""foginject：体积雾注入（体积累加 + 高度衰减 + 风格化平滑边界）。

仅使用 Python 标准库。公开入口：

    from foginject import FogInject, GridSizeError, InjectRadiusError
"""

from .core import (
    HEIGHT_DECAY,
    FogInject,
    FogInjectError,
    FogGridError,
    GridSizeError,
    InjectRadiusError,
    InvalidGridSizeError,
    InvalidRadiusError,
    smoothstep,
)

__all__ = [
    "FogInject",
    "FogInjectError",
    "FogGridError",
    "GridSizeError",
    "InvalidGridSizeError",
    "InjectRadiusError",
    "InvalidRadiusError",
    "HEIGHT_DECAY",
    "smoothstep",
]
