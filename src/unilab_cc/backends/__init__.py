"""Backend layer — physics engine abstraction.

Only the minimized ``SimBackend`` (4 core methods) is defined here.
Concrete implementations live in subpackages (``mujoco/``, etc.).
"""

from unilab_cc.backends.base import (
    BackendPlayCapabilities,
    IntervalRandomizationPlan,
    ResetRandomizationPayload,
    SensorSpec,
    SimBackend,
)

__all__ = [
    "SimBackend",
    "SensorSpec",
    "BackendPlayCapabilities",
    "ResetRandomizationPayload",
    "IntervalRandomizationPlan",
]
