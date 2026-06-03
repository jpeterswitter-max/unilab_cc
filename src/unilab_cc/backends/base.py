"""Minimized physics backend contract.

Principles (from first principles):
1. A physics engine does ONE thing: advance state given forces.
2. All sensory queries flow through a single ``read_sensors(spec)`` method.
3. The env DECLARES what it needs via ``SensorSpec``; the backend computes it in one batch.
4. No ``get_body_pos_w()``, ``get_dof_vel()``, etc. — those are derived from sensors.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ── Sensor specification ──────────────────────────────────────────────────


@dataclass
class SensorSpec:
    """Declarative sensor request from env to backend.

    The env sets ``True`` on each field it needs. The backend reads the spec
    and returns a dict with the corresponding keys. This eliminates the ~40
    individual getter methods on the old ``SimBackend``.

    Named sensors (``named_sensors``, ``named_bodies_pos``, etc.) accept
    lists of strings — the names registered in the robot model (MJCF/URDF).
    """

    # Base state
    base_pos: bool = False  # (N, 3)
    base_quat: bool = False  # (N, 4) — wxyz convention
    base_lin_vel: bool = False  # (N, 3) — world frame
    base_ang_vel: bool = False  # (N, 3) — world frame

    # Joint state
    dof_pos: bool = False  # (N, num_dof)
    dof_vel: bool = False  # (N, num_dof)

    # Named sensors (referenced by name from the model)
    named_sensors: list[str] = field(default_factory=list)

    # Named body kinematics in world frame
    named_bodies_pos: list[str] = field(default_factory=list)  # -> (N, len(names), 3)
    named_bodies_quat: list[str] = field(default_factory=list)  # -> (N, len(names), 4)

    # Named body kinematics in base-link frame
    named_bodies_pos_b: list[str] = field(default_factory=list)  # -> (N, len(names), 3)
    named_bodies_quat_b: list[str] = field(default_factory=list)  # -> (N, len(names), 4)

    # Contact / force
    contact_forces: list[str] = field(default_factory=list)  # -> (N, len(names), 3)

    # Terrain height scan (rough terrain only)
    height_scan: bool = False  # -> (N, num_points)

    # Actuator info
    actuator_ctrl_range: bool = False  # -> (num_actuators, 2)
    actuator_gains: bool = False  # -> {"kp": (N, nu), "kd": (N, nu)} or None

    # Model metadata (cold path only — NOT called during step)
    num_actuators: bool = False
    num_dof_vel: bool = False
    default_qpos: bool = False  # keyframe "home" qpos
    init_qvel: bool = False  # initial qvel

    def to_request_dict(self) -> dict[str, Any]:
        """Serialize to a dict suitable for backend dispatch logic."""
        result: dict[str, Any] = {}
        for field_name in [
            "base_pos", "base_quat", "base_lin_vel", "base_ang_vel",
            "dof_pos", "dof_vel", "height_scan",
            "actuator_ctrl_range", "actuator_gains",
            "num_actuators", "num_dof_vel", "default_qpos", "init_qvel",
        ]:
            if getattr(self, field_name):
                result[field_name] = True

        for list_field in [
            "named_sensors", "named_bodies_pos", "named_bodies_quat",
            "named_bodies_pos_b", "named_bodies_quat_b", "contact_forces",
        ]:
            val = getattr(self, list_field)
            if val:
                result[list_field] = list(val)

        return result


# ── Playback capabilities ─────────────────────────────────────────────────


@dataclass(frozen=True)
class BackendPlayCapabilities:
    """Backend-native play/render capabilities."""

    supports_native_interactive_renderer: bool = False
    supports_physics_state_playback: bool = False
    supports_native_video_capture: bool = False


# ── Domain randomization types (minimal, for the 4-method interface) ──────


@dataclass
class ResetRandomizationPayload:
    """Per-env physics randomization applied at reset time.

    All fields are optional — None means "keep default".
    """

    base_mass_delta: np.ndarray | None = None  # (N,)
    base_com_offset: np.ndarray | None = None  # (N, 3)
    gravity: np.ndarray | None = None  # (N, 3)
    geom_friction: np.ndarray | None = None  # (N, num_geoms)
    dof_armature: np.ndarray | None = None  # (N, num_dof)
    body_mass: np.ndarray | None = None  # (N, num_bodies)
    kp: np.ndarray | None = None  # (N, num_actuators)
    kd: np.ndarray | None = None  # (N, num_actuators)


@dataclass
class IntervalRandomizationPlan:
    """Per-step perturbation (push / force / velocity delta)."""

    body_linear_velocity_delta: np.ndarray | None = None  # (N, 3)
    body_force: np.ndarray | None = None  # (N, 3)
    body_ids: np.ndarray | None = None  # (N,) int — which body to apply to


# ── The minimized backend interface ───────────────────────────────────────


class SimBackend(abc.ABC):
    """Minimized physics backend — 4 core abstract methods.

    Subclasses: ``MuJoCoBackend``, ``MotrixBackend`` (future), ``NullBackend`` (testing).
    """

    backend_type: str = "unknown"

    # ── Core (all backends MUST implement) ───────────────────────────────

    @abc.abstractmethod
    def step(self, ctrl: np.ndarray, n_substeps: int = 1) -> dict | None:
        """Advance physics by ``n_substeps`` using control signal ``ctrl``.

        Args:
            ctrl: (num_envs, num_actuators) control signal.
            n_substeps: Number of physics substeps per control step.

        Returns:
            Optional timing dict, e.g. ``{"physics_ms": 1.2}``.
        """

    @abc.abstractmethod
    def set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: ResetRandomizationPayload | None = None,
    ) -> None:
        """Reset physics state for the given environment indices.

        Args:
            env_indices: (K,) int indices of envs to reset.
            qpos: (K, D) generalized positions.
            qvel: (K, D) generalized velocities.
            randomization: Optional per-env physics randomization.
        """

    @abc.abstractmethod
    def read_sensors(self, spec: SensorSpec) -> dict[str, np.ndarray]:
        """Batch-read sensors according to the specification.

        This is the SINGLE method env code uses to query physics state.
        It replaces all of: ``get_base_pos()``, ``get_base_quat()``,
        ``get_dof_pos()``, ``get_dof_vel()``, ``get_sensor_data()``,
        ``get_body_pos_w()``, ``get_body_quat_w()``, etc.

        Args:
            spec: What sensors the env needs this step.

        Returns:
            Dict mapping sensor keys to numpy arrays. Keys match the
            ``SensorSpec`` field names, with ``named_sensors`` returning
            a dict ``{name: array}`` under the ``"named_sensors"`` key.
        """

    @abc.abstractmethod
    def get_play_capabilities(self) -> BackendPlayCapabilities:
        """Return what playback features this backend supports."""

    # ── Lifecycle (optional, with default no-ops) ────────────────────────

    def materialize(self) -> None:
        """Finalize backend resources before training starts.

        Called once after all ``set_state`` / randomization setup is done.
        """

    def close(self) -> None:
        """Release backend resources."""

    # ── Optional callbacks ───────────────────────────────────────────────

    def set_pre_step_control(
        self, fn: Callable[[Any, np.ndarray], np.ndarray] | None
    ) -> None:
        """Register a per-physics-substep control converter (position-actuator envs).

        When set, the backend calls ``fn(model, ctrl)`` before each physics
        substep instead of applying ``ctrl`` directly.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support pre-step control"
        )

    # ── Optional: interval randomization (push/perturb) ──────────────────

    def apply_interval_randomization(
        self, plan: IntervalRandomizationPlan
    ) -> None:
        """Apply per-step perturbation (e.g., push robot).

        Called by the env before each physics step if configured.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support interval randomization"
        )

    # ── Optional: height scanning (rough terrain) ────────────────────────

    def create_height_scanner(self, spec: Any) -> Any:
        """Create a height-field scanner for terrain-aware spawning.

        Returns an object with a ``scan() -> np.ndarray`` method.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support height scanning"
        )

    # ── Optional: playback / rendering ───────────────────────────────────

    def init_renderer(self, **kwargs: Any) -> None:
        """Initialize backend-native rendering (interactive or headless)."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support native rendering"
        )

    def render(self) -> None:
        """Render one interactive frame."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support interactive rendering"
        )

    def get_physics_state(self) -> np.ndarray:
        """Return full physics state snapshot for offline playback."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support physics state export"
        )

    def get_playback_model(self, env_index: int | None = None) -> Any:
        """Return a playback model for one env."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support playback model access"
        )


# Bring Callable into scope for type hints
from collections.abc import Callable
