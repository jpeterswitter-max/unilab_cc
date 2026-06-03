"""MuJoCo backend implementing the minimized SimBackend interface.

Uses MuJoCo's ``BatchEnvPool`` for vectorized simulation.
All sensor queries go through ``read_sensors(spec)`` — a single batch method
that returns all requested data in one call.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from mujoco.batch_env import BatchEnvPool

from unilab_cc.backends.base import (
    BackendPlayCapabilities,
    IntervalRandomizationPlan,
    ResetRandomizationPayload,
    SensorSpec,
    SimBackend,
)


def _root_state_dims(model: mujoco.MjModel) -> tuple[int, int]:
    """Return (root_qpos_dim, root_qvel_dim) for the free joint (if any)."""
    if model.njnt > 0 and int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
        return 7, 6
    return 0, 0


class MuJoCoBackend(SimBackend):
    """MuJoCo physics backend — minimal implementation.

    Only exposes the 4 core methods + materialize/close lifecycle.
    """

    backend_type = "mujoco"

    def __init__(
        self,
        model_file: str,
        num_envs: int,
        sim_dt: float = 0.01,
        *,
        base_name: str | None = None,
        position_actuator_gains: dict | None = None,
        iterations: int | None = None,
    ):
        """Initialize the MuJoCo backend.

        Args:
            model_file: Path to the MJCF/XML scene file.
            num_envs: Number of parallel environments.
            sim_dt: Physics timestep.
            base_name: Name of the base/root body (for kinematics views).
            position_actuator_gains: Optional ``{"kp": ..., "kd": ...}`` overrides.
            iterations: Optional MuJoCo solver iteration count override.
        """
        self._model_file = str(model_file)
        self._num_envs = num_envs
        self._sim_dt = float(sim_dt)
        self._base_name = base_name
        self._iterations = iterations

        # Load and configure model
        self._model = mujoco.MjModel.from_xml_path(self._model_file)
        self._model.opt.timestep = self._sim_dt
        if self._iterations is not None:
            self._model.opt.iterations = int(self._iterations)
        if position_actuator_gains is not None:
            self._apply_position_actuator_gains(self._model, **position_actuator_gains)

        # State layout
        self.nq = self._model.nq
        self.nv = self._model.nv
        self._root_qpos_dim, self._root_qvel_dim = _root_state_dims(self._model)
        self._num_dof = self.nq - self._root_qpos_dim
        self._num_dof_vel = self.nv - self._root_qvel_dim

        # Base body ID
        self._base_body_id: int = -1
        if base_name is not None:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, base_name)
            if bid >= 0:
                self._base_body_id = int(bid)

        # Full physics state buffer
        nstate = mujoco.mj_stateSize(self._model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self._physics_state = np.zeros((num_envs, nstate), dtype=np.float64)
        # Initialize all envs with default qpos0
        self._physics_state[:, 1 : 1 + self._model.nq] = self._model.qpos0

        # Sensor data buffer
        self._sensor_data = np.zeros((num_envs, self._model.nsensordata), dtype=np.float64)

        # Build sensor name → index mapping
        self._sensor_indices: dict[str, list[int]] = {}
        self._sensor_start: dict[str, int] = {}
        self._sensor_dim: dict[str, int] = {}
        for i in range(self._model.nsensor):
            name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name:
                adr = self._model.sensor_adr[i]
                dim = self._model.sensor_dim[i]
                self._sensor_indices[name] = list(range(adr, adr + dim))
                self._sensor_start[name] = adr
                self._sensor_dim[name] = dim

        # Batch env pool (created on materialize)
        self._pool: BatchEnvPool | None = None

        # Push/force scratch
        self._pending_xfrc_applied = np.zeros((num_envs, 6 * self._model.nbody), dtype=np.float64)

    # ── Model configuration helpers ──────────────────────────────────────

    @staticmethod
    def _apply_position_actuator_gains(
        model: mujoco.MjModel,
        *,
        kp: float | np.ndarray,
        kd: float | np.ndarray,
    ) -> None:
        kp_arr = np.asarray(kp, dtype=np.float64)
        kd_arr = np.asarray(kd, dtype=np.float64)
        model.actuator_gainprm[:, 0] = kp_arr
        model.actuator_biasprm[:, 1] = -kp_arr
        model.actuator_biasprm[:, 2] = -kd_arr

    # ── Lifecycle ────────────────────────────────────────────────────────

    def materialize(self) -> None:
        """Create the BatchEnvPool and initialize physics state."""
        if self._pool is not None:
            return
        self._pool = BatchEnvPool(
            self._model,
            nbatch=self._num_envs,
        )
        # Initialize sensor data by running one forward pass
        sensor_init = self._pool.forward(self._physics_state)
        self._sensor_data[:] = np.asarray(sensor_init, dtype=np.float64)

    def close(self) -> None:
        """Release backend resources."""
        self._pool = None
        self._physics_state = np.array([])
        self._sensor_data = np.array([])

    # ── Core: step ───────────────────────────────────────────────────────

    def step(self, ctrl: np.ndarray, n_substeps: int = 1) -> dict | None:
        """Advance physics by n_substeps using control signal ctrl.

        Args:
            ctrl: (num_envs, num_actuators) control signal.
            n_substeps: Number of physics substeps.

        Returns:
            Timing dict with ``physics_ms``.
        """
        if self._pool is None:
            raise RuntimeError("MuJoCoBackend.materialize() must be called before step()")

        t0 = time.perf_counter()

        control_traj = np.broadcast_to(
            ctrl[:, None, :], (self._num_envs, n_substeps, ctrl.shape[-1])
        )
        control_spec = int(mujoco.mjtState.mjSTATE_CTRL)

        # Apply pending external forces (push perturbations)
        if np.any(self._pending_xfrc_applied):
            control_spec |= int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)
            xfrc_traj = np.broadcast_to(
                self._pending_xfrc_applied[:, None, :],
                (self._num_envs, n_substeps, self._pending_xfrc_applied.shape[-1]),
            )
            control_traj = np.concatenate((control_traj, xfrc_traj), axis=-1)
            self._pending_xfrc_applied.fill(0.0)

        state_np, sensor_np = self._pool.step(
            self._physics_state,
            nstep=n_substeps,
            control=control_traj,
            control_spec=control_spec,
            return_sensor=True,
        )

        self._physics_state[:] = state_np
        self._sensor_data[:] = sensor_np

        physics_ms = (time.perf_counter() - t0) * 1000.0
        return {"timing": {"physics_ms": physics_ms}}

    # ── Core: set_state ──────────────────────────────────────────────────

    def set_state(
        self,
        env_indices: np.ndarray,
        qpos: np.ndarray,
        qvel: np.ndarray,
        randomization: ResetRandomizationPayload | None = None,
    ) -> None:
        """Reset physics state for the given environments."""
        if self._pool is None:
            raise RuntimeError("MuJoCoBackend.materialize() must be called before set_state()")

        # Write qpos (state layout: [time(1), qpos(nq), qvel(nv), ...])
        qpos_start = 1
        for i, env_id in enumerate(env_indices):
            self._physics_state[env_id, qpos_start : qpos_start + self.nq] = qpos[i]

        # Write qvel
        qvel_start = 1 + self.nq
        for i, env_id in enumerate(env_indices):
            self._physics_state[env_id, qvel_start : qvel_start + self.nv] = qvel[i]

        # Apply randomization via BatchEnvPool reset
        mj_randomization = None
        if randomization is not None:
            mj_randomization = self._build_mj_randomization(randomization, env_indices)

        # pool.reset expects initial_state with shape (len(env_ids), nstate)
        reset_state = self._physics_state[env_indices]
        reset_state_np, _ = self._pool.reset(
            list(env_indices), reset_state, randomization=mj_randomization
        )
        self._physics_state[env_indices] = reset_state_np

    def _build_mj_randomization(
        self, payload: ResetRandomizationPayload, env_indices: np.ndarray
    ) -> dict:
        """Convert our randomization payload to MuJoCo's format."""
        result: dict = {}
        # Map our payload fields to MuJoCo's expected keys
        if payload.base_mass_delta is not None:
            result["base_mass_delta"] = payload.base_mass_delta[env_indices]
        if payload.base_com_offset is not None:
            result["base_com_offset"] = payload.base_com_offset[env_indices]
        if payload.gravity is not None:
            result["gravity"] = payload.gravity[env_indices]
        if payload.geom_friction is not None:
            result["geom_friction"] = payload.geom_friction[env_indices]
        if payload.dof_armature is not None:
            result["dof_armature"] = payload.dof_armature[env_indices]
        if payload.body_mass is not None:
            result["body_mass"] = payload.body_mass[env_indices]
        if payload.kp is not None:
            result["kp"] = payload.kp[env_indices]
        if payload.kd is not None:
            result["kd"] = payload.kd[env_indices]
        return result if result else None

    # ── Core: read_sensors ───────────────────────────────────────────────

    def read_sensors(self, spec: SensorSpec) -> dict[str, np.ndarray]:
        """Batch-read all sensors declared in the spec.

        This is the SINGLE method env code uses to query the physics engine.
        """
        result: dict[str, np.ndarray] = {}

        # Base state (from physics_state views)
        idx_qpos = 1
        if spec.base_pos:
            result["base_pos"] = np.asarray(
                self._physics_state[:, idx_qpos : idx_qpos + 3], dtype=np.float32
            )
        if spec.base_quat:
            result["base_quat"] = np.asarray(
                self._physics_state[:, idx_qpos + 3 : idx_qpos + 7], dtype=np.float32
            )
        idx_qvel = 1 + self.nq
        if spec.base_lin_vel:
            result["base_lin_vel"] = np.asarray(
                self._physics_state[:, idx_qvel : idx_qvel + 3], dtype=np.float32
            )
        if spec.base_ang_vel:
            result["base_ang_vel"] = np.asarray(
                self._physics_state[:, idx_qvel + 3 : idx_qvel + 6], dtype=np.float32
            )

        # Joint state
        dof_pos_start = idx_qpos + self._root_qpos_dim
        dof_vel_start = idx_qvel + self._root_qvel_dim
        if spec.dof_pos:
            result["dof_pos"] = np.asarray(
                self._physics_state[:, dof_pos_start : dof_pos_start + self._num_dof],
                dtype=np.float32,
            )
        if spec.dof_vel:
            result["dof_vel"] = np.asarray(
                self._physics_state[:, dof_vel_start : dof_vel_start + self._num_dof_vel],
                dtype=np.float32,
            )

        # Named sensors
        if spec.named_sensors:
            named = {}
            for name in spec.named_sensors:
                if name in self._sensor_start:
                    adr = self._sensor_start[name]
                    dim = self._sensor_dim[name]
                    named[name] = np.asarray(
                        self._sensor_data[:, adr : adr + dim], dtype=np.float32
                    )
                else:
                    # Sensor not in model — return zeros with guessed dim
                    named[name] = np.zeros((self._num_envs, 3), dtype=np.float32)
            result["named_sensors"] = named

        # Named body positions (world frame) — via sensor data or computed
        if spec.named_bodies_pos:
            result["named_bodies_pos"] = self._read_body_positions(
                spec.named_bodies_pos, world_frame=True
            )
        if spec.named_bodies_quat:
            result["named_bodies_quat"] = self._read_body_quaternions(
                spec.named_bodies_quat, world_frame=True
            )
        if spec.named_bodies_pos_b:
            result["named_bodies_pos_b"] = self._read_body_positions(
                spec.named_bodies_pos_b, world_frame=False
            )
        if spec.named_bodies_quat_b:
            result["named_bodies_quat_b"] = self._read_body_quaternions(
                spec.named_bodies_quat_b, world_frame=False
            )

        # Contact forces (via force sensors)
        if spec.contact_forces:
            result["contact_forces"] = self._read_contact_forces(spec.contact_forces)

        # Actuator info (cold-path metadata)
        if spec.actuator_ctrl_range:
            result["actuator_ctrl_range"] = np.asarray(
                self._model.actuator_ctrlrange, dtype=np.float32
            ).copy()
        if spec.actuator_gains:
            kp = np.asarray(self._model.actuator_gainprm[:, 0], dtype=np.float32)
            kd = np.asarray(-self._model.actuator_biasprm[:, 2], dtype=np.float32)
            result["actuator_gains"] = {"kp": kp, "kd": kd}
        if spec.num_actuators:
            result["num_actuators"] = self._model.nu
        if spec.num_dof_vel:
            result["num_dof_vel"] = self._num_dof_vel
        if spec.default_qpos:
            result["default_qpos"] = np.asarray(self._model.qpos0, dtype=np.float32).copy()
        if spec.init_qvel:
            result["init_qvel"] = np.zeros(self.nv, dtype=np.float32)

        return result

    def _read_body_positions(
        self, body_names: list[str], *, world_frame: bool
    ) -> np.ndarray:
        """Read body positions via MuJoCo sensor data (if available)."""
        prefix = "track_pos_w" if world_frame else "track_pos_b"
        result = np.zeros((self._num_envs, len(body_names), 3), dtype=np.float32)
        for i, name in enumerate(body_names):
            sensor_name = f"{prefix}_{name}"
            if sensor_name in self._sensor_start:
                adr = self._sensor_start[sensor_name]
                result[:, i, :] = self._sensor_data[:, adr : adr + 3]
        return result

    def _read_body_quaternions(
        self, body_names: list[str], *, world_frame: bool
    ) -> np.ndarray:
        """Read body quaternions via MuJoCo sensor data (if available)."""
        prefix = "track_quat_w" if world_frame else "track_quat_b"
        result = np.zeros((self._num_envs, len(body_names), 4), dtype=np.float32)
        result[:, :, 0] = 1.0  # identity quaternion default
        for i, name in enumerate(body_names):
            sensor_name = f"{prefix}_{name}"
            if sensor_name in self._sensor_start:
                adr = self._sensor_start[sensor_name]
                result[:, i, :] = self._sensor_data[:, adr : adr + 4]
        return result

    def _read_contact_forces(self, sensor_names: list[str]) -> np.ndarray:
        """Read contact force sensors."""
        result = np.zeros((self._num_envs, len(sensor_names), 3), dtype=np.float32)
        for i, name in enumerate(sensor_names):
            if name in self._sensor_start:
                adr = self._sensor_start[name]
                dim = self._sensor_dim[name]
                data = self._sensor_data[:, adr : adr + dim]
                if data.shape[1] <= 3:
                    result[:, i, : data.shape[1]] = data
                else:
                    result[:, i, :3] = data[:, :3]
        return result

    # ── Core: capabilities ───────────────────────────────────────────────

    def get_play_capabilities(self) -> BackendPlayCapabilities:
        return BackendPlayCapabilities(
            supports_physics_state_playback=True,
        )

    # ── Domain randomization ─────────────────────────────────────────────

    def apply_interval_randomization(self, plan: IntervalRandomizationPlan) -> None:
        """Apply push/force perturbation via xfrc_applied."""
        if plan.body_force is not None and plan.body_ids is not None:
            for i, env_id in enumerate(range(self._num_envs)):
                bid = plan.body_ids[i] if i < len(plan.body_ids) else plan.body_ids[0]
                force = plan.body_force[i] if i < len(plan.body_force) else plan.body_force[0]
                xfrc_start = 6 * int(bid)
                self._pending_xfrc_applied[env_id, xfrc_start : xfrc_start + 3] = force

    # ── Properties (convenience) ─────────────────────────────────────────

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def num_actuators(self) -> int:
        return self._model.nu

    @property
    def num_dof(self) -> int:
        return self._num_dof

    @property
    def num_dof_vel(self) -> int:
        return self._num_dof_vel

    def get_sensor_data(self, name: str) -> np.ndarray:
        """Convenience: read a single named sensor (backward compat)."""
        if name in self._sensor_start:
            adr = self._sensor_start[name]
            dim = self._sensor_dim[name]
            return np.asarray(self._sensor_data[:, adr : adr + dim], dtype=np.float32)
        raise KeyError(f"Sensor '{name}' not found in MuJoCo model")
