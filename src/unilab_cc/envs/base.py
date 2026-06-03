"""Base environment (NpEnv) — backend-agnostic step loop with auto-reset.

Ported from UniLab's ``base/np_env.py``, simplified for the new architecture.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from unilab_cc.backends.base import SimBackend


@dataclass
class EnvState:
    """State returned by ``env.step()``."""

    obs: dict[str, np.ndarray]
    reward: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    info: dict[str, Any]

    def replace(self, **updates: Any) -> "EnvState":
        return dataclasses.replace(self, **updates)


class BaseEnv(abc.ABC):
    """Backend-agnostic numpy environment base class.

    Subclasses MUST implement:
    - ``apply_action(actions, state) -> np.ndarray``
    - ``update_state(state) -> EnvState``
    - ``obs_groups_spec`` property
    """

    def __init__(self, backend: SimBackend, num_envs: int, ctrl_dt: float, max_episode_seconds: float):
        self._backend = backend
        self._num_envs = num_envs
        self._ctrl_dt = float(ctrl_dt)
        self._max_episode_steps = int(max_episode_seconds / ctrl_dt) if max_episode_seconds > 0 else None
        self._state: EnvState | None = None
        self._step_counter: int = 0
        self._autoreset: bool = True

    @property
    def num_envs(self) -> int:
        return self._num_envs

    @property
    def state(self) -> EnvState | None:
        return self._state

    @property
    @abc.abstractmethod
    def obs_groups_spec(self) -> dict[str, int]:
        """Observation group name → dimension."""

    @abc.abstractmethod
    def apply_action(self, actions: np.ndarray, state: EnvState) -> np.ndarray:
        """Convert policy actions to backend control signals."""

    @abc.abstractmethod
    def update_state(self, state: EnvState) -> EnvState:
        """Compute observations, reward, and termination from physics state."""

    # ── Lifecycle ────────────────────────────────────────────────────────

    def init_state(self) -> EnvState:
        """Create initial state and reset all environments."""
        obs = {
            k: np.zeros((self._num_envs, d), dtype=np.float32)
            for k, d in self.obs_groups_spec.items()
        }
        reward = np.zeros(self._num_envs, dtype=np.float32)
        terminated = np.ones(self._num_envs, dtype=bool)
        truncated = np.zeros(self._num_envs, dtype=bool)
        steps = np.random.randint(0, max(self._max_episode_steps or 1, 1), size=self._num_envs, dtype=np.uint32)
        info: dict = {"steps": steps}

        self._state = EnvState(obs, reward, terminated, truncated, info)
        self._reset_done_envs()
        return self._state

    def step(self, actions: np.ndarray) -> EnvState:
        """Core step loop: apply_action → backend.step → update_state → auto-reset."""
        import time

        t_total = time.perf_counter()

        if self._state is None:
            self.init_state()
        assert self._state is not None

        # 1. Convert actions to control signals
        t0 = time.perf_counter()
        ctrl = self.apply_action(actions, self._state)
        t_apply = time.perf_counter() - t0

        # 2. Physics step
        t0 = time.perf_counter()
        backend_result = self._backend.step(ctrl, int(self._ctrl_dt / 0.01))  # compute sim_substeps
        t_physics = time.perf_counter() - t0

        # 3. Compute observations, reward, termination
        t0 = time.perf_counter()
        self._state = self.update_state(self._state)
        t_update = time.perf_counter() - t0

        # 4. Truncation
        self._state.info["steps"] += 1
        self._step_counter += 1
        if self._max_episode_steps:
            self._state.truncated = self._state.info["steps"] >= self._max_episode_steps

        # 5. Auto-reset
        t0 = time.perf_counter()
        done = self._state.terminated | self._state.truncated
        if self._autoreset and np.any(done):
            self._reset_done_envs()
        t_reset = time.perf_counter() - t0

        # 6. NaN guard on reward
        np.nan_to_num(self._state.reward, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # Timing
        timing = self._state.info.setdefault("timing", {})
        timing["apply_action_ms"] = t_apply * 1000
        timing["physics_ms"] = t_physics * 1000
        timing["update_state_ms"] = t_update * 1000
        timing["reset_ms"] = t_reset * 1000
        timing["total_ms"] = (time.perf_counter() - t_total) * 1000

        return self._state

    def _reset_done_envs(self) -> None:
        """Reset environments that have terminated or been truncated."""
        assert self._state is not None
        done = self._state.terminated | self._state.truncated
        if not np.any(done):
            return

        env_indices = np.flatnonzero(done).astype(np.int32)
        self._state.info["steps"][env_indices] = 0
        self.reset(env_indices)

    @abc.abstractmethod
    def reset(self, env_indices: np.ndarray) -> None:
        """Reset the specified environments (called internally)."""

    def close(self) -> None:
        """Release resources."""
        self._backend.close()
