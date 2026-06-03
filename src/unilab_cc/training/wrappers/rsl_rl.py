"""RSL-RL VecEnv wrapper — adapts QuadrupedLocomotionEnv to RSL-RL v5's API.

RSL-RL v5 expects:
- ``step(actions) -> (obs_td, rewards, dones, infos)`` — TensorDict-based
- ``get_observations() -> TensorDict``
- ``cfg`` attribute with ``num_steps_per_env`` and other settings
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDict

from unilab_cc.envs.quadruped import QuadrupedLocomotionEnv


@dataclass
class _EnvCfg:
    """Minimal env config for RSL-RL compatibility."""
    num_steps_per_env: int = 24


class RslRlVecEnvWrapper:
    """Wraps a ``QuadrupedLocomotionEnv`` for RSL-RL v5's on-policy runner."""

    def __init__(self, env: QuadrupedLocomotionEnv, device: str = "cuda"):
        self._env = env
        self.num_envs = env.num_envs
        self.cfg = _EnvCfg()

        spec = env.obs_groups_spec
        self.num_actor_obs = spec["obs"]
        self.num_critic_obs = spec.get("critic", spec["obs"])
        self.num_actions = env._num_dof

        self.device = device
        self._dtype = torch.float32

        # RSL-RL expected attributes for episode length management
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.int32, device=device)
        self.max_episode_length = (
            env._max_episode_steps if env._max_episode_steps else 1000
        )

    def get_observations(self) -> TensorDict:
        """Return current observations as a TensorDict."""
        state = self._env.state
        if state is None:
            self._env.init_state()
            state = self._env.state
        assert state is not None

        return TensorDict(
            {
                "obs": torch.from_numpy(state.obs["obs"]).to(device=self.device, dtype=self._dtype),
                "critic": torch.from_numpy(state.obs.get("critic", state.obs["obs"])).to(
                    device=self.device, dtype=self._dtype
                ),
            },
            batch_size=[self.num_envs],
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Step the environment.

        Args:
            actions: (num_envs, num_actions) on device.

        Returns:
            (obs_td, rewards, dones, infos) — RSL-RL v5 expects TensorDict obs.
        """
        actions_np = actions.cpu().numpy()
        state = self._env.step(actions_np)

        obs_td = TensorDict(
            {
                "obs": torch.from_numpy(state.obs["obs"]).to(device=self.device, dtype=self._dtype),
                "critic": torch.from_numpy(state.obs.get("critic", state.obs["obs"])).to(
                    device=self.device, dtype=self._dtype
                ),
            },
            batch_size=[self.num_envs],
        )

        rewards = torch.from_numpy(state.reward).to(device=self.device, dtype=self._dtype)
        dones = torch.from_numpy(state.terminated | state.truncated).to(device=self.device)

        # Build info dict with timeout bootstrap info
        infos: dict = {}
        log = state.info.get("log", {})
        for k, v in log.items():
            if isinstance(v, (int, float)):
                infos[k] = float(v)

        # Timeout info for bootstrap (RSL-RL uses "time_outs" key)
        if self._env._max_episode_steps:
            timeouts = torch.from_numpy(
                state.info.get("steps", np.zeros(self.num_envs, dtype=np.uint32))
                >= self._env._max_episode_steps
            ).to(device=self.device)
            infos["time_outs"] = timeouts

        return obs_td, rewards, dones, infos


import numpy as np
