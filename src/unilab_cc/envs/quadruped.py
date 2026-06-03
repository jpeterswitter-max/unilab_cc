"""Generic quadruped locomotion environment.

A SINGLE environment class handles ALL quadruped robots (Go1, Go2, Go2W, etc.).
Robot differences are pure DATA in the robot YAML file — zero Python code
required to add a new quadruped.

Principles:
- Reads robot spec (YAML) for DOF count, joint names, sensor mappings, gait.
- Reads task spec (YAML) for observation layout, reward function, commands.
- Uses ``SensorSpec`` to batch-request exactly what it needs from the backend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from unilab_cc.backends.base import SensorSpec
from unilab_cc.backends.mujoco.backend import MuJoCoBackend
from unilab_cc.envs.base import BaseEnv, EnvState
from unilab_cc.reward.dispatch import RewardContext, dispatch_rewards, load_reward_spec


class QuadrupedLocomotionEnv(BaseEnv):
    """Generic quadruped locomotion environment.

    Args:
        robot_cfg: Path to robot YAML or pre-loaded dict.
        task_cfg: Path to task YAML or pre-loaded dict.
        num_envs: Number of parallel environments.
    """

    def __init__(
        self,
        robot_cfg: str | dict,
        task_cfg: str | dict,
        num_envs: int = 1024,
    ):
        # Load configs
        if isinstance(robot_cfg, str):
            with open(robot_cfg) as f:
                self._robot = yaml.safe_load(f)
        else:
            self._robot = robot_cfg

        if isinstance(task_cfg, str):
            with open(task_cfg) as f:
                self._task = yaml.safe_load(f)
        else:
            self._task = task_cfg

        # Extract key parameters
        robot_name = self._robot["name"]
        self._num_dof = self._robot["dof"]["count"]
        self._default_angles = np.array(self._robot["dof"]["default_angles"], dtype=np.float32)
        self._action_scale = float(self._robot["actuators"]["action_scale"])
        self._num_feet = len(self._robot["legs"])
        sim_dt = float(self._robot["physics"]["sim_dt"])
        ctrl_dt = float(self._robot["physics"]["ctrl_dt"])
        max_episode_seconds = float(self._task["env"]["max_episode_seconds"])
        model_file = self._robot["model"]["file"]
        base_name = self._robot["model"].get("base_name", "base")
        kp = float(self._robot["actuators"]["kp"])
        kd = float(self._robot["actuators"]["kd"])
        self._gait_frequency = float(self._robot["gait"]["frequency"])
        self._gait_phase_offset = np.array(
            [self._robot["gait"]["phase_offset"][leg["name"]] for leg in self._robot["legs"]],
            dtype=np.float32,
        )
        self._termination_gravity_threshold = float(
            self._robot["termination"]["base_height_min"]
        )

        # Resolve model file path relative to project root
        if not Path(model_file).is_absolute():
            # __file__ = src/unilab_cc/envs/quadruped.py
            # project_root = ../../../ = unilab_cc/
            project_root = Path(__file__).parent.parent.parent.parent
            model_file = str(project_root / model_file)

        # Create backend
        self._backend = MuJoCoBackend(
            model_file=model_file,
            num_envs=num_envs,
            sim_dt=sim_dt,
            base_name=base_name,
            position_actuator_gains={"kp": kp, "kd": kd},
        )
        self._backend.materialize()

        # Read actuator control range from backend
        ctrl_range_spec = SensorSpec(actuator_ctrl_range=True)
        ctrl_info = self._backend.read_sensors(ctrl_range_spec)
        self._ctrl_range = ctrl_info["actuator_ctrl_range"]

        super().__init__(
            backend=self._backend,
            num_envs=num_envs,
            ctrl_dt=ctrl_dt,
            max_episode_seconds=max_episode_seconds,
        )

        # Sensor mappings from robot YAML
        self._sensor_map = self._robot["sensors"]

        # Parse observation spec
        self._obs_spec_actor = self._task["observation"]["groups"]["actor"]
        self._obs_spec_critic = self._task["observation"]["groups"]["critic"]
        obs_noise = self._task["observation"].get("noise", {})
        self._obs_noise_level = float(obs_noise.get("level", 0.0))
        self._obs_noise_scales: dict[str, float] = {}

        # Build observation dimensions
        self._obs_actor_dim = self._compute_obs_dim(self._obs_spec_actor)
        self._obs_critic_dim = self._compute_obs_dim(self._obs_spec_critic)

        # Parse reward spec
        self._reward_specs = load_reward_spec(self._task["reward"])
        self._enable_reward_log = True

        # Gait phase state
        self.phase = np.zeros(num_envs, dtype=np.float32)
        self.feet_phase = np.zeros((num_envs, self._num_feet), dtype=np.float32)

        # Command sampling state
        cmd_ranges = self._task["commands"]["ranges"]
        self._cmd_ranges = {
            "lin_vel_x": cmd_ranges["lin_vel_x"],
            "lin_vel_y": cmd_ranges["lin_vel_y"],
            "ang_vel_yaw": cmd_ranges["ang_vel_yaw"],
        }
        self._cmd_resampling_time = float(self._task["commands"]["resampling_time"])
        self._commands = np.zeros((num_envs, 3), dtype=np.float32)
        self._cmd_step_counter = np.zeros(num_envs, dtype=np.int32)
        self._resample_all_commands()

        # Action history
        self._last_actions = np.zeros((num_envs, self._num_dof), dtype=np.float32)

        # Initialize env state
        self.init_state()

    # ── Observation spec parsing ─────────────────────────────────────────

    def _compute_obs_dim(self, obs_spec: list[dict]) -> int:
        """Compute total observation dimension from the YAML spec."""
        total = 0
        for entry in obs_spec:
            if "include" in entry:
                ref_name = entry["include"]
                if ref_name == "actor":
                    total += self._obs_actor_dim
                elif ref_name == "critic":
                    total += self._obs_critic_dim
                continue
            source = entry["source"]
            dim = self._source_dim(source)
            total += dim
        return total

    def _source_dim(self, source: str) -> int:
        """Return the dimension of a named observation source."""
        dims = {
            "base_angvel": 3,
            "gravity": 3,
            "dof_diff": self._num_dof,
            "dof_vel": self._num_dof,
            "last_action": self._num_dof,
            "command": 3,
            "feet_phase": self._num_feet,
            "base_linvel": 3,
        }
        return dims.get(source, 0)

    # ── Commands ─────────────────────────────────────────────────────────

    def _resample_all_commands(self) -> None:
        """Resample velocity commands for all environments."""
        rng = np.random.default_rng()
        self._commands[:, 0] = rng.uniform(
            self._cmd_ranges["lin_vel_x"][0],
            self._cmd_ranges["lin_vel_x"][1],
            size=self._num_envs,
        ).astype(np.float32)
        self._commands[:, 1] = rng.uniform(
            self._cmd_ranges["lin_vel_y"][0],
            self._cmd_ranges["lin_vel_y"][1],
            size=self._num_envs,
        ).astype(np.float32)
        self._commands[:, 2] = rng.uniform(
            self._cmd_ranges["ang_vel_yaw"][0],
            self._cmd_ranges["ang_vel_yaw"][1],
            size=self._num_envs,
        ).astype(np.float32)

    def _resample_commands(self, env_indices: np.ndarray) -> None:
        """Resample commands for specific environments."""
        n = len(env_indices)
        rng = np.random.default_rng()
        self._commands[env_indices, 0] = rng.uniform(
            self._cmd_ranges["lin_vel_x"][0],
            self._cmd_ranges["lin_vel_x"][1],
            size=n,
        ).astype(np.float32)
        self._commands[env_indices, 1] = rng.uniform(
            self._cmd_ranges["lin_vel_y"][0],
            self._cmd_ranges["lin_vel_y"][1],
            size=n,
        ).astype(np.float32)
        self._commands[env_indices, 2] = rng.uniform(
            self._cmd_ranges["ang_vel_yaw"][0],
            self._cmd_ranges["ang_vel_yaw"][1],
            size=n,
        ).astype(np.float32)

    # ── Core env methods ─────────────────────────────────────────────────

    @property
    def obs_groups_spec(self) -> dict[str, int]:
        return {"obs": self._obs_actor_dim, "critic": self._obs_critic_dim}

    def apply_action(self, actions: np.ndarray, state: EnvState) -> np.ndarray:
        """Convert policy actions to position targets."""
        self._last_actions = actions.astype(np.float32)
        ctrl = actions * self._action_scale + self._default_angles
        return ctrl.astype(np.float64)

    def update_state(self, state: EnvState) -> EnvState:
        """Compute observations, reward, and termination from physics state."""

        # 1. Update gait phase
        self.phase = np.fmod(self.phase + self._ctrl_dt * self._gait_frequency, 1.0)
        for i in range(self._num_feet):
            self.feet_phase[:, i] = np.fmod(self.phase + self._gait_phase_offset[i], 1.0)

        # 2. Build SensorSpec based on what we need
        spec = SensorSpec(
            base_lin_vel=True,
            base_ang_vel=True,
            dof_pos=True,
            dof_vel=True,
            named_sensors=list(
                set(
                    [self._sensor_map["base_linvel"]]
                    + [self._sensor_map["base_angvel"]]
                    + [self._sensor_map["gravity"]]
                    + self._sensor_map.get("feet_force", [])
                    + self._sensor_map.get("feet_pos", [])
                )
            ),
            contact_forces=self._sensor_map.get("feet_force", []),
            named_bodies_pos=[
                leg["foot_body"] for leg in self._robot["legs"]
            ],
        )

        # 3. Read sensors from backend
        sensor_data = self._backend.read_sensors(spec)

        # 4. Extract named sensor values
        named = sensor_data.get("named_sensors", {})
        base_linvel = named.get(self._sensor_map["base_linvel"], np.zeros((self._num_envs, 3), dtype=np.float32))
        base_angvel = named.get(self._sensor_map["base_angvel"], np.zeros((self._num_envs, 3), dtype=np.float32))
        gravity = named.get(self._sensor_map["gravity"], np.zeros((self._num_envs, 3), dtype=np.float32))
        dof_pos = sensor_data.get("dof_pos", np.zeros((self._num_envs, self._num_dof), dtype=np.float32))
        dof_vel = sensor_data.get("dof_vel", np.zeros((self._num_envs, self._num_dof), dtype=np.float32))

        # Feet force and position
        feet_force_sensors = self._sensor_map.get("feet_force", [])
        feet_force = np.zeros((self._num_envs, self._num_feet, 3), dtype=np.float32)
        for i, sname in enumerate(feet_force_sensors):
            if sname in named:
                fdata = named[sname]
                feet_force[:, i, : min(fdata.shape[1], 3)] = fdata[:, : min(fdata.shape[1], 3)]

        feet_pos_sensors = self._sensor_map.get("feet_pos", [])
        feet_pos = np.zeros((self._num_envs, self._num_feet, 3), dtype=np.float32)
        for i, sname in enumerate(feet_pos_sensors):
            if sname in named:
                feet_pos[:, i, :] = named[sname][:, :3]

        # 5. Resample commands
        cmd_resample_steps = int(self._cmd_resampling_time / self._ctrl_dt)
        self._cmd_step_counter += 1
        resample_mask = self._cmd_step_counter >= cmd_resample_steps
        if np.any(resample_mask):
            self._resample_commands(np.flatnonzero(resample_mask))
            self._cmd_step_counter[resample_mask] = 0

        # 6. Compute observation
        obs_dict = self._build_observation(
            base_linvel=base_linvel,
            base_angvel=base_angvel,
            gravity=gravity,
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            command=self._commands,
            last_actions=self._last_actions,
        )

        # 7. Compute reward
        reward_ctx = RewardContext(
            num_envs=self._num_envs,
            base_linvel=base_linvel,
            base_angvel=base_angvel,
            gravity=gravity,
            dof_pos=dof_pos,
            dof_vel=dof_vel,
            dof_diff=dof_pos - self._default_angles,
            command=self._commands,
            current_actions=self._last_actions,
            last_actions=state.info.get("last_actions", self._last_actions),
            base_height=base_linvel[:, 2:3],
            feet_force=feet_force,
            feet_pos=feet_pos,
            feet_phase=self.feet_phase,
            gait_frequency=self._gait_frequency,
            commands=self._commands,
        )
        reward, log_dict = dispatch_rewards(
            self._reward_specs,
            reward_ctx,
            ctrl_dt=self._ctrl_dt,
            enable_log=self._enable_reward_log,
        )

        # 8. Termination check
        terminated = gravity[:, 2] <= self._termination_gravity_threshold

        # 9. Update info
        info = dict(state.info)
        info["commands"] = self._commands
        info["last_actions"] = self._last_actions
        info["current_actions"] = self._last_actions
        if log_dict:
            info["log"] = log_dict

        return EnvState(
            obs=obs_dict,
            reward=reward,
            terminated=terminated,
            truncated=state.truncated,
            info=info,
        )

    def _build_observation(
        self,
        base_linvel: np.ndarray,
        base_angvel: np.ndarray,
        gravity: np.ndarray,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        command: np.ndarray,
        last_actions: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Build observation dict from the YAML observation spec."""

        dof_diff = dof_pos - self._default_angles

        # Source value lookup
        sources: dict[str, np.ndarray] = {
            "base_linvel": base_linvel,
            "base_angvel": base_angvel,
            "gravity": gravity,
            "dof_diff": dof_diff,
            "dof_vel": dof_vel,
            "last_action": last_actions,
            "command": command,
            "feet_phase": self.feet_phase,
        }

        def build_group(spec: list[dict]) -> np.ndarray:
            parts: list[np.ndarray] = []
            for entry in spec:
                if "include" in entry:
                    # Include another group
                    ref_name = entry["include"]
                    if ref_name == "actor":
                        ref_spec = self._obs_spec_actor
                    elif ref_name == "critic":
                        ref_spec = self._obs_spec_critic
                    else:
                        continue
                    parts.append(build_group(ref_spec))
                    continue

                source = entry["source"]
                val = sources.get(source)
                if val is None:
                    continue

                val = val.astype(np.float32)

                # Apply negation if specified
                if entry.get("negate", False):
                    val = -val

                # Apply noise
                noise_scale = float(entry.get("noise_scale", 0.0))
                if self._obs_noise_level > 0.0 and noise_scale > 0.0:
                    noise = (
                        np.random.uniform(-1.0, 1.0, val.shape).astype(np.float32)
                        * self._obs_noise_level
                        * noise_scale
                    )
                    val = val + noise

                # Flatten to (N, D)
                if val.ndim > 2:
                    val = val.reshape(val.shape[0], -1)

                parts.append(val)

            return np.concatenate(parts, axis=1).astype(np.float32)

        return {
            "obs": build_group(self._obs_spec_actor),
            "critic": build_group(self._obs_spec_critic),
        }

    def reset(self, env_indices: np.ndarray) -> None:
        """Reset specific environments."""
        assert self._state is not None

        # Reset commands
        self._resample_commands(env_indices)
        self._cmd_step_counter[env_indices] = 0

        # Reset phases
        self.phase[env_indices] = 0.0
        for i in range(self._num_feet):
            self.feet_phase[env_indices, i] = self._gait_phase_offset[i]

        # Reset to default pose via backend
        n_reset = len(env_indices)
        default_qpos = self._default_angles
        # Build full qpos (with base position)
        init_pos = np.array(self._robot["init_state"]["pos"], dtype=np.float64)
        init_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # w,x,y,z
        full_qpos = np.concatenate([init_pos, init_quat, default_qpos.astype(np.float64)])
        qpos = np.tile(full_qpos, (n_reset, 1))
        qvel = np.zeros((n_reset, self._backend.nv), dtype=np.float64)

        self._backend.set_state(env_indices, qpos, qvel)

        # Update obs for reset envs
        # We need a minimal sensor read to populate obs
        spec = SensorSpec(
            base_lin_vel=True,
            base_ang_vel=True,
            dof_pos=True,
            dof_vel=True,
            named_sensors=list(
                set(
                    [self._sensor_map["base_linvel"]]
                    + [self._sensor_map["base_angvel"]]
                    + [self._sensor_map["gravity"]]
                    + self._sensor_map.get("feet_force", [])
                    + self._sensor_map.get("feet_pos", [])
                )
            ),
        )
        sensor_data = self._backend.read_sensors(spec)
        named = sensor_data.get("named_sensors", {})
        base_linvel = named.get(self._sensor_map["base_linvel"], np.zeros((self._num_envs, 3), dtype=np.float32))
        base_angvel = named.get(self._sensor_map["base_angvel"], np.zeros((self._num_envs, 3), dtype=np.float32))
        gravity = named.get(self._sensor_map["gravity"], np.zeros((self._num_envs, 3), dtype=np.float32))
        dof_pos_r = sensor_data.get("dof_pos", np.zeros((self._num_envs, self._num_dof), dtype=np.float32))
        dof_vel_r = sensor_data.get("dof_vel", np.zeros((self._num_envs, self._num_dof), dtype=np.float32))

        obs_dict = self._build_observation(
            base_linvel=base_linvel,
            base_angvel=base_angvel,
            gravity=gravity,
            dof_pos=dof_pos_r,
            dof_vel=dof_vel_r,
            command=self._commands,
            last_actions=self._last_actions,
        )

        # Write new obs for reset envs
        for key in self._state.obs:
            self._state.obs[key][env_indices] = obs_dict[key][env_indices]

        # Clear reward and termination for reset envs
        self._state.reward[env_indices] = 0.0
        self._state.terminated[env_indices] = False
        self._state.truncated[env_indices] = False
