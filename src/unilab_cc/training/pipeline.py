"""Unified training pipeline — algorithm-agnostic training loop.

All algorithms (PPO, SAC, TD3) share this same control flow.
Differences are in the DataCollector, ExperienceBuffer, and PolicyLearner implementations.
"""

from __future__ import annotations

import datetime
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter


class TrainingPipeline:
    """Unified training loop for all RL algorithms.

    Usage::

        pipeline = TrainingPipeline(
            env=env,
            runner=rsl_rl_runner,  # OnPolicyRunner from RSL-RL
            log_dir=Path("./logs"),
            total_steps=100_000,
            save_interval=1000,
        )
        pipeline.run()

    Principles:
    - collect → learn → log → save → repeat
    - Algorithm-agnostic: works with PPO, SAC, TD3, etc.
    - Single entry point for all training.
    """

    def __init__(
        self,
        *,
        env_wrapper: Any,  # RslRlVecEnvWrapper or similar
        runner: Any,  # OnPolicyRunner (PPO) or off-policy runner
        log_dir: Path,
        log_root: Path | None = None,
        total_steps: int = 100_000,
        save_interval: int = 1000,
        log_interval: int = 10,
        eval_interval: int = 5000,
        num_steps_per_env: int = 24,
        task_name: str = "go2_walk_flat",
        algo_name: str = "ppo",
        sim_backend: str = "mujoco",
        device: str = "cuda",
        full_config: dict | None = None,
    ):
        self._env_wrapper = env_wrapper
        self._runner = runner
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._total_steps = total_steps
        self._save_interval = save_interval
        self._log_interval = log_interval
        self._eval_interval = eval_interval
        self._num_steps_per_env = num_steps_per_env
        self._task_name = task_name
        self._algo_name = algo_name
        self._sim_backend = sim_backend
        self._device = device

        # Logger
        self._writer = SummaryWriter(log_dir=self._log_dir)

        # Save full config for reproducibility
        if full_config:
            config_path = self._log_dir / "config.yaml"
            with open(config_path, "w") as f:
                yaml.dump(full_config, f)

        # Metrics
        self._global_step = 0
        self._start_time = time.perf_counter()

    def run(self) -> None:
        """Main training loop."""
        print(f"Starting training: {self._task_name} with {self._algo_name}/{self._sim_backend}")
        print(f"Log dir: {self._log_dir}")
        print(f"Total steps: {self._total_steps:,}")
        print(f"Steps per env: {self._num_steps_per_env}")
        print(f"Device: {self._device}")

        obs, critic_obs = self._env_wrapper.reset()

        while self._global_step < self._total_steps:
            t_iter = time.perf_counter()

            # 1. Collect rollouts (PPO-style: fixed number of steps per env)
            self._runner.obs[:] = obs
            self._runner.critic_obs[:] = critic_obs

            for _ in range(self._num_steps_per_env):
                actions = self._runner.act(self._runner.obs, self._runner.critic_obs)
                obs, critic_obs, rewards, dones, infos = self._env_wrapper.step(actions)
                self._runner.process_env_step(rewards, dones, infos)

            # 2. Learn
            t_learn = time.perf_counter()
            summary = self._runner.update()
            learn_time = time.perf_counter() - t_learn

            # 3. Update step counter
            steps_this_iter = self._num_steps_per_env * self._env_wrapper.num_envs
            self._global_step += steps_this_iter

            # 4. Log
            iter_time = time.perf_counter() - t_iter
            if self._global_step % (self._log_interval * steps_this_iter) == 0 or self._global_step <= steps_this_iter:
                fps = int(steps_this_iter / max(iter_time, 0.001))
                elapsed = time.perf_counter() - self._start_time
                self._writer.add_scalar("perf/fps", fps, self._global_step)
                self._writer.add_scalar("perf/learn_time_ms", learn_time * 1000, self._global_step)
                self._writer.add_scalar("perf/iter_time_s", iter_time, self._global_step)

                print(
                    f"[{self._global_step:>8,} / {self._total_steps:,}] "
                    f"fps={fps:>5} "
                    f"loss={summary.get('loss', float('nan')):.4f} "
                    f"elapsed={elapsed:.1f}s"
                )

            # 5. Save checkpoint
            if self._global_step % self._save_interval == 0:
                self._save_checkpoint()

        # Final save
        self._save_checkpoint()
        print(f"Training complete! Checkpoint saved to {self._log_dir}")

    def _save_checkpoint(self) -> None:
        """Save model checkpoint."""
        ckpt_path = self._log_dir / f"checkpoint_{self._global_step}.pt"
        try:
            torch.save(
                {
                    "global_step": self._global_step,
                    "model_state_dict": self._runner.alg.state_dict(),
                    "optimizer_state_dict": self._runner.alg.optimizer.state_dict(),
                },
                ckpt_path,
            )
        except Exception as e:
            print(f"Warning: Failed to save checkpoint: {e}")
