"""CLI entry point for UniLab CC.

Usage:
    unilab-train --robot go2 --task go2_walk_flat
    python scripts/train.py --robot go2 --task go2_walk_flat
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

import torch
import yaml

from unilab_cc.envs.quadruped import QuadrupedLocomotionEnv
from unilab_cc.training.wrappers.rsl_rl import RslRlVecEnvWrapper


def build_ppo_train_cfg(
    env_wrapper: RslRlVecEnvWrapper,
    *,
    total_iterations: int | None = None,
    num_steps_per_env: int = 24,
    learning_rate: float = 1e-3,
    clip_param: float = 0.2,
    gamma: float = 0.99,
    lam: float = 0.95,
    entropy_coef: float = 0.01,
    num_learning_epochs: int = 5,
    num_mini_batches: int = 4,
    max_grad_norm: float = 1.0,
    device: str = "cuda",
) -> dict:
    """Build RSL-RL v5 compatible training config dict."""
    actor_hidden_dims = [512, 256, 128]
    critic_hidden_dims = [512, 256, 128]
    activation = "elu"
    init_noise_std = 1.0
    obs_normalization = False

    return {
        "runner_class_name": "OnPolicyRunner",
        "num_steps_per_env": num_steps_per_env,
        "max_iterations": total_iterations if total_iterations is not None else 10000,
        "save_interval": 1000,
        "empirical_normalization": obs_normalization,
        "algorithm": {
            "class_name": "rsl_rl.algorithms.PPO",
            "learning_rate": learning_rate,
            "clip_param": clip_param,
            "gamma": gamma,
            "lam": lam,
            "entropy_coef": entropy_coef,
            "num_learning_epochs": num_learning_epochs,
            "num_mini_batches": num_mini_batches,
            "max_grad_norm": max_grad_norm,
            "use_clipped_value_loss": True,
            "schedule": "adaptive",
            "desired_kl": 0.01,
        },
        "actor": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": actor_hidden_dims,
            "activation": activation,
            "obs_normalization": obs_normalization,
            "distribution_cfg": {
                "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
                "init_std": init_noise_std,
                "std_type": "scalar",
            },
        },
        "critic": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": critic_hidden_dims,
            "activation": activation,
            "obs_normalization": obs_normalization,
        },
        "obs_groups": {
            "actor": ["obs"],
            "critic": ["critic"],
        },
        "actions": {
            "actions": env_wrapper.num_actions,
        },
    }


def main(
    robot: str = "go2",
    task: str = "go2_walk_flat",
    num_envs: int = 256,
    total_steps: int = 500,
    device: str | None = None,
    log_root: str | None = None,
):
    """Main training entry point."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"UniLab CC — training on {device}")
    print(f"Robot: {robot}  Task: {task}  Envs: {num_envs}  Steps: {total_steps}")

    # Load configs
    robot_cfg_path = ROOT / "conf" / "robot" / f"{robot}.yaml"
    task_cfg_path = ROOT / "conf" / "task" / f"{task}.yaml"

    for p, name in [(robot_cfg_path, "Robot"), (task_cfg_path, "Task")]:
        if not p.exists():
            parent = p.parent
            available = sorted([f.stem for f in parent.glob("*.yaml")]) if parent.exists() else []
            print(f"ERROR: {name} config not found: {p}")
            print(f"Available: {available}")
            sys.exit(1)

    with open(robot_cfg_path) as f:
        robot_cfg = yaml.safe_load(f)
    with open(task_cfg_path) as f:
        task_cfg = yaml.safe_load(f)

    print(f"Morphology: {robot_cfg['morphology']}  DOFs: {robot_cfg['dof']['count']}")

    # Create environment
    env = QuadrupedLocomotionEnv(
        robot_cfg=robot_cfg,
        task_cfg=task_cfg,
        num_envs=num_envs,
    )

    # Wrap for RSL-RL
    env_wrapper = RslRlVecEnvWrapper(env)

    # Build RSL-RL config and create runner
    train_cfg = build_ppo_train_cfg(env_wrapper, total_iterations=total_steps, device=device)

    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env_wrapper, train_cfg, device=device)

    # Setup logging
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_root_path = Path(log_root) if log_root else ROOT / "logs"
    log_dir = log_root_path / task / f"{timestamp}_ppo"
    log_dir.mkdir(parents=True, exist_ok=True)

    with open(log_dir / "robot.yaml", "w") as f:
        yaml.dump(robot_cfg, f)
    with open(log_dir / "task.yaml", "w") as f:
        yaml.dump(task_cfg, f)
    with open(log_dir / "train_cfg.yaml", "w") as f:
        yaml.dump(train_cfg, f)

    print(f"Log dir: {log_dir}")

    # Run training
    try:
        runner.learn(num_learning_iterations=total_steps, init_at_random_ep_len=True)
    except KeyboardInterrupt:
        print("\nTraining interrupted.")
def _parse_args():
    """Parse CLI arguments (shared by script and entry point)."""
    import argparse

    parser = argparse.ArgumentParser(description="UniLab CC — Robot RL Training")
    parser.add_argument("--robot", default="go2", help="Robot name (conf/robot/{robot}.yaml)")
    parser.add_argument("--task", default="go2_walk_flat", help="Task name (conf/task/{task}.yaml)")
    parser.add_argument("--num-envs", type=int, default=256, help="Number of parallel environments")
    parser.add_argument("--total-steps", type=int, default=500, help="Training iterations")
    parser.add_argument("--device", default=None, help="Compute device (auto if not set)")
    parser.add_argument("--log-root", default=None, help="Log directory root")
    return vars(parser.parse_args())


def entrypoint():
    """CLI entry point for unilab-train console script."""
    main(**_parse_args())


if __name__ == "__main__":
    main(**_parse_args())
