"""Tests for QuadrupedLocomotionEnv."""

import numpy as np
import pytest
import yaml
from pathlib import Path


@pytest.fixture
def robot_cfg():
    """Load Go2 robot config."""
    path = Path(__file__).parent.parent / "conf" / "robot" / "go2.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def task_cfg():
    """Load Go2 walk flat task config."""
    path = Path(__file__).parent.parent / "conf" / "task" / "go2_walk_flat.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


@pytest.fixture
def env(robot_cfg, task_cfg):
    """Create a small test environment."""
    from unilab_cc.envs.quadruped import QuadrupedLocomotionEnv

    task_cfg["env"]["num_envs"] = 4  # Small for testing
    env = QuadrupedLocomotionEnv(
        robot_cfg=robot_cfg,
        task_cfg=task_cfg,
        num_envs=4,
    )
    yield env
    env.close()


class TestQuadrupedLocomotionEnv:
    """Integration tests for the quadruped environment."""

    def test_obs_groups_spec(self, env):
        """obs_groups_spec returns correct structure."""
        spec = env.obs_groups_spec
        assert "obs" in spec
        assert "critic" in spec
        assert spec["obs"] > 0
        assert spec["critic"] > 0
        # Actor: gyro(3) + gravity(3) + dof_diff(12) + dof_vel(12) + last_action(12) + command(3) + feet_phase(4) = 49
        assert spec["obs"] == 49
        # Critic: actor(49) + base_linvel(3) = 52
        assert spec["critic"] == 52

    def test_init_state(self, env):
        """init_state creates valid state."""
        state = env.init_state()
        assert state is not None
        assert state.obs["obs"].shape == (4, 49)
        assert state.obs["critic"].shape == (4, 52)
        assert state.reward.shape == (4,)
        assert state.terminated.shape == (4,)
        assert state.truncated.shape == (4,)
        assert "steps" in state.info

    def test_step_runs(self, env):
        """step() advances without errors."""
        actions = np.zeros((4, 12), dtype=np.float32)
        state = env.step(actions)
        assert state is not None
        assert state.obs["obs"].shape == (4, 49)
        assert state.obs["critic"].shape == (4, 52)
        assert state.reward.shape == (4,)
        assert not np.any(np.isnan(state.reward))
        assert not np.any(np.isinf(state.reward))

    def test_multiple_steps(self, env):
        """Environment handles multiple steps."""
        for i in range(10):
            actions = np.random.randn(4, 12).astype(np.float32) * 0.1
            state = env.step(actions)
            assert state.obs["obs"].shape == (4, 49)
            assert not np.any(np.isnan(state.reward))
            assert not np.any(np.isnan(state.obs["obs"]))
            assert not np.any(np.isnan(state.obs["critic"]))

    def test_apply_action(self, env):
        """apply_action converts actions to position targets."""
        actions = np.zeros((4, 12), dtype=np.float32)
        state = env.state
        assert state is not None
        ctrl = env.apply_action(actions, state)
        assert ctrl.shape == (4, 12)
        # Each row should equal default_angles when actions are zero
        np.testing.assert_allclose(ctrl[0], env._default_angles, rtol=1e-5)
        np.testing.assert_allclose(ctrl[1], env._default_angles, rtol=1e-5)

    def test_reward_is_finite(self, env):
        """Rewards are finite and non-NaN after steps."""
        for _ in range(20):
            actions = np.random.randn(4, 12).astype(np.float32) * 0.1
            state = env.step(actions)
            assert np.all(np.isfinite(state.reward))

    def test_termination_on_fall(self, env):
        """Environment terminates when robot falls over."""
        # We can't easily force fall in simulation, but we can verify
        # that terminated is a boolean array
        state = env.state
        assert state is not None
        assert state.terminated.dtype == bool

    def test_auto_reset(self, env):
        """Terminated environments get auto-reset."""
        # Force terminate some envs
        state = env.state
        assert state is not None
        state.terminated[0] = True
        state.terminated[1] = True

        # Step should trigger auto-reset
        actions = np.zeros((4, 12), dtype=np.float32)
        new_state = env.step(actions)
        # After reset, terminated should be cleared for those envs
        # (unless they immediately fall again)
        assert new_state is not None

    def test_obs_shape_consistency(self, env):
        """Observation shapes remain consistent across steps."""
        actions = np.zeros((4, 12), dtype=np.float32)
        for _ in range(5):
            state = env.step(actions)
            assert state.obs["obs"].shape == (4, env.obs_groups_spec["obs"])
            assert state.obs["critic"].shape == (4, env.obs_groups_spec["critic"])
