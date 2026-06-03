"""Tests for the declarative reward DSL."""

import numpy as np
import pytest

from unilab_cc.reward.dispatch import RewardContext, dispatch_rewards, load_reward_spec
from unilab_cc.reward.functions import (
    REWARD_PRIMITIVES,
    action_rate,
    alive,
    exponential_tracking,
    foot_drag,
    gait_contact,
    l1_penalty,
    l2_penalty,
    swing_height,
    threshold_penalty,
    upright,
)


class TestRewardPrimitives:
    """Test each reward primitive independently."""

    def test_exponential_tracking(self):
        ctx = RewardContext(
            num_envs=2,
            base_linvel=np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32),
            command=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        )
        result = exponential_tracking(ctx, input="base_linvel", target="command", indices=[0, 1], sigma=0.25)
        assert result.shape == (2,)
        assert result[0] == pytest.approx(1.0, rel=0.01)  # perfect tracking
        assert result[1] < 0.5  # off-target

    def test_l2_penalty(self):
        ctx = RewardContext(
            num_envs=3,
            base_linvel=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]], dtype=np.float32),
        )
        result = l2_penalty(ctx, input="base_linvel", indices=[2])
        assert result.shape == (3,)
        assert result[0] == pytest.approx(1.0)
        assert result[1] == pytest.approx(0.0)
        assert result[2] == pytest.approx(0.25)

    def test_l1_penalty(self):
        ctx = RewardContext(
            num_envs=2,
            dof_diff=np.array([[0.1, -0.2, 0.3], [0.0, 0.0, 0.0]], dtype=np.float32),
        )
        result = l1_penalty(ctx, input="dof_diff")
        assert result.shape == (2,)
        assert result[0] == pytest.approx(0.6)
        assert result[1] == pytest.approx(0.0)

    def test_threshold_penalty(self):
        ctx = RewardContext(
            num_envs=3,
            base_height=np.array([[0.3], [0.2], [0.4]], dtype=np.float32),
        )
        result = threshold_penalty(ctx, input="base_height", min_val=0.25)
        assert result.shape == (3,)
        assert result[0] == 0.0  # above threshold
        assert result[1] > 0.0  # below threshold
        assert result[2] == 0.0  # above threshold

    def test_alive(self):
        ctx = RewardContext(num_envs=4)
        result = alive(ctx)
        assert result.shape == (4,)
        assert np.allclose(result, 1.0)

    def test_action_rate(self):
        ctx = RewardContext(
            num_envs=2,
            current_actions=np.array([[0.1, 0.2], [0.0, 0.0]], dtype=np.float32),
            last_actions=np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        )
        result = action_rate(ctx)
        assert result.shape == (2,)
        assert result[0] > 0.0
        assert result[1] == 0.0

    def test_upright(self):
        ctx = RewardContext(
            num_envs=2,
            gravity=np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 0.866]], dtype=np.float32),
        )
        result = upright(ctx)
        assert result.shape == (2,)
        assert result[0] == pytest.approx(1.0, rel=0.05)  # perfectly upright
        assert result[1] < 1.0  # tilted

    def test_gait_contact(self):
        ctx = RewardContext(
            num_envs=2,
            feet_force=np.zeros((2, 4, 3), dtype=np.float32),
            feet_phase=np.array([[0.3, 0.3, 0.8, 0.8], [0.8, 0.8, 0.3, 0.3]], dtype=np.float32),
            gait_frequency=2.0,
        )
        feet_force = ctx.get("feet_force")
        # env 0: feet 0,1 in stance → should have contact
        feet_force[0, 0, 2] = 1.0
        feet_force[0, 1, 2] = 1.0
        result = gait_contact(ctx)
        assert result.shape == (2,)
        # Should get some reward for correct contacts
        assert result[0] > 0.0

    def test_swing_height(self):
        ctx = RewardContext(
            num_envs=2,
            feet_pos=np.ones((2, 4, 3), dtype=np.float32) * 0.1,
            feet_phase=np.array([[0.7, 0.7, 0.2, 0.2], [0.2, 0.2, 0.7, 0.7]], dtype=np.float32),
        )
        # Feet at target height during swing
        feet_pos = ctx.get("feet_pos")
        feet_pos[:, :, 2] = 0.1
        result = swing_height(ctx, target_height=0.1)
        assert result.shape == (2,)
        assert result[0] > 0.0  # feet in swing phase

    def test_foot_drag(self):
        ctx = RewardContext(
            num_envs=2,
            feet_pos=np.zeros((2, 4, 3), dtype=np.float32),
            feet_force=np.zeros((2, 4, 3), dtype=np.float32),
        )
        # No contact during swing → no drag penalty
        result = foot_drag(ctx)
        assert result.shape == (2,)
        assert np.all(result >= 0.0)


class TestRewardDispatch:
    """Test the dispatch engine."""

    def test_dispatch_single_reward(self):
        specs = [{"type": "alive", "weight": 1.0}]
        ctx = RewardContext(num_envs=4)
        reward, log = dispatch_rewards(specs, ctx, ctrl_dt=0.02)
        assert reward.shape == (4,)
        assert np.allclose(reward, 0.02)  # alive gives 1.0 * ctrl_dt

    def test_dispatch_multiple_rewards(self):
        specs = [
            {"type": "alive", "weight": 1.0},
            {"type": "l2_penalty", "input": "dof_diff", "weight": -0.1},
        ]
        ctx = RewardContext(
            num_envs=2,
            dof_diff=np.zeros((2, 3), dtype=np.float32),
        )
        reward, log = dispatch_rewards(specs, ctx, ctrl_dt=0.02)
        assert reward.shape == (2,)
        assert np.allclose(reward, 0.02)  # only alive contributes

    def test_dispatch_with_logging(self):
        specs = [{"type": "alive", "weight": 1.0}]
        ctx = RewardContext(num_envs=4)
        reward, log = dispatch_rewards(specs, ctx, ctrl_dt=0.02, enable_log=True)
        assert "reward/alive" in log
        assert isinstance(log["reward/alive"], float)

    def test_load_invalid_reward_spec(self):
        with pytest.raises(ValueError, match="missing required field"):
            load_reward_spec([{"weight": 1.0}])  # missing 'type'

        with pytest.raises(ValueError, match="Unknown reward type"):
            load_reward_spec([{"type": "nonexistent", "weight": 1.0}])

    def test_all_primitives_registered(self):
        """All reward primitives are in the registry."""
        assert "exponential_tracking" in REWARD_PRIMITIVES
        assert "l2_penalty" in REWARD_PRIMITIVES
        assert "l1_penalty" in REWARD_PRIMITIVES
        assert "threshold_penalty" in REWARD_PRIMITIVES
        assert "alive" in REWARD_PRIMITIVES
        assert "action_rate" in REWARD_PRIMITIVES
        assert "gait_contact" in REWARD_PRIMITIVES
        assert "swing_height" in REWARD_PRIMITIVES
        assert "foot_drag" in REWARD_PRIMITIVES
        assert "upright" in REWARD_PRIMITIVES
