"""Declarative reward DSL — pure math primitives for RL rewards.

Principles:
1. Every reward function is a PURE mathematical operation on named inputs.
2. No reward function "knows" what robot it's computing for — it just
   operates on arrays of shape (N,) or (N, D).
3. Rewards are composed declaratively via YAML. The dispatch engine reads
   the YAML spec and chains the primitives.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

# ── Reward context — what every reward function receives ──────────────────


class RewardContext:
    """Named sensor values + metadata available to reward functions.

    Unlike the old ``RewardContext`` (which hardcoded ``linvel``, ``gyro``, etc.),
    this is a generic key-value store. Reward functions access data by name.
    """

    def __init__(self, num_envs: int, **data: Any):
        self.num_envs = num_envs
        self._data = data

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._data:
            return self._data[name]
        raise AttributeError(
            f"RewardContext has no data '{name}'. Available: {list(self._data.keys())}"
        )

    def __contains__(self, key: str) -> bool:
        return key in self._data


# ── Reward primitives ─────────────────────────────────────────────────────
# Each primitive is a pure function: f(ctx, **params) -> np.ndarray of shape (N,)


def exponential_tracking(
    ctx: RewardContext,
    *,
    input: str,
    target: str,
    indices: list[int] | None = None,
    sigma: float = 0.25,
) -> np.ndarray:
    """Exponential tracking reward: exp(-||input - target||² / sigma).

    Args:
        input: Key in ctx for observed value (N, D).
        target: Key in ctx for target value (N, D).
        indices: Which dimensions to track (None = all).
        sigma: Width of the exponential kernel.
    """
    obs = ctx.get(input)
    tgt = ctx.get(target)
    if indices is not None:
        obs = obs[:, indices]
        tgt = tgt[:, indices]
    error = np.sum(np.square(obs - tgt), axis=1)
    return np.exp(-error / sigma)


def l2_penalty(
    ctx: RewardContext,
    *,
    input: str,
    indices: list[int] | None = None,
    target: float | None = None,
) -> np.ndarray:
    """L2 penalty: ||input - target||² (or ||input||² if target is None).

    Args:
        input: Key in ctx for the value to penalize.
        indices: Which dimensions (None = all).
        target: Optional target value (scalar).
    """
    val = ctx.get(input)
    if indices is not None:
        val = val[:, indices]
    if target is not None:
        val = val - target
    if val.ndim == 1:
        return np.square(val)
    return np.sum(np.square(val), axis=1)


def l1_penalty(
    ctx: RewardContext,
    *,
    input: str,
    indices: list[int] | None = None,
) -> np.ndarray:
    """L1 penalty: sum(|input|)."""
    val = ctx.get(input)
    if indices is not None:
        val = val[:, indices]
    if val.ndim == 1:
        return np.abs(val)
    return np.sum(np.abs(val), axis=1)


def threshold_penalty(
    ctx: RewardContext,
    *,
    input: str,
    min_val: float | None = None,
    max_val: float | None = None,
    margin: float = 0.0,
) -> np.ndarray:
    """Penalty for exceeding thresholds. Zero within [min, max], quadratic outside.

    Args:
        input: Key for value to check (N,) or (N,1).
        min_val: Lower threshold.
        max_val: Upper threshold.
        margin: Soft margin (hinge offset).
    """
    val = ctx.get(input)
    if val.ndim > 1:
        val = val[:, 0] if val.shape[1] == 1 else np.linalg.norm(val, axis=1)

    penalty = np.zeros(ctx.num_envs, dtype=np.float32)
    if min_val is not None:
        penalty += np.square(np.maximum(min_val - margin - val, 0.0))
    if max_val is not None:
        penalty += np.square(np.maximum(val - max_val - margin, 0.0))
    return penalty


def alive(
    ctx: RewardContext,
) -> np.ndarray:
    """Constant reward for staying alive (survival bonus)."""
    return np.ones(ctx.num_envs, dtype=np.float32)


def action_rate(
    ctx: RewardContext,
) -> np.ndarray:
    """Penalty for change in actions: ||current - last||²."""
    current = ctx.get("current_actions")
    last = ctx.get("last_actions")
    if current is None or last is None:
        return np.zeros(ctx.num_envs, dtype=np.float32)
    return np.sum(np.square(current - last), axis=1)


def torque_penalty(
    ctx: RewardContext,
    *,
    norm: str = "l1",
) -> np.ndarray:
    """Penalty for joint torques."""
    torques = ctx.get("torques", np.zeros((ctx.num_envs, 1), dtype=np.float32))
    if norm == "l2" or norm == "L2":
        return np.sum(np.square(torques), axis=1)
    return np.sum(np.abs(torques), axis=1)


def gait_contact(
    ctx: RewardContext,
) -> np.ndarray:
    """Reward for correct foot contact pattern during gait phases.

    Expects ``feet_force`` (N, num_feet, 3), ``feet_phase`` (N, num_feet),
    and ``gait_frequency`` in context.
    """
    feet_force = ctx.get("feet_force")
    feet_phase = ctx.get("feet_phase")
    gait_frequency = ctx.get("gait_frequency", 0.0)

    if feet_force is None or feet_phase is None:
        return np.zeros(ctx.num_envs, dtype=np.float32)

    num_feet = feet_phase.shape[1]
    contact = feet_force[:, :, 2] > 0.1
    res = np.zeros(ctx.num_envs, dtype=np.float32)

    for i in range(num_feet):
        is_stance = (feet_phase[:, i] < 0.6) | (gait_frequency < 1.0e-8)
        res += (contact[:, i] == is_stance).astype(np.float32)

    return res / num_feet


def swing_height(
    ctx: RewardContext,
    *,
    target_height: float = 0.1,
    sigma: float = 0.01,
) -> np.ndarray:
    """Reward for lifting feet during swing phase.

    Expects ``feet_pos`` (N, num_feet, 3) and ``feet_phase`` (N, num_feet).
    """
    feet_pos = ctx.get("feet_pos")
    feet_phase = ctx.get("feet_phase")

    if feet_pos is None or feet_phase is None:
        return np.zeros(ctx.num_envs, dtype=np.float32)

    num_feet = feet_phase.shape[1]
    is_swing = feet_phase >= 0.6
    height_error = np.square(feet_pos[:, :, 2] - target_height)
    swing_rew = np.exp(-height_error / sigma) * is_swing
    return np.sum(swing_rew, axis=1) / num_feet


def foot_drag(
    ctx: RewardContext,
    *,
    safe_height: float = 0.05,
) -> np.ndarray:
    """Penalty for dragging feet during swing phase.

    Expects ``feet_pos`` (N, num_feet, 3) and ``feet_force`` (N, num_feet, 3).
    """
    feet_pos = ctx.get("feet_pos")
    feet_force = ctx.get("feet_force")

    if feet_pos is None or feet_force is None:
        return np.zeros(ctx.num_envs, dtype=np.float32)

    foot_heights = feet_pos[:, :, 2]
    foot_contact = feet_force[:, :, 2]
    is_swing = foot_contact < 0.5
    height_error = np.clip(safe_height - foot_heights, 0.0, None)
    error = np.square(height_error) * is_swing
    return np.sum(error, axis=1)


def upright(
    ctx: RewardContext,
) -> np.ndarray:
    """Reward for staying upright. Expects ``gravity`` (N, 3) in context."""
    gravity = ctx.get("gravity")
    if gravity is None:
        return np.ones(ctx.num_envs, dtype=np.float32)
    xy_squared = np.sum(np.square(gravity[:, :2]), axis=1)
    return np.exp(-xy_squared / 0.25)


# ── Registry of known reward primitives ────────────────────────────────────

REWARD_PRIMITIVES: dict[str, Callable[..., np.ndarray]] = {
    "exponential_tracking": exponential_tracking,
    "l2_penalty": l2_penalty,
    "l1_penalty": l1_penalty,
    "threshold_penalty": threshold_penalty,
    "alive": alive,
    "action_rate": action_rate,
    "torque_penalty": torque_penalty,
    "gait_contact": gait_contact,
    "swing_height": swing_height,
    "foot_drag": foot_drag,
    "upright": upright,
}
