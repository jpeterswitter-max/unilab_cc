"""Reward dispatch engine — reads YAML reward specs and runs primitives."""

from __future__ import annotations

from typing import Any

import numpy as np

from unilab_cc.reward.functions import REWARD_PRIMITIVES, RewardContext


def load_reward_spec(reward_config: list[dict]) -> list[dict]:
    """Validate and normalize a reward specification from YAML.

    Each entry must have at least ``type`` and ``weight``.
    """
    specs = []
    for i, entry in enumerate(reward_config):
        if "type" not in entry:
            raise ValueError(f"Reward entry {i} missing required field 'type'")
        if "weight" not in entry:
            raise ValueError(f"Reward entry {i} ('{entry['type']}') missing required field 'weight'")
        rtype = entry["type"]
        if rtype not in REWARD_PRIMITIVES:
            available = ", ".join(sorted(REWARD_PRIMITIVES.keys()))
            raise ValueError(
                f"Unknown reward type '{rtype}' at entry {i}. Available: {available}"
            )
        specs.append(dict(entry))
    return specs


def dispatch_rewards(
    specs: list[dict],
    ctx: RewardContext,
    *,
    ctrl_dt: float = 0.02,
    enable_log: bool = False,
    log_dict: dict | None = None,
) -> tuple[np.ndarray, dict]:
    """Run all reward functions and return the weighted sum.

    Args:
        specs: List of reward specs, each with ``type`` and ``weight``.
        ctx: ``RewardContext`` with all named sensor values.
        ctrl_dt: Control timestep for reward scaling.
        enable_log: Whether to log per-reward means.
        log_dict: Optional dict to write per-reward statistics into.

    Returns:
        (reward_array, log_dict) where reward_array has shape (N,).
    """
    reward = np.zeros(ctx.num_envs, dtype=np.float32)
    log = log_dict if log_dict is not None else {}

    for spec in specs:
        rtype = spec["type"]
        weight = float(spec["weight"])
        if weight == 0.0:
            continue

        fn = REWARD_PRIMITIVES[rtype]

        # Extract keyword args (everything except 'type' and 'weight')
        kwargs = {k: v for k, v in spec.items() if k not in ("type", "weight")}

        try:
            raw = fn(ctx, **kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Error computing reward '{rtype}' with kwargs {kwargs}: {e}"
            ) from e

        weighted = raw * weight
        reward += weighted

        if enable_log:
            log[f"reward/{rtype}"] = float(np.mean(weighted))

    # Scale by control timestep
    reward *= ctrl_dt

    return reward, log
