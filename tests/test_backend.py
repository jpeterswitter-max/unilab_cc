"""Tests for the MuJoCo backend."""

import numpy as np
import pytest

from unilab_cc.backends.base import SensorSpec
from unilab_cc.backends.mujoco.backend import MuJoCoBackend


@pytest.fixture
def model_file():
    """Path to the Go2 flat terrain scene XML."""
    from pathlib import Path
    return str(Path(__file__).parent.parent / "robots" / "go2" / "scene_flat.xml")


@pytest.fixture
def backend(model_file):
    """Create a small MuJoCo backend for testing."""
    be = MuJoCoBackend(
        model_file=model_file,
        num_envs=4,
        sim_dt=0.01,
        base_name="base",
        position_actuator_gains={"kp": 35.0, "kd": 0.5},
    )
    be.materialize()
    yield be
    be.close()


class TestMuJoCoBackend:
    def test_initialization(self, backend):
        """Backend initializes without errors."""
        assert backend.num_envs == 4
        assert backend.num_actuators > 0
        assert backend.num_dof > 0

    def test_step_runs(self, backend):
        """step() advances physics without errors."""
        ctrl = np.zeros((4, backend.num_actuators), dtype=np.float64)
        result = backend.step(ctrl, n_substeps=2)
        assert result is not None
        assert "timing" in result

    def test_read_sensors_base_state(self, backend):
        """read_sensors returns base kinematics."""
        ctrl = np.zeros((4, backend.num_actuators), dtype=np.float64)
        backend.step(ctrl, n_substeps=1)

        spec = SensorSpec(
            base_pos=True,
            base_quat=True,
            base_lin_vel=True,
            base_ang_vel=True,
        )
        data = backend.read_sensors(spec)

        assert "base_pos" in data
        assert data["base_pos"].shape == (4, 3)
        assert "base_quat" in data
        assert data["base_quat"].shape == (4, 4)
        assert "base_lin_vel" in data
        assert data["base_lin_vel"].shape == (4, 3)
        assert "base_ang_vel" in data
        assert data["base_ang_vel"].shape == (4, 3)

    def test_read_sensors_dof_state(self, backend):
        """read_sensors returns joint state."""
        ctrl = np.zeros((4, backend.num_actuators), dtype=np.float64)
        backend.step(ctrl, n_substeps=1)

        spec = SensorSpec(dof_pos=True, dof_vel=True)
        data = backend.read_sensors(spec)

        assert "dof_pos" in data
        assert data["dof_pos"].shape == (4, backend.num_dof)
        assert "dof_vel" in data
        assert data["dof_vel"].shape == (4, backend.num_dof_vel)

    def test_read_sensors_named(self, backend):
        """read_sensors returns named sensor data."""
        ctrl = np.zeros((4, backend.num_actuators), dtype=np.float64)
        backend.step(ctrl, n_substeps=1)

        spec = SensorSpec(named_sensors=["local_linvel", "gyro", "upvector"])
        data = backend.read_sensors(spec)

        assert "named_sensors" in data
        named = data["named_sensors"]
        assert "local_linvel" in named
        assert named["local_linvel"].shape == (4, 3)
        assert "gyro" in named
        assert named["gyro"].shape == (4, 3)
        assert "upvector" in named
        assert named["upvector"].shape == (4, 3)

    def test_set_state(self, backend):
        """set_state resets specific environments."""
        env_indices = np.array([0, 2], dtype=np.int32)
        qpos = np.array([
            [0, 0, 0.42, 1, 0, 0, 0] + [0] * backend.num_dof,
            [0, 0, 0.42, 1, 0, 0, 0] + [0] * backend.num_dof,
        ], dtype=np.float64)
        qvel = np.zeros((2, backend.nv), dtype=np.float64)

        backend.set_state(env_indices, qpos, qvel)

        # Verify by reading sensors
        spec = SensorSpec(base_pos=True)
        data = backend.read_sensors(spec)
        assert data["base_pos"].shape == (4, 3)

    def test_play_capabilities(self, backend):
        """get_play_capabilities returns correct flags."""
        caps = backend.get_play_capabilities()
        assert caps.supports_physics_state_playback is True
        assert caps.supports_native_interactive_renderer is False
