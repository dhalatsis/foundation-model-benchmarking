"""Tests for emg2pose datamodule wrapper."""

import pytest
import torch
from pathlib import Path


# Check if mini dataset is available for integration tests
MINI_DATA_DIR = Path("data/emg2pose_dataset_mini")
HAS_MINI_DATA = MINI_DATA_DIR.exists() and any(MINI_DATA_DIR.glob("*.hdf5"))


class TestOriginalEmg2PoseClasses:
    """Test the original emg2pose package classes."""

    @pytest.mark.skipif(not HAS_MINI_DATA, reason="Mini dataset not available")
    def test_session_data(self):
        from emg2pose.data import Emg2PoseSessionData

        hdf5_files = list(MINI_DATA_DIR.glob("*.hdf5"))
        session = Emg2PoseSessionData(hdf5_files[0])

        assert len(session) > 0
        assert hasattr(session, "session_name")

    @pytest.mark.skipif(not HAS_MINI_DATA, reason="Mini dataset not available")
    def test_windowed_dataset(self):
        from emg2pose.data import WindowedEmgDataset

        hdf5_files = list(MINI_DATA_DIR.glob("*.hdf5"))
        ds = WindowedEmgDataset(
            hdf5_path=hdf5_files[0],
            window_length=256,
            stride=128,
        )

        assert len(ds) > 0

        sample = ds[0]
        assert "emg" in sample
        assert "joint_angles" in sample
        # Original package uses (C, T) format
        assert sample["emg"].shape == (16, 256)
        assert sample["joint_angles"].shape == (20, 256)


class TestEMG2PoseDataModule:
    """Test our DataModule wrapper."""

    @pytest.mark.skipif(not HAS_MINI_DATA, reason="Mini dataset not available")
    def test_setup_and_dataloaders(self):
        from emgbench.datasets.emg2pose import EMG2PoseDataModule

        dm = EMG2PoseDataModule(
            data_dir=str(MINI_DATA_DIR),
            window_length=256,
            stride=128,
            batch_size=4,
            num_workers=0,
        )
        dm.setup()

        # Check train dataloader
        train_loader = dm.train_dataloader()
        batch = next(iter(train_loader))

        # Original package uses (B, C, T) format
        assert batch["emg"].shape == (4, 16, 256)
        assert batch["joint_angles"].shape == (4, 20, 256)

    @pytest.mark.skipif(not HAS_MINI_DATA, reason="Mini dataset not available")
    def test_val_and_test_dataloaders(self):
        from emgbench.datasets.emg2pose import EMG2PoseDataModule

        dm = EMG2PoseDataModule(
            data_dir=str(MINI_DATA_DIR),
            window_length=256,
            stride=128,
            batch_size=4,
            num_workers=0,
        )
        dm.setup()

        # Check val dataloader exists and has data
        val_loader = dm.val_dataloader()
        assert len(val_loader) > 0

        # Check test dataloader exists and has data
        test_loader = dm.test_dataloader()
        assert len(test_loader) > 0

    @pytest.mark.skipif(not HAS_MINI_DATA, reason="Mini dataset not available")
    def test_properties(self):
        from emgbench.datasets.emg2pose import EMG2PoseDataModule

        dm = EMG2PoseDataModule(data_dir=str(MINI_DATA_DIR))
        assert dm.num_emg_channels == 16
        assert dm.num_joints == 20
        assert dm.sample_rate == 2000


class TestPoseMetrics:
    """Test evaluation metrics (these don't need the dataset)."""

    def test_joint_angle_rmse(self):
        from emgbench.datasets.emg2pose import joint_angle_rmse

        # Perfect predictions
        pred = torch.randn(10, 20)
        rmse = joint_angle_rmse(pred, pred)
        assert rmse.item() == pytest.approx(0.0, abs=1e-6)

        # Known RMSE
        pred = torch.zeros(10, 20)
        target = torch.ones(10, 20)
        rmse = joint_angle_rmse(pred, target)
        assert rmse.item() == pytest.approx(1.0, abs=1e-6)

    def test_joint_angle_mae(self):
        from emgbench.datasets.emg2pose import joint_angle_mae

        pred = torch.zeros(10, 20)
        target = torch.ones(10, 20)
        mae = joint_angle_mae(pred, target)
        assert mae.item() == pytest.approx(1.0, abs=1e-6)

    def test_pearson_correlation(self):
        from emgbench.datasets.emg2pose import pearson_correlation

        # Perfect positive correlation
        x = torch.arange(100).float()
        corr = pearson_correlation(x, x, dim=0)
        assert corr.item() == pytest.approx(1.0, abs=1e-5)

        # Perfect negative correlation
        corr = pearson_correlation(x, -x, dim=0)
        assert corr.item() == pytest.approx(-1.0, abs=1e-5)

    def test_compute_pose_metrics(self):
        from emgbench.datasets.emg2pose import compute_pose_metrics

        pred = torch.randn(100, 20)
        target = pred + torch.randn(100, 20) * 0.1  # Small noise

        metrics = compute_pose_metrics(pred, target)
        assert "rmse" in metrics
        assert "rmse_degrees" in metrics
        assert "mae" in metrics
        assert "correlation" in metrics
        assert metrics["correlation"] > 0.9  # Should be highly correlated
