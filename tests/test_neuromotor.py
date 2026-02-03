"""Tests for neuromotor datamodule wrapper."""

import pytest
import torch
from pathlib import Path


# Check if dataset is available for integration tests
NEUROMOTOR_DATA_DIR = Path("data/neuromotor")
HAS_NEUROMOTOR_DATA = NEUROMOTOR_DATA_DIR.exists() and any(
    NEUROMOTOR_DATA_DIR.rglob("*.hdf5")
)


class TestOriginalNeuromotorClasses:
    """Test the original generic-neuromotor-interface package classes."""

    def test_imports(self):
        from generic_neuromotor_interface.data import (
            EMG_SAMPLE_RATE,
            EmgRecording,
            WindowedEmgDataset,
            HandwritingEmgDataset,
        )
        from generic_neuromotor_interface.transforms import HandwritingTransform

        assert EMG_SAMPLE_RATE == 2000

    @pytest.mark.skipif(not HAS_NEUROMOTOR_DATA, reason="Dataset not available")
    def test_emg_recording(self):
        from generic_neuromotor_interface.data import EmgRecording

        hdf5_files = list(NEUROMOTOR_DATA_DIR.rglob("*.hdf5"))
        recording = EmgRecording(hdf5_files[0])
        assert len(recording) > 0


class TestNeuromotorDataModule:
    """Test our DataModule wrapper."""

    def test_properties_without_data(self):
        from emgbench.datasets.neuromotor import NeuromotorDataModule

        dm = NeuromotorDataModule(data_dir="dummy_path", task="discrete_gestures")
        assert dm.num_emg_channels == 16
        assert dm.sample_rate == 2000
        assert dm.task == "discrete_gestures"

    def test_handwriting_properties(self):
        from emgbench.datasets.neuromotor import HandwritingDataModule

        dm = HandwritingDataModule(data_dir="dummy_path")
        assert dm.num_emg_channels == 16
        assert dm.sample_rate == 2000

    @pytest.mark.skipif(not HAS_NEUROMOTOR_DATA, reason="Dataset not available")
    def test_setup_and_dataloaders(self):
        from emgbench.datasets.neuromotor import NeuromotorDataModule

        # Find a task directory with data
        for task in ["discrete_gestures", "wrist"]:
            task_dir = NEUROMOTOR_DATA_DIR / task
            if task_dir.exists() and any(task_dir.glob("*.hdf5")):
                dm = NeuromotorDataModule(
                    data_dir=str(task_dir),
                    task=task,
                    window_length=2000,
                    stride=500,
                    batch_size=4,
                    num_workers=0,
                )
                dm.setup()
                train_loader = dm.train_dataloader()
                batch = next(iter(train_loader))
                # Batch is a tensor of shape (B, T, C)
                assert batch.dim() == 3
                assert batch.shape[0] == 4  # batch size
                assert batch.shape[2] == 16  # EMG channels
                return

        pytest.skip("No task data found")


class TestGestureMetrics:
    """Test metrics for discrete gestures task."""

    def test_accuracy(self):
        from emgbench.datasets.neuromotor import accuracy

        # Perfect predictions
        preds = torch.tensor([0, 1, 2, 3])
        targets = torch.tensor([0, 1, 2, 3])
        assert accuracy(preds, targets) == 1.0

        # 50% accuracy
        preds = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0, 1, 2, 3])
        assert accuracy(preds, targets) == 0.5

    def test_accuracy_with_logits(self):
        from emgbench.datasets.neuromotor import accuracy

        # Logits where argmax gives correct class
        logits = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        targets = torch.tensor([0, 1, 2])
        assert accuracy(logits, targets) == 1.0

    def test_top_k_accuracy(self):
        from emgbench.datasets.neuromotor import accuracy

        logits = torch.tensor([
            [0.5, 0.3, 0.2],  # pred=0, target=1, but 1 is in top-2
            [0.1, 0.5, 0.4],  # pred=1, target=1
        ])
        targets = torch.tensor([1, 1])

        assert accuracy(logits, targets, top_k=1) == 0.5
        assert accuracy(logits, targets, top_k=2) == 1.0

    def test_compute_gesture_metrics(self):
        from emgbench.datasets.neuromotor import compute_gesture_metrics

        logits = torch.randn(100, 10)
        targets = torch.randint(0, 10, (100,))

        metrics = compute_gesture_metrics(logits, targets, num_classes=10)
        assert "accuracy" in metrics
        assert "top5_accuracy" in metrics
        assert 0 <= metrics["accuracy"] <= 1
        assert metrics["top5_accuracy"] >= metrics["accuracy"]


class TestHandwritingMetrics:
    """Test metrics for handwriting task."""

    def test_character_error_rate(self):
        from emgbench.datasets.neuromotor import character_error_rate

        # Perfect prediction
        assert character_error_rate("hello", "hello") == 0.0

        # One error in 5 chars
        assert character_error_rate("hallo", "hello") == pytest.approx(0.2)

    def test_compute_handwriting_metrics(self):
        from emgbench.datasets.neuromotor import compute_handwriting_metrics

        metrics = compute_handwriting_metrics("hello", "hello")
        assert "cer" in metrics
        assert metrics["cer"] == 0.0


class TestWristMetrics:
    """Test metrics for wrist control task."""

    def test_target_acquisition_rate(self):
        from emgbench.datasets.neuromotor import target_acquisition_rate

        # Cursor that reaches and stays at target
        cursor = torch.zeros(500)
        cursor[100:] = 1.0  # Move to target at sample 100
        target = torch.tensor(1.0)

        metrics = target_acquisition_rate(
            cursor, target, target_radius=0.2, dwell_time_samples=50
        )
        assert metrics["acquisition_rate"] == 1.0
        assert metrics["mean_time_to_target"] == 100

    def test_target_not_acquired(self):
        from emgbench.datasets.neuromotor import target_acquisition_rate

        # Cursor never reaches target
        cursor = torch.zeros(500)
        target = torch.tensor(1.0)

        metrics = target_acquisition_rate(
            cursor, target, target_radius=0.1, dwell_time_samples=50
        )
        assert metrics["acquisition_rate"] == 0.0

    def test_compute_wrist_metrics(self):
        from emgbench.datasets.neuromotor import compute_wrist_metrics

        cursor = torch.linspace(0, 1, 500)
        target = torch.tensor(1.0)

        metrics = compute_wrist_metrics(cursor, target, target_radius=0.1)
        assert "acquisition_rate" in metrics
        assert "mean_time_to_target" in metrics
