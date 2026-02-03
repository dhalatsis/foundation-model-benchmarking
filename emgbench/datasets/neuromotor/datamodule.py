"""PyTorch Lightning DataModule wrapping the original generic-neuromotor-interface package."""

from pathlib import Path
from typing import Callable, Dict, List, Literal, Optional, Union

from torch.utils.data import ConcatDataset, DataLoader

from emgbench.datasets.base import BaseDataModule

# Import from original package
from generic_neuromotor_interface.data import (
    EMG_SAMPLE_RATE,
    EmgRecording,
    HandwritingEmgDataset,
    WindowedEmgDataset,
    make_dataset,
    make_handwriting_dataset,
)
from generic_neuromotor_interface.transforms import HandwritingTransform

# Task type
TaskType = Literal["discrete_gestures", "handwriting", "wrist"]


def _default_transform(emg_data, prompts=None):
    """Default transform: extract EMG from structured array and convert to tensor."""
    import torch

    # Handle structured array with 'emg' field
    if hasattr(emg_data, "dtype") and emg_data.dtype.names is not None:
        if "emg" in emg_data.dtype.names:
            emg_data = emg_data["emg"]

    return torch.from_numpy(emg_data.copy()).float()


class NeuromotorDataModule(BaseDataModule):
    """Lightning DataModule wrapping the original generic-neuromotor-interface.

    Supports three tasks:
    - discrete_gestures: Gesture classification across postures
    - handwriting: Character/word recognition from writing movements
    - wrist: Continuous 1D cursor control via wrist flexion/extension

    Note: For handwriting task, use HandwritingDataModule instead.

    Args:
        data_dir: Directory containing HDF5 session files
        task: Task type ("discrete_gestures", "handwriting", "wrist")
        window_length: Number of samples per window (default: 10000 = 5s at 2kHz)
        stride: Stride between windows
        batch_size: Batch size for dataloaders
        num_workers: Number of dataloader workers
        jitter: Enable random window offset (training augmentation)
        transform: Optional transform for EMG data
        emg_augmentation: Optional augmentation for EMG tensors
        train_ratio: Fraction of sessions for training
        val_ratio: Fraction of sessions for validation
    """

    def __init__(
        self,
        data_dir: str,
        task: TaskType = "discrete_gestures",
        window_length: int = 10000,
        stride: int = 2000,
        batch_size: int = 32,
        num_workers: int = 4,
        jitter: bool = False,
        transform: Optional[Callable] = None,
        emg_augmentation: Optional[Callable] = None,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.task = task
        self.window_length = window_length
        self.stride = stride
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.jitter = jitter
        self.transform = transform or _default_transform
        self.emg_augmentation = emg_augmentation
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def _get_session_files(self) -> List[Path]:
        """Get sorted list of HDF5 session files."""
        files = sorted(self.data_dir.glob("*.hdf5"))
        if not files:
            raise ValueError(f"No HDF5 files found in {self.data_dir}")
        return files

    def _create_concat_dataset(
        self, files: List[Path], jitter: bool = False
    ) -> ConcatDataset:
        """Create a ConcatDataset from multiple session files."""
        datasets = []
        for f in files:
            ds = WindowedEmgDataset(
                hdf5_path=f,
                start=float("-inf"),  # Use full recording
                end=float("inf"),
                transform=self.transform,
                emg_augmentation=self.emg_augmentation,
                window_length=self.window_length,
                stride=self.stride,
                jitter=jitter,
            )
            datasets.append(ds)
        return ConcatDataset(datasets)

    def setup(self, stage: Optional[str] = None) -> None:
        """Split sessions and create datasets."""
        files = self._get_session_files()
        n_files = len(files)

        # Split files into train/val/test
        n_train = max(1, int(n_files * self.train_ratio))
        n_val = max(1, int(n_files * self.val_ratio))

        train_files = files[:n_train]
        val_files = files[n_train : n_train + n_val]
        test_files = files[n_train + n_val :] or files[-1:]

        if stage == "fit" or stage is None:
            self.train_dataset = self._create_concat_dataset(
                train_files, jitter=self.jitter
            )
            self.val_dataset = self._create_concat_dataset(val_files, jitter=False)

        if stage == "test" or stage is None:
            self.test_dataset = self._create_concat_dataset(test_files, jitter=False)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    @property
    def num_emg_channels(self) -> int:
        """Number of EMG channels (16)."""
        return 16

    @property
    def sample_rate(self) -> int:
        """Sampling rate in Hz (2000)."""
        return EMG_SAMPLE_RATE


class HandwritingDataModule(BaseDataModule):
    """Lightning DataModule for the handwriting task.

    Uses prompt-aligned windows instead of fixed-stride windows.

    Args:
        data_dir: Directory containing HDF5 session files
        padding: (left, right) padding samples around prompts
        batch_size: Batch size for dataloaders
        num_workers: Number of dataloader workers
        concatenate_prompts: Merge short prompts together
        min_duration_s: Minimum duration for prompt concatenation
        transform: Optional HandwritingTransform
        emg_augmentation: Optional augmentation for EMG tensors
        train_ratio: Fraction of sessions for training
        val_ratio: Fraction of sessions for validation
    """

    def __init__(
        self,
        data_dir: str,
        padding: tuple = (1000, 1000),
        batch_size: int = 32,
        num_workers: int = 4,
        concatenate_prompts: bool = True,
        min_duration_s: float = 1.0,
        transform: Optional[HandwritingTransform] = None,
        emg_augmentation: Optional[Callable] = None,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.padding = padding
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.concatenate_prompts = concatenate_prompts
        self.min_duration_s = min_duration_s
        self.transform = transform or HandwritingTransform()
        self.emg_augmentation = emg_augmentation
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def _get_session_files(self) -> List[Path]:
        """Get sorted list of HDF5 session files."""
        files = sorted(self.data_dir.glob("*.hdf5"))
        if not files:
            raise ValueError(f"No HDF5 files found in {self.data_dir}")
        return files

    def _create_concat_dataset(self, files: List[Path]) -> ConcatDataset:
        """Create a ConcatDataset from multiple session files."""
        datasets = []
        for f in files:
            ds = HandwritingEmgDataset(
                hdf5_path=f,
                padding=self.padding,
                transform=self.transform,
                emg_augmentation=self.emg_augmentation,
                concatenate_prompts=self.concatenate_prompts,
                min_duration_s=self.min_duration_s,
            )
            datasets.append(ds)
        return ConcatDataset(datasets)

    def setup(self, stage: Optional[str] = None) -> None:
        """Split sessions and create datasets."""
        files = self._get_session_files()
        n_files = len(files)

        n_train = max(1, int(n_files * self.train_ratio))
        n_val = max(1, int(n_files * self.val_ratio))

        train_files = files[:n_train]
        val_files = files[n_train : n_train + n_val]
        test_files = files[n_train + n_val :] or files[-1:]

        if stage == "fit" or stage is None:
            self.train_dataset = self._create_concat_dataset(train_files)
            self.val_dataset = self._create_concat_dataset(val_files)

        if stage == "test" or stage is None:
            self.test_dataset = self._create_concat_dataset(test_files)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    @property
    def num_emg_channels(self) -> int:
        """Number of EMG channels (16)."""
        return 16

    @property
    def sample_rate(self) -> int:
        """Sampling rate in Hz (2000)."""
        return EMG_SAMPLE_RATE


# Re-export original classes
__all__ = [
    "NeuromotorDataModule",
    "HandwritingDataModule",
    "EmgRecording",
    "WindowedEmgDataset",
    "HandwritingEmgDataset",
    "HandwritingTransform",
    "EMG_SAMPLE_RATE",
]
