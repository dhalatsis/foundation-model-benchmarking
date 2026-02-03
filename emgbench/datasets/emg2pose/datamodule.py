"""PyTorch Lightning DataModule wrapping the original emg2pose package."""

from pathlib import Path
from typing import Callable, List, Optional

from torch.utils.data import ConcatDataset, DataLoader

from emgbench.datasets.base import BaseDataModule

# Import from original emg2pose package
from emg2pose.data import Emg2PoseSessionData, WindowedEmgDataset
from emg2pose.transforms import ExtractToTensor


class EMG2PoseDataModule(BaseDataModule):
    """Lightning DataModule wrapping the original emg2pose data loaders.

    Wraps the official emg2pose.data.WindowedEmgDataset to create train/val/test
    splits from a directory of HDF5 session files.

    For the mini dataset (no metadata), sessions are split by index:
    - Train: first 60% of sessions
    - Val: next 20% of sessions
    - Test: last 20% of sessions

    Note: EMG tensors are in (C, T) format from the original package.

    Args:
        data_dir: Directory containing HDF5 files
        window_length: Number of samples per window (default: 256 = 128ms at 2kHz)
        stride: Stride between windows (default: 128 = 50% overlap)
        batch_size: Batch size for dataloaders
        num_workers: Number of dataloader workers
        padding: (left, right) context padding for windows
        jitter: Enable random window offset (training augmentation)
        skip_ik_failures: Skip windows with inverse kinematics failures
        transform: Optional transform for tensors
        train_ratio: Fraction of sessions for training
        val_ratio: Fraction of sessions for validation
    """

    def __init__(
        self,
        data_dir: str,
        window_length: int = 256,
        stride: int = 128,
        batch_size: int = 32,
        num_workers: int = 4,
        padding: tuple = (0, 0),
        jitter: bool = False,
        skip_ik_failures: bool = False,
        transform: Optional[Callable] = None,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.window_length = window_length
        self.stride = stride
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.padding = padding
        self.jitter = jitter
        self.skip_ik_failures = skip_ik_failures
        self.transform = transform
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
        # Use ExtractToTensor as default transform if none provided
        transform = self.transform if self.transform is not None else ExtractToTensor()

        datasets = []
        for f in files:
            ds = WindowedEmgDataset(
                hdf5_path=f,
                window_length=self.window_length,
                stride=self.stride,
                padding=self.padding,
                jitter=jitter,
                transform=transform,
                skip_ik_failures=self.skip_ik_failures,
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
        test_files = files[n_train + n_val :] or files[-1:]  # At least 1 test file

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
    def num_joints(self) -> int:
        """Number of joint angles (20)."""
        return 20

    @property
    def sample_rate(self) -> int:
        """Sampling rate in Hz (2000)."""
        return 2000


# Re-export original classes for direct access
__all__ = [
    "EMG2PoseDataModule",
    "Emg2PoseSessionData",
    "WindowedEmgDataset",
]
