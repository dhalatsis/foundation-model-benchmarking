"""PyTorch Lightning DataModule wrapping the original emg2qwerty package."""

from pathlib import Path
from typing import Callable, List, Optional

from torch.utils.data import ConcatDataset, DataLoader

from emgbench.datasets.base import BaseDataModule

# Import from original emg2qwerty package
from emg2qwerty.data import EMGSessionData, WindowedEMGDataset
from emg2qwerty.transforms import ToTensor
from emg2qwerty.charset import charset, CharacterSet


class EMG2QwertyDataModule(BaseDataModule):
    """Lightning DataModule wrapping the original emg2qwerty data loaders.

    Wraps the official emg2qwerty.data.WindowedEMGDataset to create train/val/test
    splits from a directory of HDF5 session files.

    This is for keystroke decoding from EMG - an ASR-style sequence-to-sequence task.
    Uses CTC loss with character outputs.

    Note: EMG tensors are in (T, 2, 16) format - time, left/right band, channels.

    Args:
        data_dir: Directory containing HDF5 session files
        window_length: Number of samples per window (default: 2000 = 1 second at 2kHz)
        stride: Stride between windows (default: 500 = 250ms)
        batch_size: Batch size for dataloaders
        num_workers: Number of dataloader workers
        padding: (left, right) context padding for windows
        jitter: Enable random window offset (training augmentation)
        transform: Optional transform for tensors (default: ToTensor)
        train_ratio: Fraction of sessions for training
        val_ratio: Fraction of sessions for validation
    """

    def __init__(
        self,
        data_dir: str,
        window_length: int = 2000,
        stride: int = 500,
        batch_size: int = 32,
        num_workers: int = 4,
        padding: tuple = (0, 0),
        jitter: bool = False,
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
        self.transform = transform
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio

        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

        # Character set for encoding/decoding
        self._charset: Optional[CharacterSet] = None

    @property
    def charset(self) -> CharacterSet:
        """Get the character set used for label encoding."""
        if self._charset is None:
            self._charset = charset()
        return self._charset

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
        # Use ToTensor as default transform if none provided
        transform = self.transform if self.transform is not None else ToTensor()

        datasets = []
        for f in files:
            ds = WindowedEMGDataset(
                hdf5_path=f,
                window_length=self.window_length,
                stride=self.stride,
                padding=self.padding,
                jitter=jitter,
                transform=transform,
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
        """Number of EMG channels per wristband (16)."""
        return 16

    @property
    def num_bands(self) -> int:
        """Number of wristbands (2 - left and right)."""
        return 2

    @property
    def num_classes(self) -> int:
        """Number of output classes including CTC blank."""
        return self.charset.num_classes

    @property
    def sample_rate(self) -> int:
        """Sampling rate in Hz (2000)."""
        return 2000


# Re-export original classes for direct access
__all__ = [
    "EMG2QwertyDataModule",
    "EMGSessionData",
    "WindowedEMGDataset",
    "CharacterSet",
    "charset",
]
