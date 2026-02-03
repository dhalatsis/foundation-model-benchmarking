"""emg2qwerty dataset wrapper for keystroke decoding from EMG.

This module wraps the official emg2qwerty package from Facebook Research,
providing a Lightning DataModule for easy integration with training pipelines.

The task is ASR-style sequence-to-sequence: decode keyboard input from EMG signals
using CTC loss.

The original package provides:
- EMGSessionData: HDF5 session reader
- WindowedEMGDataset: PyTorch Dataset with sliding windows
- CharacterSet: Character encoding/decoding with CTC blank token

We add:
- EMG2QwertyDataModule: Lightning DataModule with train/val/test splits
- Evaluation metrics (CER, WER)

Example:
    from emgbench.datasets.emg2qwerty import EMG2QwertyDataModule

    datamodule = EMG2QwertyDataModule(
        data_dir="data/emg2qwerty",
        window_length=2000,  # 1 second at 2kHz
        batch_size=32,
    )
    datamodule.setup()

    for emg, labels in datamodule.train_dataloader():
        # emg: (B, T, 2, 16) - batch, time, left/right, channels
        # labels: (B, L) - batch, label sequence
        pass
"""

__all__ = [
    # Our wrapper
    "EMG2QwertyDataModule",
    # Re-exported from emg2qwerty
    "EMGSessionData",
    "WindowedEMGDataset",
    "CharacterSet",
    "charset",
    # Our metrics
    "compute_qwerty_metrics",
    "character_error_rate",
    "word_error_rate",
]


def __getattr__(name):
    """Lazy imports to avoid loading heavy dependencies until needed."""
    if name == "EMG2QwertyDataModule":
        from emgbench.datasets.emg2qwerty.datamodule import EMG2QwertyDataModule

        return EMG2QwertyDataModule
    elif name == "EMGSessionData":
        from emg2qwerty.data import EMGSessionData

        return EMGSessionData
    elif name == "WindowedEMGDataset":
        from emg2qwerty.data import WindowedEMGDataset

        return WindowedEMGDataset
    elif name == "CharacterSet":
        from emg2qwerty.charset import CharacterSet

        return CharacterSet
    elif name == "charset":
        from emg2qwerty.charset import charset

        return charset
    elif name == "compute_qwerty_metrics":
        from emgbench.datasets.emg2qwerty.metrics import compute_qwerty_metrics

        return compute_qwerty_metrics
    elif name == "character_error_rate":
        from emgbench.datasets.emg2qwerty.metrics import character_error_rate

        return character_error_rate
    elif name == "word_error_rate":
        from emgbench.datasets.emg2qwerty.metrics import word_error_rate

        return word_error_rate
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
