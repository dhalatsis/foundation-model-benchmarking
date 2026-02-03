"""Generic neuromotor interface dataset wrapper.

This module wraps the official generic-neuromotor-interface package from
Facebook Research, providing Lightning DataModules for three tasks:

1. **discrete_gestures**: Gesture classification across postures
   - Use NeuromotorDataModule with task="discrete_gestures"
   - Metrics: accuracy, top5_accuracy

2. **handwriting**: Character/word recognition from writing movements
   - Use HandwritingDataModule (prompt-aligned windows)
   - Metrics: CER (Character Error Rate)

3. **wrist**: Continuous 1D cursor control via wrist flexion/extension
   - Use NeuromotorDataModule with task="wrist"
   - Metrics: target_acquisition_rate, mean_time_to_target

The original package provides:
- EmgRecording: HDF5 session reader
- WindowedEmgDataset: Fixed-stride sliding windows
- HandwritingEmgDataset: Prompt-aligned windows
- HandwritingTransform: Transform for handwriting task

Example:
    from emgbench.datasets.neuromotor import NeuromotorDataModule

    # For discrete gestures or wrist tasks
    datamodule = NeuromotorDataModule(
        data_dir="data/neuromotor/discrete_gestures",
        task="discrete_gestures",
        window_length=10000,  # 5 seconds at 2kHz
        batch_size=32,
    )

    # For handwriting task
    from emgbench.datasets.neuromotor import HandwritingDataModule
    datamodule = HandwritingDataModule(
        data_dir="data/neuromotor/handwriting",
        batch_size=32,
    )
"""

__all__ = [
    # Our wrappers
    "NeuromotorDataModule",
    "HandwritingDataModule",
    # Re-exported from generic_neuromotor_interface
    "EmgRecording",
    "WindowedEmgDataset",
    "HandwritingEmgDataset",
    "HandwritingTransform",
    "EMG_SAMPLE_RATE",
    # Our metrics
    "accuracy",
    "character_error_rate",
    "target_acquisition_rate",
    "compute_gesture_metrics",
    "compute_handwriting_metrics",
    "compute_wrist_metrics",
]


def __getattr__(name):
    """Lazy imports to avoid loading heavy dependencies until needed."""
    if name == "NeuromotorDataModule":
        from emgbench.datasets.neuromotor.datamodule import NeuromotorDataModule

        return NeuromotorDataModule
    elif name == "HandwritingDataModule":
        from emgbench.datasets.neuromotor.datamodule import HandwritingDataModule

        return HandwritingDataModule
    elif name == "EmgRecording":
        from generic_neuromotor_interface.data import EmgRecording

        return EmgRecording
    elif name == "WindowedEmgDataset":
        from generic_neuromotor_interface.data import WindowedEmgDataset

        return WindowedEmgDataset
    elif name == "HandwritingEmgDataset":
        from generic_neuromotor_interface.data import HandwritingEmgDataset

        return HandwritingEmgDataset
    elif name == "HandwritingTransform":
        from generic_neuromotor_interface.transforms import HandwritingTransform

        return HandwritingTransform
    elif name == "EMG_SAMPLE_RATE":
        from generic_neuromotor_interface.data import EMG_SAMPLE_RATE

        return EMG_SAMPLE_RATE
    elif name == "accuracy":
        from emgbench.datasets.neuromotor.metrics import accuracy

        return accuracy
    elif name == "character_error_rate":
        from emgbench.datasets.neuromotor.metrics import character_error_rate

        return character_error_rate
    elif name == "target_acquisition_rate":
        from emgbench.datasets.neuromotor.metrics import target_acquisition_rate

        return target_acquisition_rate
    elif name == "compute_gesture_metrics":
        from emgbench.datasets.neuromotor.metrics import compute_gesture_metrics

        return compute_gesture_metrics
    elif name == "compute_handwriting_metrics":
        from emgbench.datasets.neuromotor.metrics import compute_handwriting_metrics

        return compute_handwriting_metrics
    elif name == "compute_wrist_metrics":
        from emgbench.datasets.neuromotor.metrics import compute_wrist_metrics

        return compute_wrist_metrics
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
