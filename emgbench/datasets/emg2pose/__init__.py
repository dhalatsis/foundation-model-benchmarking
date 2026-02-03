"""emg2pose dataset wrapper for hand pose regression from EMG.

This module wraps the official emg2pose package from Facebook Research,
providing a Lightning DataModule for easy integration with training pipelines.

The original package provides:
- Emg2PoseSessionData: HDF5 session reader
- WindowedEmgDataset: PyTorch Dataset with sliding windows

We add:
- EMG2PoseDataModule: Lightning DataModule with train/val/test splits
- Evaluation metrics (RMSE, MAE, correlation)

Example:
    from emgbench.datasets.emg2pose import EMG2PoseDataModule

    datamodule = EMG2PoseDataModule(
        data_dir="data/emg2pose_dataset_mini",
        window_length=256,
        batch_size=32,
    )
    datamodule.setup()

    for batch in datamodule.train_dataloader():
        emg = batch["emg"]  # (B, 16, T) - note: channels first
        joints = batch["joint_angles"]  # (B, 20, T)
"""

__all__ = [
    # Our wrapper
    "EMG2PoseDataModule",
    # Re-exported from emg2pose
    "Emg2PoseSessionData",
    "WindowedEmgDataset",
    # Our metrics
    "compute_pose_metrics",
    "joint_angle_rmse",
    "joint_angle_mae",
    "pearson_correlation",
]


def __getattr__(name):
    """Lazy imports to avoid loading heavy dependencies until needed."""
    if name == "EMG2PoseDataModule":
        from emgbench.datasets.emg2pose.datamodule import EMG2PoseDataModule

        return EMG2PoseDataModule
    elif name == "Emg2PoseSessionData":
        from emg2pose.data import Emg2PoseSessionData

        return Emg2PoseSessionData
    elif name == "WindowedEmgDataset":
        from emg2pose.data import WindowedEmgDataset

        return WindowedEmgDataset
    elif name == "compute_pose_metrics":
        from emgbench.datasets.emg2pose.metrics import compute_pose_metrics

        return compute_pose_metrics
    elif name == "joint_angle_rmse":
        from emgbench.datasets.emg2pose.metrics import joint_angle_rmse

        return joint_angle_rmse
    elif name == "joint_angle_mae":
        from emgbench.datasets.emg2pose.metrics import joint_angle_mae

        return joint_angle_mae
    elif name == "pearson_correlation":
        from emgbench.datasets.emg2pose.metrics import pearson_correlation

        return pearson_correlation
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
