"""Dataset wrappers for EMG benchmarking."""

__all__ = ["BaseDataModule", "BaseExperiment"]


def __getattr__(name):
    """Lazy import to avoid loading heavy dependencies until needed."""
    if name == "BaseDataModule":
        from emgbench.datasets.base import BaseDataModule

        return BaseDataModule
    elif name == "BaseExperiment":
        from emgbench.datasets.base import BaseExperiment

        return BaseExperiment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
