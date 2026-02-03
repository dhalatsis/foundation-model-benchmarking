"""Base classes for dataset wrappers."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from pytorch_lightning import LightningDataModule, LightningModule, Trainer


class BaseDataModule(LightningDataModule, ABC):
    """Abstract base class for dataset modules."""

    @abstractmethod
    def setup(self, stage: Optional[str] = None) -> None:
        """Set up datasets for train/val/test stages."""
        pass

    @abstractmethod
    def train_dataloader(self):
        """Return training dataloader."""
        pass

    @abstractmethod
    def val_dataloader(self):
        """Return validation dataloader."""
        pass

    @abstractmethod
    def test_dataloader(self):
        """Return test dataloader."""
        pass


class BaseExperiment(ABC):
    """Abstract base class for benchmark experiments."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return experiment name."""
        pass

    @property
    @abstractmethod
    def metrics(self) -> list[str]:
        """Return list of metric names for this experiment."""
        pass

    @abstractmethod
    def get_datamodule(self, config: Any) -> BaseDataModule:
        """Create and return the appropriate datamodule for this benchmark."""
        pass

    @abstractmethod
    def run(
        self, model: LightningModule, trainer: Trainer, config: Any
    ) -> Dict[str, float]:
        """Run the experiment and return results."""
        pass

    @abstractmethod
    def evaluate(
        self, model: LightningModule, datamodule: BaseDataModule
    ) -> Dict[str, float]:
        """Evaluate model and compute metrics."""
        pass
