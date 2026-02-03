"""Weights & Biases logging integration."""

from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import WandbLogger


def create_wandb_logger(
    config: DictConfig,
    project: str = "emg-bench",
    entity: Optional[str] = None,
    mode: str = "online",
) -> WandbLogger:
    """Create a W&B logger with standard configuration.

    Args:
        config: Hydra configuration
        project: W&B project name
        entity: W&B team/user entity
        mode: Logging mode (online, offline, disabled)

    Returns:
        Configured WandbLogger instance
    """
    # Convert config to dict for W&B
    config_dict = OmegaConf.to_container(config, resolve=True)

    # Create run name from key config values
    run_name = f"{config.dataset}_{config.benchmark}_{config.model}"

    return WandbLogger(
        project=project,
        entity=entity,
        name=run_name,
        config=config_dict,
        tags=[config.dataset, config.benchmark, config.model],
        mode=mode,
    )


def log_metrics(
    logger: WandbLogger, metrics: Dict[str, float], step: Optional[int] = None
) -> None:
    """Log metrics to W&B.

    Args:
        logger: WandbLogger instance
        metrics: Dictionary of metric name to value
        step: Optional step/epoch number
    """
    logger.log_metrics(metrics, step=step)


def log_artifact(
    logger: WandbLogger,
    artifact_path: str,
    artifact_name: str,
    artifact_type: str = "model",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Log an artifact (model checkpoint, dataset, etc.) to W&B.

    Args:
        logger: WandbLogger instance
        artifact_path: Path to artifact file/directory
        artifact_name: Name for the artifact
        artifact_type: Type of artifact (model, dataset, etc.)
        metadata: Optional metadata dict
    """
    import wandb

    artifact = wandb.Artifact(artifact_name, type=artifact_type, metadata=metadata)
    artifact.add_file(artifact_path)
    logger.experiment.log_artifact(artifact)
