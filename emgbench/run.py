"""Main entry point for running EMG benchmarks."""

import hydra
from omegaconf import DictConfig

from emgbench.utils.reproducibility import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run EMG benchmark experiment.

    Args:
        cfg: Hydra configuration
    """
    # Set random seed for reproducibility
    set_seed(cfg.training.seed)

    print(f"Running benchmark: {cfg.dataset}/{cfg.benchmark}")
    print(f"Model: {cfg.model}")
    print(f"Launcher: {cfg.launcher.name}")

    # TODO: Implement experiment dispatch
    # 1. Load dataset-specific experiment class
    # 2. Initialize model from registry
    # 3. Create trainer with appropriate logger
    # 4. Run experiment

    raise NotImplementedError(
        f"Experiment for dataset '{cfg.dataset}' not yet implemented. "
        "See Claude.md for implementation phases."
    )


if __name__ == "__main__":
    main()
