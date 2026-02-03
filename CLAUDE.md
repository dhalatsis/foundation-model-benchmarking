# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EMG Benchmarking Tool - A framework for evaluating EMG (electromyography) signal processing algorithms across multiple datasets. Supports local development and SLURM cluster execution.

**Status**: Early development. See `Claude.md` for full project specification including architecture, design patterns, and implementation phases.

## Key Principle

Each dataset has its own evaluation protocol, data format, and metrics. We wrap existing dataset implementations from Meta/CTRL-Labs rather than forcing unification.

## Commands

```bash
# Setup environment
conda env create -f environment.yml
conda activate emgbench

# Run benchmarks (once implemented)
python -m emgbench.run dataset=emg2qwerty benchmark=user_generalization model=tds_conv launcher=local

# Run tests
pytest tests/

# Run single test file
pytest tests/test_preprocessing.py

# Run single test
pytest tests/test_preprocessing.py::test_bandpass_filter -v
```

## Architecture

```
emgbench/
├── datasets/          # Dataset-specific wrappers (emg2qwerty, emg2pose, neuromotor)
├── preprocessing/     # Shared signal processing (filters, features, transforms)
├── models/            # Model registry (TDS-Conv, ResNet, Transformer)
├── runners/           # Execution backends (local, SLURM)
├── logging/           # Weights & Biases integration
└── utils/             # Config, reproducibility utilities

configs/               # Hydra configurations
scripts/               # CLI entry points
```

## Priority Datasets

All three are Meta/CTRL-Labs datasets using 16-channel sEMG at 2kHz:

1. **emg2qwerty**: Keystroke decoding (sequence-to-sequence). Metrics: CER, WER
2. **emg2pose**: Hand pose regression (joint angles). Metrics: RMSE, correlation
3. **neuromotor**: Discrete gestures, handwriting, wrist control

## Technical Notes

- **Sampling rate**: 2kHz across all Meta datasets
- **Channels**: 16 bipolar channels (wrist placement)
- **Frequency content**: 20-450 Hz for motor unit action potentials
- **Configuration**: Hydra configs with Submitit launcher for SLURM
- **Logging**: W&B integration for experiment tracking
