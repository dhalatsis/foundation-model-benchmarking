# Generic Neuromotor Interface - Training Details

This document explains the training approach used in Meta's "A generic non-invasive neuromotor interface for human-computer interaction" (Nature 2025).

## Overview

The paper presents a **generic sEMG neural network** that works across many users without extensive calibration. The key innovation is training on a massive, diverse dataset to achieve out-of-the-box generalization.

## Data Specifications

| Parameter | Value |
|-----------|-------|
| Sampling Rate | 2000 Hz |
| Channels | 16 bipolar EMG channels |
| Electrode Placement | Wrist (circumferential) |
| Frequency Content | 20-450 Hz (motor unit action potentials) |

## Three Tasks

### 1. Discrete Gestures
- **Task**: Classify 9 discrete hand gestures
- **Architecture**: Conv1D + LSTM
- **Performance**: 0.88 gesture detections/second

### 2. Handwriting
- **Task**: Decode handwritten characters from EMG
- **Architecture**: Conformer encoder (attention + convolution)
- **Performance**: 20.9 words per minute
- **Training**: CTC loss for sequence-to-sequence

### 3. Wrist Control
- **Task**: Continuous 1D cursor control via wrist flexion/extension
- **Architecture**: MPF features + Rotation-Invariant MLP + LSTM
- **Performance**: 0.66 target acquisitions/second

## Model Architectures

### Discrete Gestures Architecture

```
Input: Raw EMG (batch, 16, time)
    ↓
┌─────────────────────────────────────────┐
│ Reinhard Compression                    │
│   range=64.0, midpoint=32.0             │
│   Output: 64 * x / (32 + |x|)           │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ Conv1D Layer                            │
│   in_channels: 16                       │
│   out_channels: 512                     │
│   kernel_size: 21                       │
│   stride: 10                            │
└─────────────────────────────────────────┘
    ↓
│ ReLU → Dropout(0.1) → LayerNorm        │
    ↓
┌─────────────────────────────────────────┐
│ Stacked LSTM                            │
│   input_size: 512                       │
│   hidden_size: 512                      │
│   num_layers: 3                         │
│   dropout: 0.1                          │
└─────────────────────────────────────────┘
    ↓
│ LayerNorm → Linear(512 → num_classes)  │
    ↓
Output: (batch, num_classes, time)
```

### Wrist Control Architecture

This is the most sophisticated architecture, designed to handle electrode rotation and capture spectral information.

```
Input: Raw EMG (batch, 16, time)
    ↓
┌─────────────────────────────────────────────────────────────┐
│ MultivariatePowerFrequencyFeatures (MPF)                    │
│                                                             │
│ 1. STFT: window=64 samples, stride=10                       │
│ 2. Window: 200 samples (100ms), stride=40 (20ms)           │
│ 3. Cross-spectral density: (channels × channels) covariance │
│ 4. Frequency bins (6 bands):                                │
│    - 0-50 Hz, 30-100 Hz, 100-225 Hz                        │
│    - 225-375 Hz, 375-700 Hz, 700-1000 Hz                   │
│ 5. Matrix logarithm (Riemannian geometry)                   │
│                                                             │
│ Output: (batch, 6, 16, 16, time) - freq × cov matrix       │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ RotationInvariantMPFMLP                                     │
│                                                             │
│ Purpose: Handle electrode band rotation across users        │
│                                                             │
│ 1. Rotate inputs by offsets (-1, 0, +1 channels)           │
│ 2. Vectorize upper-triangle of covariance matrices         │
│ 3. Keep only adjacent channel covariances (num_adjacent=3) │
│ 4. Flatten across frequency and covariance dimensions      │
│ 5. MLP with LeakyReLU through hidden_dims                  │
│ 6. Mean-pool over rotations                                │
│                                                             │
│ Output: (batch, hidden_dim, time)                          │
└─────────────────────────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────────────────────────┐
│ Stacked LSTM                                                │
│   input_size: hidden_dims[-1]                               │
│   hidden_size: lstm_hidden_dim                              │
│   num_layers: lstm_num_layers                               │
└─────────────────────────────────────────────────────────────┘
    ↓
│ LeakyReLU → Linear(lstm_hidden_dim → output_dim)           │
    ↓
Output: (batch, output_dim, time)
```

### Handwriting Architecture (Conformer)

```
Input: Raw EMG (batch, 16, time)
    ↓
│ MPF Featurizer (same as wrist)                             │
    ↓
│ MaskAug (SpecAugment for data augmentation)                │
    ↓
│ RotationInvariantMPFMLP                                    │
    ↓
┌─────────────────────────────────────────────────────────────┐
│ Conformer Encoder                                           │
│                                                             │
│ Each block contains:                                        │
│ 1. Feed-forward block (LayerNorm → Linear → SiLU → Linear) │
│ 2. Multi-head self-attention (causal, windowed)            │
│ 3. Convolution block (depthwise separable conv)            │
│ 4. Feed-forward block (same as #1)                         │
│ 5. LayerNorm                                               │
│                                                             │
│ All with residual connections and dropout                  │
└─────────────────────────────────────────────────────────────┘
    ↓
│ Linear → LogSoftmax                                        │
    ↓
Output: (batch, time, vocab_size) - CTC emissions
```

## Key Training Techniques

### 1. Multivariate Power Frequency (MPF) Features

Instead of simple RMS, MPF captures:
- **Spectral information** across 6 frequency bands
- **Cross-channel correlations** via covariance matrices
- **Riemannian geometry** via matrix logarithm

This is crucial because different motor units fire at different frequencies, and muscle synergies create correlated activations across channels.

### 2. Rotation Invariance

Electrode placement varies across users. The rotation-invariant layer:
- Rotates the channel dimension by ±1 positions
- Processes each rotation through the same MLP
- Averages the results

This makes the model robust to electrode band rotation around the wrist.

### 3. Reinhard Compression

Dynamic range compression borrowed from HDR imaging:
```
output = range * input / (midpoint + |input|)
```

This normalizes the wide dynamic range of EMG signals while preserving relative differences.

### 4. Data Augmentation

- **MaskAug (SpecAugment)**: Masks random time and frequency regions
- **Symmetric masking**: Generates spatially inverse masks for diversity

## Performance Results

| Task | Metric | Value |
|------|--------|-------|
| Discrete Gestures | Detection rate | 0.88/sec |
| Handwriting | Words per minute | 20.9 WPM |
| Wrist Control | Acquisition rate | 0.66/sec |

### Personalization Improvement

Fine-tuning on user-specific data improves performance by ~16% for handwriting.

## Why This Matters for Our Baseline

Our simple RMS + MLP achieved r=0.38 correlation. The paper's approach is better because:

1. **MPF > RMS**: Captures frequency content, not just amplitude
2. **Covariance matrices**: Models muscle synergies
3. **Rotation invariance**: Handles electrode placement variability
4. **LSTM**: Models temporal dynamics

To improve our baseline, we should:
1. Implement MPF features
2. Add rotation invariance
3. Use LSTM for temporal modeling

## References

- [Nature Paper](https://www.nature.com/articles/s41586-025-09255-w)
- [GitHub Repository](https://github.com/facebookresearch/generic-neuromotor-interface)
- [Meta Blog Post](https://www.meta.com/blog/reality-labs-surface-emg-research-nature-publication-ar-glasses-orion/)
