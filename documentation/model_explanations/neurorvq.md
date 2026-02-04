# NeuroRVQ: Multi-Scale Biosignal Tokenization

This document explains NeuroRVQ, a foundation model for biosignals that uses residual vector quantization to create discrete neural tokens.

## Overview

NeuroRVQ is a **two-stage foundation model**:
1. **Tokenizer**: Converts continuous biosignals into discrete tokens
2. **Foundation Model**: Operates on tokens using masked prediction

The key insight is that working at the token level (rather than raw signals) enables:
- Better capture of long-range dependencies
- Learning abstract neural dynamics
- Efficient pretraining across diverse datasets

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    TOKENIZER STAGE                          │
│                                                             │
│  Raw Signal → Multi-Scale Encoder → RVQ Codebooks → Tokens │
│                         ↓                                   │
│                    Decoder → Reconstructed Signal           │
└─────────────────────────────────────────────────────────────┘
                         ↓
┌─────────────────────────────────────────────────────────────┐
│                 FOUNDATION MODEL STAGE                       │
│                                                             │
│  Tokens → Masked Prediction → Learned Representations       │
│                         ↓                                   │
│              Fine-tuning → Downstream Tasks                 │
└─────────────────────────────────────────────────────────────┘
```

## Stage 1: Tokenizer

### Input Processing

1. **Patch Segmentation**: Input is segmented into P patches of length w (typically 1-second windows)
2. **Flexible Channels**: Handles variable channel counts across datasets

### Multi-Scale Temporal Encoder

The encoder has **4 parallel branches** capturing different temporal scales:

```
Input Patch
    ↓
┌───────────────────────────────────────────────────────────┐
│ Branch 1 (Fine)   │ Branch 2      │ Branch 3      │ Branch 4 (Coarse)
│ kernel=21         │ kernel=15     │ kernel=9      │ kernel=5
│                   │               │               │
│ Conv1D            │ Conv1D        │ Conv1D        │ Conv1D
│ GroupNorm         │ GroupNorm     │ GroupNorm     │ GroupNorm
│ GELU              │ GELU          │ GELU          │ GELU
│ Pooling           │ Pooling       │ Pooling       │ Pooling
│ (×2 layers)       │ (×2 layers)   │ (×2 layers)   │ (×2 layers)
└───────────────────────────────────────────────────────────┘
    ↓                   ↓               ↓               ↓
    └───────────────────┴───────────────┴───────────────┘
                        ↓
              Transformer Encoder
              (combine multi-scale features)
                        ↓
              Embedding (batch, time, D=128)
```

### Residual Vector Quantization (RVQ)

Each scale has its own RVQ codebook that discretizes the continuous embeddings:

```
Continuous Embedding (D=128)
    ↓
┌─────────────────────────────────────────────────────────────┐
│ RVQ Codebook (per scale)                                    │
│                                                             │
│ Structure:                                                  │
│   - 8 hierarchical codebook levels (16 for EMG)            │
│   - Each level: 8192 discrete tokens                        │
│   - Token dimension: 128                                    │
│   - Total capacity: 8192^8 ≈ 2^104 unique codes            │
│                                                             │
│ Process:                                                    │
│   1. Find nearest codebook entry (level 1)                 │
│   2. Compute residual                                       │
│   3. Find nearest entry for residual (level 2)             │
│   4. Repeat for all levels                                  │
│   5. Sum all codebook entries = quantized embedding        │
└─────────────────────────────────────────────────────────────┘
    ↓
Discrete Tokens (indices into codebooks)
```

### Decoder

Reconstructs the original signal from quantized embeddings:

```
Quantized Embedding
    ↓
┌─────────────────────────────────────────────────────────────┐
│ Decoder (3 transformer layers)                              │
│                                                             │
│ Output: Fourier spectrum (amplitude + phase)               │
│   ↓                                                        │
│ Inverse FFT → Reconstructed time-domain signal             │
└─────────────────────────────────────────────────────────────┘
```

### Training Loss

The tokenizer is trained with a composite loss:

```
L_total = L_amplitude + L_phase + L_temporal + L_quantization

where:
- L_amplitude: log(1+A) domain MSE (emphasizes high frequencies)
- L_phase: Cosine similarity on unit circle + regularization
- L_temporal: Time-domain MSE after inverse FFT
- L_quantization: Standard VQ-VAE commitment loss
```

## Stage 2: Foundation Model

### Architecture

```
Token Sequence (from frozen tokenizer)
    ↓
┌─────────────────────────────────────────────────────────────┐
│ Transformer Encoder (12 layers)                             │
│                                                             │
│ - Hidden dimension: 200                                     │
│ - Attention heads: 10                                       │
│ - MLP hidden dimension: 800                                 │
│ - Pre-norm architecture                                     │
└─────────────────────────────────────────────────────────────┘
    ↓
Output Representations
```

### Masked Token Prediction

Training objective similar to BERT/MAE:

1. **Mask random patches** (e.g., 40% of input)
2. **Symmetric masking**: Generate spatially inverse masks for diversity
3. **Predict masked tokens** from surrounding context
4. **Loss**: Cross-entropy on codebook indices

## EMG-Specific Configuration

For EMG signals (higher frequency content than EEG):

| Parameter | EEG (200 Hz) | EMG (1000+ Hz) |
|-----------|--------------|----------------|
| Sampling Rate | 200 Hz | 1000-2000 Hz |
| Codebook Levels | 8 | **16** |
| Kernel Sizes | (21, 15, 9, 5) | **(51, 17, 8, 5)** |
| Codebook Size | 8192 × 128 | 8192 × 128 |
| RVQ Codebooks | 4 | 4 |

### EMG Tokenizer Specifications

```python
# EMG-specific configuration
config = {
    "num_channels": 16,           # Match emg2pose/emg2qwerty
    "sample_rate": 1000,          # Resampled from 2kHz
    "patch_length": 1000,         # 1 second windows
    "num_scales": 4,              # Multi-scale branches
    "kernel_sizes": [51, 17, 8, 5],
    "embedding_dim": 128,
    "num_rvq_codebooks": 4,
    "codebook_levels": 16,        # More levels for EMG
    "codebook_size": 8192,
}
```

## Training Data

### EMG Models Trained On:
- **emg2pose**: 193 participants, 29 hand poses, 16 channels @ 2kHz
- **emg2qwerty**: 108 users, 346 hours, keyboard typing

### Pretraining Strategy:
1. Train tokenizer on large corpus (self-supervised reconstruction)
2. Freeze tokenizer, train foundation model (masked prediction)
3. Fine-tune on downstream tasks

## Using NeuroRVQ

### Installation

```bash
# Create environment
conda create -n neurorvq python=3.10
conda activate neurorvq

# Install dependencies
pip install torch transformers huggingface_hub
```

### Download Models

```python
from huggingface_hub import hf_hub_download

# EMG Tokenizer (144M params)
hf_hub_download(
    repo_id="ntinosbarmpas/NeuroRVQ",
    filename="pretrained_models/tokenizers/NeuroRVQ_EMG_tokenizer_v1.pt",
    local_dir="./"
)

# EMG Foundation Model (6M params)
hf_hub_download(
    repo_id="ntinosbarmpas/NeuroRVQ",
    filename="pretrained_models/foundation_models/NeuroRVQ_EMG_foundation_model_v1.pt",
    local_dir="./"
)
```

### Feature Extraction

```python
# Load tokenizer
tokenizer = load_neurorqv_tokenizer(
    model_path='./pretrained_models/tokenizers/NeuroRVQ_EMG_tokenizer_v1.pt'
)

# Extract features
emg_signal = torch.randn(1, 16, 2000)  # (batch, channels, time)
tokens, embeddings = tokenizer.encode(emg_signal)

# tokens: discrete indices for each scale
# embeddings: continuous representations before quantization
```

### Fine-tuning

```python
# Load foundation model for fine-tuning
model = load_neurorqv_fm(
    fine_tuning=True,
    model_path='./pretrained_models/foundation_models/NeuroRVQ_EMG_foundation_model_v1.pt'
)

# Add task-specific head
class WristControlHead(nn.Module):
    def __init__(self, input_dim=200, output_dim=1):
        super().__init__()
        self.head = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.head(x.mean(dim=1))  # Global average pooling

# Combine
full_model = nn.Sequential(model, WristControlHead())
```

## Performance

### EEG Benchmark (IEEE MLSP 2025)

| Task | NeuroRVQ | NeuroGPT | LaBraM |
|------|----------|----------|--------|
| Motor | **0.700** | 0.682 | 0.630 |
| ERP | **0.876** | 0.757 | 0.822 |
| Memory | 0.574 | **0.597** | 0.526 |
| Sleep | **0.728** | 0.674 | 0.652 |
| Eyes | **0.869** | 0.827 | 0.799 |
| **Mean** | **0.749** | 0.707 | 0.686 |

### Model Sizes

| Component | EEG | EMG |
|-----------|-----|-----|
| Tokenizer | 76M | 144M |
| Foundation Model | 6M | 6M |

## Why NeuroRVQ for Wrist Control?

1. **Pre-trained on EMG**: Already learned EMG signal structure from emg2pose/emg2qwerty
2. **Multi-scale features**: Captures both fast transients and slow trends
3. **Discrete tokens**: May improve generalization
4. **Small fine-tuning model**: Only 6M params to update

### Expected Benefits:
- Better cross-user generalization (pre-trained on diverse users)
- Richer feature representation than simple RMS
- Transfer learning from related tasks (pose estimation, typing)

## References

- [HuggingFace Model](https://huggingface.co/ntinosbarmpas/NeuroRVQ)
- [arXiv Paper](https://arxiv.org/abs/2510.13068)
- [emg2pose Dataset](https://github.com/facebookresearch/emg2pose)
- [emg2qwerty Dataset](https://github.com/facebookresearch/emg2qwerty)
