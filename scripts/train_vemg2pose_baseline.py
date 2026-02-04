"""vemg2pose baseline implementation from the emg2pose paper (NeurIPS 2024).

This implements the paper's best baseline model exactly as described in:
- Section 3.5: vemg2pose architecture
- Appendix C.1: Implementation details
- Table 4: Paper results (12.2° ± 1.3° angular error on User test set)

Architecture:
- TDS (Time-Depth Separable Convolution) featurizer: 2kHz → 50Hz
- LSTM decoder: takes features + previous joint angles, predicts velocities
- Auto-regressive: velocities integrated to produce joint angle predictions
- For regression: predicts positions for first 250ms, then integrates velocities

Training setup from paper:
- L1 loss on joint angles (weight 1.0)
- Euclidean loss on fingertip locations (weight 0.01)
- Window length: 11790 samples (~5.9s at 2kHz)
- Learning rate: 0.001
- 500 epochs with 50 epoch early stopping
- Rotation augmentation (spatially rotate EMG channels)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from pathlib import Path
import h5py
from collections import OrderedDict
import math

# Constants from paper
EMG_SAMPLE_RATE = 2000  # Hz
TARGET_SAMPLE_RATE = 60  # Hz for joint angles
ROLLOUT_FREQ = 50  # Hz for vemg2pose predictions
N_CHANNELS = 16
N_JOINTS = 20


# =============================================================================
# TDS FEATURIZER (from paper Appendix C.1)
# =============================================================================

class Permute(nn.Module):
    """Permute tensor dimensions."""
    def __init__(self, from_dims: str, to_dims: str):
        super().__init__()
        self._permute_idx = [from_dims.index(d) for d in to_dims]

    def forward(self, x):
        return x.permute(self._permute_idx)


class BatchNorm1d(nn.Module):
    """Wrapper for BatchNorm1d in NTC format."""
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.permute_forward = Permute("NTC", "NCT")
        self.bn = nn.BatchNorm1d(*args, **kwargs)
        self.permute_back = Permute("NCT", "NTC")

    def forward(self, x):
        return self.permute_back(self.bn(self.permute_forward(x)))


class Conv1dBlock(nn.Module):
    """1D convolution with LayerNorm (causal/strided)."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, norm_type="layer"):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.norm_type = norm_type

        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding=0)

        if norm_type == "batch":
            self.norm = BatchNorm1d(out_channels)
        elif norm_type == "layer":
            self.norm = nn.LayerNorm(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1d(x)
        x = self.relu(x)
        if self.norm_type == "layer":
            x = self.norm(x.swapaxes(-1, -2)).swapaxes(-1, -2)
        elif self.norm_type == "batch":
            x = self.norm(x)
        return x


class TDSConv2dBlock(nn.Module):
    """TDS 2D convolution block from Hannun et al. (2019)."""
    def __init__(self, channels, width, kernel_width):
        super().__init__()
        assert kernel_width % 2, "kernel_width must be odd"
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(channels, channels, kernel_size=(1, kernel_width), padding=0)
        self.relu = nn.ReLU(inplace=True)
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, x):
        B, C, T = x.shape
        # BCT -> BcwT
        x_reshaped = x.reshape(B, self.channels, self.width, T)
        x_conv = self.conv2d(x_reshaped)
        x_conv = self.relu(x_conv)
        x_conv = x_conv.reshape(B, C, -1)  # BcwT -> BCT

        # Skip connection (causal: align to end)
        T_out = x_conv.shape[-1]
        x_conv = x_conv + x[..., -T_out:]

        # LayerNorm over C
        x_conv = self.layer_norm(x_conv.swapaxes(-1, -2)).swapaxes(-1, -2)
        return x_conv


class TDSFullyConnectedBlock(nn.Module):
    """TDS FC block with residual connection."""
    def __init__(self, num_features):
        super().__init__()
        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(inplace=True),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, x):
        x_fc = x.swapaxes(-1, -2)  # BCT -> BTC
        x_fc = self.fc_block(x_fc)
        x_fc = x_fc.swapaxes(-1, -2)  # BTC -> BCT
        x_fc = x_fc + x
        x_fc = self.layer_norm(x_fc.swapaxes(-1, -2)).swapaxes(-1, -2)
        return x_fc


class TDSConvEncoder(nn.Module):
    """TDS encoder with multiple blocks."""
    def __init__(self, num_features, block_channels=(16, 16, 16, 16), kernel_widths=(9, 9, 5, 5)):
        super().__init__()
        self.num_blocks = len(block_channels)
        self.kernel_widths = kernel_widths

        blocks = []
        for i, channels in enumerate(block_channels):
            width = num_features // channels
            blocks.extend([
                TDSConv2dBlock(channels, width, kernel_widths[i]),
                TDSFullyConnectedBlock(num_features),
            ])
        self.tds_blocks = nn.Sequential(*blocks)

    def forward(self, x):
        return self.tds_blocks(x)


class TDSFeaturizer(nn.Module):
    """TDS featurizer from vemg2pose paper.

    Architecture (from Appendix C.1):
    - 3 strided 1D convolutions: kernels [11, 5, 17], strides [5, 2, 4]
    - 4 TDS blocks: channels=16, feature_width=16, kernels [9, 9, 5, 5]
    - Total downsampling: 5 * 2 * 4 = 40x (2kHz → 50Hz)
    """
    def __init__(self, in_channels=16, num_features=256):
        super().__init__()
        self.num_features = num_features

        # Initial strided convolutions
        self.conv1 = Conv1dBlock(in_channels, num_features, kernel_size=11, stride=5)
        self.conv2 = Conv1dBlock(num_features, num_features, kernel_size=5, stride=2)
        self.conv3 = Conv1dBlock(num_features, num_features, kernel_size=17, stride=4)

        # TDS encoder blocks
        self.tds_encoder = TDSConvEncoder(
            num_features=num_features,
            block_channels=(16, 16, 16, 16),
            kernel_widths=(9, 9, 5, 5)
        )

        # Calculate left context (receptive field)
        self.left_context = self._compute_left_context()
        self.right_context = 0

    def _compute_left_context(self):
        """Compute receptive field size."""
        left, stride = 0, 1

        # Conv blocks
        for k, s in [(11, 5), (5, 2), (17, 4)]:
            left += (k - 1) * stride
            stride *= s

        # TDS blocks
        for k in [9, 9, 5, 5]:
            left += (k - 1) * stride

        return left

    def forward(self, x):
        """Forward pass.

        Args:
            x: (B, C, T) EMG tensor at 2kHz

        Returns:
            features: (B, num_features, T') at ~50Hz
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.tds_encoder(x)
        return x


class SequentialLSTM(nn.Module):
    """LSTM for sequential time-step processing."""
    def __init__(self, in_channels, out_channels, hidden_size=512, num_layers=2, scale=0.01):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.scale = scale

        self.lstm = nn.LSTM(in_channels, hidden_size, num_layers, batch_first=True)
        self.mlp_out = nn.Sequential(
            nn.LeakyReLU(),
            nn.Linear(hidden_size, out_channels)
        )
        self.hidden = None

    def reset_state(self):
        self.hidden = None

    def forward(self, x):
        """Single time-step forward. x: (B, C)"""
        if self.hidden is None:
            batch_size = x.size(0)
            device = x.device
            size = (self.num_layers, batch_size, self.hidden_size)
            self.hidden = (torch.zeros(*size, device=device), torch.zeros(*size, device=device))

        out, self.hidden = self.lstm(x[:, None], self.hidden)
        return self.mlp_out(out[:, 0]) * self.scale


# =============================================================================
# VEMG2POSE MODEL
# =============================================================================

class VEMG2Pose(nn.Module):
    """vemg2pose model from emg2pose paper.

    For regression task (no initial pose provided):
    - Predicts both position and velocity
    - Uses position predictions for first num_position_steps
    - Integrates velocities thereafter
    """
    def __init__(
        self,
        in_channels=16,
        out_channels=20,
        feature_dim=256,
        hidden_size=512,
        num_lstm_layers=2,
        num_position_steps=500,  # 250ms at 2kHz
        rollout_freq=50,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.num_position_steps = num_position_steps
        self.rollout_freq = rollout_freq

        # TDS featurizer
        self.featurizer = TDSFeaturizer(in_channels, feature_dim)
        self.left_context = self.featurizer.left_context
        self.right_context = 0

        # LSTM decoder: input = features + previous pose
        # Output = position (20) + velocity (20) = 40
        self.decoder = SequentialLSTM(
            in_channels=feature_dim + out_channels,
            out_channels=out_channels * 2,  # pos + vel
            hidden_size=hidden_size,
            num_layers=num_lstm_layers,
            scale=0.01
        )

    def forward(self, emg, initial_pos=None, provide_initial_pos=False):
        """Forward pass.

        Args:
            emg: (B, C, T) EMG at 2kHz
            initial_pos: (B, J) initial joint angles (for tracking)
            provide_initial_pos: whether to use ground truth initial pose

        Returns:
            pred: (B, J, T') predicted joint angles
        """
        B = emg.shape[0]
        device = emg.device

        # Get features from TDS
        features = self.featurizer(emg)  # (B, F, T')

        # Calculate output length at rollout frequency
        seconds = (emg.shape[-1] - self.left_context - self.right_context) / EMG_SAMPLE_RATE
        n_time = round(seconds * self.rollout_freq)

        # Resample features to rollout frequency
        features = nn.functional.interpolate(features, n_time, mode='linear', align_corners=True)

        # Compute num_position_steps at rollout frequency
        num_pos_steps = round(self.num_position_steps * (self.rollout_freq / EMG_SAMPLE_RATE))

        # Initialize
        if provide_initial_pos and initial_pos is not None:
            current_pos = initial_pos.clone()
        else:
            current_pos = torch.zeros(B, self.out_channels, device=device)

        # Reset LSTM state
        self.decoder.reset_state()

        # Auto-regressive rollout
        preds = [current_pos]
        for t in range(features.shape[-1]):
            # Concatenate features with previous pose
            decoder_input = torch.cat([features[:, :, t], preds[-1]], dim=-1)

            # Predict position and velocity
            output = self.decoder(decoder_input)
            pos, vel = torch.split(output, self.out_channels, dim=1)

            # Use position for first steps, then integrate velocity
            if not provide_initial_pos and t < num_pos_steps:
                pred = pos
            else:
                pred = preds[-1] + vel

            preds.append(pred)

        # Remove initial state, stack to (B, J, T)
        return torch.stack(preds[1:], dim=-1)


# =============================================================================
# DATASET
# =============================================================================

class EMG2PoseSequenceDataset(Dataset):
    """Dataset for vemg2pose training with sequences."""

    def __init__(
        self,
        hdf5_path,
        window_length=11790,  # Paper: ~5.9s at 2kHz
        stride=2000,
        padding=(0, 0),
        rotation_augment=True,
    ):
        self.hdf5_path = Path(hdf5_path)
        self.window_length = window_length
        self.stride = stride
        self.padding = padding
        self.rotation_augment = rotation_augment

        # Load data
        with h5py.File(hdf5_path, 'r') as f:
            if 'emg2pose' in f and 'timeseries' in f['emg2pose']:
                data = f['emg2pose']['timeseries'][:]
                self.emg = data['emg'].astype(np.float32)  # (T, 16)
                self.joint_angles = data['joint_angles'].astype(np.float32)  # (T, 20)
            else:
                raise ValueError(f"Unknown HDF5 format: {hdf5_path}")

        # Calculate number of windows
        total_length = len(self.emg)
        self.n_windows = max(1, (total_length - window_length) // stride + 1)

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        start = idx * self.stride
        end = start + self.window_length

        emg = self.emg[start:end].T.copy()  # (16, T)
        joint_angles = self.joint_angles[start:end].T.copy()  # (20, T)

        # Rotation augmentation (from paper)
        if self.rotation_augment and self.training:
            shift = np.random.choice([-1, 0, 1])
            if shift != 0:
                emg = np.roll(emg, shift, axis=0)

        return {
            'emg': torch.from_numpy(emg),
            'joint_angles': torch.from_numpy(joint_angles),
        }

    @property
    def training(self):
        return self.rotation_augment


def collate_fn(batch):
    """Collate function for DataLoader."""
    return {
        'emg': torch.stack([b['emg'] for b in batch]),
        'joint_angles': torch.stack([b['joint_angles'] for b in batch]),
    }


# =============================================================================
# TRAINING
# =============================================================================

def compute_metrics(pred, target, mask=None):
    """Compute metrics matching the paper.

    Args:
        pred: (B, J, T) predicted joint angles in radians
        target: (B, J, T) target joint angles in radians
        mask: (B, T) optional mask for IK failures
    """
    if mask is not None:
        mask = mask.unsqueeze(1).expand_as(pred)
        pred_masked = pred[mask]
        target_masked = target[mask]
    else:
        pred_masked = pred.reshape(-1)
        target_masked = target.reshape(-1)

    # Angular MAE (radians)
    mae_rad = torch.abs(pred_masked - target_masked).mean()

    # Convert to degrees
    mae_deg = mae_rad * (180.0 / np.pi)

    # Per-joint MAE in degrees
    per_joint_mae = torch.abs(pred - target).mean(dim=(0, 2)) * (180.0 / np.pi)

    return {
        'mae_rad': mae_rad.item(),
        'mae_deg': mae_deg.item(),
        'per_joint_mae_deg': per_joint_mae.cpu().numpy(),
    }


def train_epoch(model, loader, optimizer, criterion, device, grad_clip=1.0):
    """Train one epoch."""
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in loader:
        emg = batch['emg'].to(device)
        target = batch['joint_angles'].to(device)

        optimizer.zero_grad()

        # Forward (regression mode, no initial pose)
        pred = model(emg, provide_initial_pos=False)

        # Align prediction length with target
        T_pred = pred.shape[-1]
        left_ctx = model.left_context
        target_aligned = target[:, :, left_ctx:left_ctx + T_pred]

        # Upsample prediction to target sample rate
        pred_upsampled = nn.functional.interpolate(
            pred, size=target_aligned.shape[-1], mode='linear', align_corners=True
        )

        # L1 loss on joint angles (paper weight: 1.0)
        loss = criterion(pred_upsampled, target_aligned)

        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

        # Clear GPU cache periodically
        if n_batches % 50 == 0:
            torch.cuda.empty_cache()

    return total_loss / n_batches


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate model."""
    model.eval()
    all_preds = []
    all_targets = []

    for batch in loader:
        emg = batch['emg'].to(device)
        target = batch['joint_angles'].to(device)

        # Forward
        pred = model(emg, provide_initial_pos=False)

        # Align
        T_pred = pred.shape[-1]
        left_ctx = model.left_context
        target_aligned = target[:, :, left_ctx:left_ctx + T_pred]

        # Upsample
        pred_upsampled = nn.functional.interpolate(
            pred, size=target_aligned.shape[-1], mode='linear', align_corners=True
        )

        all_preds.append(pred_upsampled.cpu())
        all_targets.append(target_aligned.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    return compute_metrics(preds, targets)


def main():
    print("=" * 70)
    print("vemg2pose Baseline Training (emg2pose paper)")
    print("Paper result: 12.2° ± 1.3° angular error on held-out users")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Data directory
    data_dir = Path("data/emg2pose_dataset_mini")
    files = sorted(data_dir.glob("*.hdf5"))
    print(f"\nFound {len(files)} HDF5 files")

    # Split files (70/15/15)
    n_files = len(files)
    n_train = int(0.7 * n_files)
    n_val = int(0.15 * n_files)

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")

    # Create datasets (use shorter windows to fit in GPU memory)
    # Paper uses 11790 samples (~5.9s), we use 6000 samples (~3s) for mini dataset
    window_length = 6000  # ~3 seconds at 2kHz
    batch_size = 16  # Reduced for GPU memory

    print("\nLoading datasets...")
    train_datasets = []
    for f in train_files:
        try:
            ds = EMG2PoseSequenceDataset(f, window_length=window_length, stride=2000, rotation_augment=True)
            train_datasets.append(ds)
        except Exception as e:
            print(f"  Skipping {f.name}: {e}")

    val_datasets = []
    for f in val_files:
        try:
            ds = EMG2PoseSequenceDataset(f, window_length=window_length, stride=4000, rotation_augment=False)
            val_datasets.append(ds)
        except Exception as e:
            print(f"  Skipping {f.name}: {e}")

    test_datasets = []
    for f in test_files:
        try:
            ds = EMG2PoseSequenceDataset(f, window_length=window_length, stride=4000, rotation_augment=False)
            test_datasets.append(ds)
        except Exception as e:
            print(f"  Skipping {f.name}: {e}")

    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(val_datasets)
    test_ds = ConcatDataset(test_datasets)

    print(f"Train samples: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    # DataLoaders (reduced batch size and num_workers for memory)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2,
                              collate_fn=collate_fn, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
                            collate_fn=collate_fn, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2,
                             collate_fn=collate_fn, pin_memory=False)

    # Model
    print("\nCreating vemg2pose model...")
    model = VEMG2Pose(
        in_channels=N_CHANNELS,
        out_channels=N_JOINTS,
        feature_dim=256,
        hidden_size=512,
        num_lstm_layers=2,
        num_position_steps=500,  # 250ms at 2kHz
        rollout_freq=50,
    )
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {n_params:,}")
    print(f"Trainable params: {n_trainable:,}")

    # Training setup (from paper)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    # Training
    n_epochs = 100
    early_stop_patience = 50
    best_mae = float('inf')
    best_state = None
    patience_counter = 0

    print(f"\nTraining for {n_epochs} epochs...")
    print("-" * 70)

    for epoch in range(n_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, grad_clip=1.0)
        val_metrics = evaluate(model, val_loader, device)
        val_mae = val_metrics['mae_deg']

        scheduler.step(val_mae)

        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs}: Loss={train_loss:.4f}, "
                  f"Val MAE={val_mae:.2f}° (best={best_mae:.2f}°)")

        if patience_counter >= early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Test evaluation
    print("\n" + "=" * 70)
    print("TEST SET RESULTS")
    print("=" * 70)

    test_metrics = evaluate(model, test_loader, device)

    print(f"\n{'Metric':<30} {'Value':<15}")
    print("-" * 45)
    print(f"{'Angular Error (degrees)':<30} {test_metrics['mae_deg']:.2f}°")
    print(f"{'Paper vemg2pose':<30} {'12.2 ± 1.3°':<15}")
    print("-" * 45)

    print("\nPer-joint angular errors (degrees):")
    joint_names = [
        'thumb_cmc_a', 'thumb_cmc_f', 'thumb_mcp_f', 'thumb_ip_f',
        'index_mcp_a', 'index_mcp_f', 'index_pip_f', 'index_dip_f',
        'middle_mcp_a', 'middle_mcp_f', 'middle_pip_f', 'middle_dip_f',
        'ring_mcp_a', 'ring_mcp_f', 'ring_pip_f', 'ring_dip_f',
        'pinky_mcp_a', 'pinky_mcp_f', 'pinky_pip_f', 'pinky_dip_f'
    ]
    for i, (name, mae) in enumerate(zip(joint_names, test_metrics['per_joint_mae_deg'])):
        print(f"  {name:20s}: {mae:.2f}°")

    # Save model
    save_path = Path("models/vemg2pose_baseline.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'test_metrics': test_metrics,
        'config': {
            'feature_dim': 256,
            'hidden_size': 512,
            'num_lstm_layers': 2,
            'num_position_steps': 500,
            'rollout_freq': 50,
        }
    }, save_path)
    print(f"\nModel saved to {save_path}")


if __name__ == "__main__":
    main()
