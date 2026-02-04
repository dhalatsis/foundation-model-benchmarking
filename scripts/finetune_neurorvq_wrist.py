"""Fine-tune NeuroRVQ foundation model on wrist control task."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pretrained_models', 'neurorvq'))

import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from functools import partial
from scipy import signal
import h5py

# NeuroRVQ imports
from NeuroRVQ_EMG.NeuroRVQ import NeuroRVQFM
from NeuroRVQ_EMG.NeuroRVQ_modules import get_encoder_decoder_params

SAMPLE_RATE_ORIGINAL = 2000  # Original neuromotor data
SAMPLE_RATE_NEURORVQ = 1000  # NeuroRVQ expects 1000 Hz
PATCH_SIZE = 200  # NeuroRVQ patch size


class WristDataset(Dataset):
    """Dataset for wrist control with NeuroRVQ-compatible format."""

    def __init__(self, emg, targets, patch_size=200, n_patches=5):
        """
        Args:
            emg: EMG data (N_samples, 16) at 1000 Hz
            targets: Wrist angle targets (N_samples,)
            patch_size: Size of each patch (200 samples = 200ms at 1kHz)
            n_patches: Number of patches per sample (5 = 1 second)
        """
        self.emg = emg
        self.targets = targets
        self.patch_size = patch_size
        self.n_patches = n_patches
        self.window_size = patch_size * n_patches  # Total samples per window

        # Calculate number of valid windows
        self.n_windows = (len(emg) - self.window_size) // patch_size + 1

        # Precompute normalization stats
        self.emg_mean = np.mean(emg, axis=0)
        self.emg_std = np.std(emg, axis=0) + 1e-8

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        start = idx * self.patch_size
        end = start + self.window_size

        # Get EMG window: (window_size, 16)
        emg_window = self.emg[start:end]

        # Normalize
        emg_window = (emg_window - self.emg_mean) / self.emg_std

        # Reshape to NeuroRVQ format: (16, n_patches, patch_size)
        # Original: (window_size, 16) -> (16, window_size) -> (16, n_patches, patch_size)
        emg_window = emg_window.T  # (16, window_size)
        emg_window = emg_window.reshape(16, self.n_patches, self.patch_size)

        # Target is the wrist angle at the end of the window
        target = self.targets[end - 1]

        return torch.from_numpy(emg_window).float(), torch.tensor([target], dtype=torch.float32)


class NeuroRVQWristModel(nn.Module):
    """NeuroRVQ foundation model with wrist control regression head.

    Simplified approach: use only the multi-scale convolutional features
    without the full transformer processing (which requires complex embedding handling).
    """

    def __init__(self, foundation_model, embed_dim=200, freeze_backbone=True):
        super().__init__()
        self.patch_embed = foundation_model.patch_embed
        self.embed_dim = embed_dim

        # Freeze backbone if requested
        if freeze_backbone:
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        # Multi-scale features are concatenated from 4 branches
        # Each branch outputs (batch, n_electrodes*n_patches, out_chans*reduced_time)
        # After the 2-stage conv, we get features of size (T/8) * out_chans
        # For patch_size=200, out_chans=8: (200/8) * 8 = 200
        feature_dim = 200 * 4  # 4 branches, each produces 200-dim after pooling

        # Regression head
        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x, temporal_ix=None, spatial_ix=None):
        """
        Args:
            x: (batch, 16, n_patches, patch_size)
            temporal_ix, spatial_ix: ignored (kept for compatibility)
        """
        # Get multi-scale features from convolutional encoder
        # x1-x4: (batch, n_electrodes*n_patches, out_chans*reduced_time)
        x1, x2, x3, x4 = self.patch_embed(x)

        # Global average pooling over spatial/temporal dimensions
        # Each xi has shape (batch, seq_len, feature_dim)
        x1 = x1.mean(dim=1)  # (batch, feature_dim)
        x2 = x2.mean(dim=1)
        x3 = x3.mean(dim=1)
        x4 = x4.mean(dim=1)

        # Concatenate all scales
        combined = torch.cat([x1, x2, x3, x4], dim=-1)  # (batch, feature_dim * 4)

        # Regression head
        output = self.head(combined)

        return output


def load_wrist_data(data_dir, resample_rate=1000):
    """Load and preprocess wrist control data."""
    files = sorted(Path(data_dir).glob("*.hdf5"))

    all_emg = []
    all_wrist = []

    print(f"Loading {len(files)} files...")
    for f in files:
        with h5py.File(f, 'r') as hf:
            data = hf['data'][:]
            emg = data['emg']  # (T, 16)
            wrist = data['wrist_angles'][:, 0]  # Use first angle (flexion/extension)

            # Resample from 2kHz to 1kHz
            if resample_rate != SAMPLE_RATE_ORIGINAL:
                factor = SAMPLE_RATE_ORIGINAL // resample_rate
                emg = emg[::factor]
                wrist = wrist[::factor]

            all_emg.append(emg)
            all_wrist.append(wrist)
        print(f"  Loaded {f.name}: {len(emg)} samples")

    emg = np.concatenate(all_emg, axis=0).astype(np.float32)
    wrist = np.concatenate(all_wrist, axis=0).astype(np.float32)

    # Normalize targets
    wrist_mean = np.mean(wrist)
    wrist_std = np.std(wrist)
    wrist = (wrist - wrist_mean) / wrist_std

    return emg, wrist, wrist_mean, wrist_std


def create_embedding_indices(batch_size, n_patches, n_channels=16, device='cpu'):
    """Create temporal and spatial embedding indices for NeuroRVQ."""
    # Temporal: each patch gets index 0 to n_patches-1
    temporal_ix = torch.arange(n_patches).unsqueeze(0).expand(batch_size, -1).to(device)

    # Spatial: all patches come from the same "electrode" (we treat all 16 as one)
    # For simplicity, use index 1 (0 is cls token)
    spatial_ix = torch.ones(batch_size, n_patches, dtype=torch.long).to(device)

    return temporal_ix, spatial_ix


def train_model(model, train_loader, val_loader, device, n_epochs=20, lr=5e-4):
    """Train the model."""
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-2
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, n_epochs)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_state = None

    for epoch in range(n_epochs):
        # Training
        model.train()
        epoch_loss = 0
        n_batches = 0

        for emg, target in train_loader:
            emg, target = emg.to(device), target.to(device)

            optimizer.zero_grad()
            pred = model(emg)
            loss = criterion(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_losses.append(epoch_loss / n_batches)
        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for emg, target in val_loader:
                emg, target = emg.to(device), target.to(device)

                pred = model(emg)
                val_loss += criterion(pred, target).item()

                all_preds.append(pred.cpu().numpy())
                all_targets.append(target.cpu().numpy())

        val_loss /= len(val_loader)
        val_losses.append(val_loss)

        # Compute correlation
        preds = np.concatenate(all_preds).flatten()
        targets = np.concatenate(all_targets).flatten()
        corr = np.corrcoef(preds, targets)[0, 1]

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{n_epochs} - Train: {train_losses[-1]:.4f}, Val: {val_loss:.4f}, Corr: {corr:.4f}")

    model.load_state_dict(best_state)
    return train_losses, val_losses


def main():
    print("=" * 70)
    print("NeuroRVQ Fine-tuning on Wrist Control")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Paths
    data_dir = Path("data/neuromotor/wrist")
    config_path = Path("pretrained_models/neurorvq/flags/NeuroRVQ_EMG_v1.yml")
    model_path = Path("pretrained_models/neurorvq/pretrained_models/foundation_models/NeuroRVQ_EMG_foundation_model_v1.pt")

    # Load config
    print("\n[1/5] Loading config...")
    with open(config_path, 'r') as f:
        args = yaml.safe_load(f)

    # Load data
    print("\n[2/5] Loading data...")
    emg, wrist, wrist_mean, wrist_std = load_wrist_data(data_dir)
    print(f"Total samples: {len(emg)} ({len(emg)/SAMPLE_RATE_NEURORVQ/60:.1f} min at 1kHz)")

    # Split data (70/15/15)
    n = len(emg)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    n_patches = 5  # 1 second windows
    train_ds = WristDataset(emg[:train_end], wrist[:train_end], patch_size=PATCH_SIZE, n_patches=n_patches)
    val_ds = WristDataset(emg[train_end:val_end], wrist[train_end:val_end], patch_size=PATCH_SIZE, n_patches=n_patches)
    test_ds = WristDataset(emg[val_end:], wrist[val_end:], patch_size=PATCH_SIZE, n_patches=n_patches)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=32, num_workers=4, pin_memory=True)

    # Load foundation model
    print("\n[3/5] Loading NeuroRVQ foundation model...")

    # Set number of global electrodes (for position embedding)
    args['n_global_electrodes'] = 16  # Our 16 EMG channels

    foundation_model = NeuroRVQFM(
        n_patches=args['n_patches'],
        patch_size=args['patch_size'],
        in_chans=args['in_chans_second_stage'],
        out_chans=args['out_chans_second_stage'],
        num_classes=0,  # No classification head
        embed_dim=args['embed_dim_second_stage'],
        depth=args['depth_second_stage'],
        num_heads=args['num_heads_second_stage'],
        mlp_ratio=args['mlp_ratio_second_stage'],
        qkv_bias=args['qkv_bias_second_stage'],
        qk_norm=partial(nn.LayerNorm, eps=1e-6),
        drop_rate=args['drop_rate_second_stage'],
        attn_drop_rate=args['attn_drop_rate_second_stage'],
        drop_path_rate=args['drop_path_rate_second_stage'],
        init_values=args['init_values_second_stage'],
        init_scale=args['init_scale_second_stage'],
        n_global_electrodes=args['n_global_electrodes'],
        use_as_encoder=True,
        vocab_size=args['n_code'],
        use_for_pretraining=False
    )

    # Load pretrained weights
    state_dict = torch.load(model_path, map_location='cpu')
    missing, unexpected = foundation_model.load_state_dict(state_dict, strict=False)
    print(f"Loaded pretrained weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    total_params = sum(p.numel() for p in foundation_model.parameters())
    print(f"Foundation model params: {total_params:,}")

    # Create full model with regression head
    print("\n[4/5] Creating model with regression head...")
    model = NeuroRVQWristModel(foundation_model, embed_dim=args['embed_dim_second_stage'], freeze_backbone=True)
    model = model.to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params (head only): {trainable_params:,}")

    # Train
    print("\n[5/5] Training...")
    train_losses, val_losses = train_model(model, train_loader, val_loader, device, n_epochs=20, lr=5e-4)

    # Evaluate on test set
    print("\n" + "=" * 70)
    print("EVALUATION ON TEST SET")
    print("=" * 70)

    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for emg, target in test_loader:
            emg, target = emg.to(device), target.to(device)

            pred = model(emg)
            all_preds.append(pred.cpu().numpy())
            all_targets.append(target.cpu().numpy())

    preds = np.concatenate(all_preds).flatten()
    targets = np.concatenate(all_targets).flatten()

    mse = np.mean((preds - targets) ** 2)
    rmse = np.sqrt(mse)
    corr = np.corrcoef(preds, targets)[0, 1]
    rmse_deg = rmse * np.degrees(wrist_std)

    print(f"NeuroRVQ (frozen backbone):")
    print(f"  Correlation: {corr:.4f}")
    print(f"  RMSE: {rmse:.4f} (normalized) / {rmse_deg:.2f} deg")

    print("\n" + "=" * 70)
    print("COMPARISON WITH BASELINES")
    print("=" * 70)
    print("| Model            | Params     | Correlation | RMSE (deg) |")
    print("|------------------|------------|-------------|------------|")
    print("| Linear           | 17         | 0.227       | 12.04      |")
    print("| MLP              | 5,313      | 0.378       | 10.33      |")
    print("| Temporal MLP     | 12,545     | 0.383       | 10.25      |")
    print(f"| NeuroRVQ (head)  | {trainable_params:,}     | {corr:.3f}       | {rmse_deg:.2f}      |")
    print("=" * 70)

    return corr, rmse_deg


if __name__ == "__main__":
    main()
