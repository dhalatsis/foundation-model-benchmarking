"""Metrics for emg2pose hand pose regression evaluation."""

from typing import Dict

import torch
import torch.nn.functional as F


def joint_angle_rmse(
    predictions: torch.Tensor, targets: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Compute Root Mean Square Error for joint angle predictions.

    Args:
        predictions: Predicted joint angles (batch, time, joints) or (batch, joints)
        targets: Ground truth joint angles, same shape as predictions
        reduction: 'mean' for scalar, 'none' for per-joint RMSE

    Returns:
        RMSE value(s) in same units as input (typically radians)
    """
    mse = F.mse_loss(predictions, targets, reduction="none")

    if reduction == "none":
        # Per-joint RMSE: average over batch and time, keep joints
        return torch.sqrt(mse.mean(dim=tuple(range(mse.dim() - 1))))
    else:
        return torch.sqrt(mse.mean())


def joint_angle_mae(
    predictions: torch.Tensor, targets: torch.Tensor, reduction: str = "mean"
) -> torch.Tensor:
    """Compute Mean Absolute Error for joint angle predictions.

    Args:
        predictions: Predicted joint angles
        targets: Ground truth joint angles
        reduction: 'mean' for scalar, 'none' for per-joint MAE

    Returns:
        MAE value(s) in same units as input
    """
    mae = F.l1_loss(predictions, targets, reduction="none")

    if reduction == "none":
        return mae.mean(dim=tuple(range(mae.dim() - 1)))
    else:
        return mae.mean()


def pearson_correlation(
    predictions: torch.Tensor, targets: torch.Tensor, dim: int = 0
) -> torch.Tensor:
    """Compute Pearson correlation coefficient.

    Args:
        predictions: Predicted values
        targets: Ground truth values
        dim: Dimension along which to compute correlation

    Returns:
        Correlation coefficient(s)
    """
    pred_centered = predictions - predictions.mean(dim=dim, keepdim=True)
    target_centered = targets - targets.mean(dim=dim, keepdim=True)

    numerator = (pred_centered * target_centered).sum(dim=dim)
    denominator = torch.sqrt(
        (pred_centered**2).sum(dim=dim) * (target_centered**2).sum(dim=dim)
    )

    # Avoid division by zero
    correlation = numerator / (denominator + 1e-8)
    return correlation


def compute_pose_metrics(
    predictions: torch.Tensor, targets: torch.Tensor
) -> Dict[str, float]:
    """Compute all emg2pose evaluation metrics.

    Includes metrics compatible with the emg2pose paper (NeurIPS 2024):
    - Angular error in degrees (MAE) - primary paper metric
    - RMSE in degrees
    - Pearson correlation

    Args:
        predictions: Predicted joint angles (N, T, 20) or (N, 20) in radians
        targets: Ground truth joint angles, same shape, in radians

    Returns:
        Dictionary with keys:
            - rmse: Overall RMSE (radians)
            - rmse_degrees: Overall RMSE (degrees)
            - mae: Mean Absolute Error (radians)
            - angular_error_degrees: MAE in degrees (paper metric)
            - correlation: Mean Pearson correlation across joints
            - per_joint_correlation: List of per-joint correlations
            - per_joint_mae_degrees: List of per-joint MAE in degrees
    """
    # Flatten time dimension if present
    if predictions.dim() == 3:
        predictions = predictions.reshape(-1, predictions.shape[-1])
        targets = targets.reshape(-1, targets.shape[-1])

    rmse = joint_angle_rmse(predictions, targets).item()
    mae = joint_angle_mae(predictions, targets).item()

    # Per-joint RMSE and MAE
    per_joint_rmse = joint_angle_rmse(predictions, targets, reduction="none")
    per_joint_mae = joint_angle_mae(predictions, targets, reduction="none")

    # Per-joint correlation, then average
    correlations = pearson_correlation(predictions, targets, dim=0)
    mean_correlation = correlations.mean().item()

    # Convert to degrees for paper comparison
    RAD_TO_DEG = 180.0 / 3.14159265359

    return {
        "rmse": rmse,
        "rmse_degrees": rmse * RAD_TO_DEG,
        "mae": mae,
        "angular_error_degrees": mae * RAD_TO_DEG,  # Paper metric
        "correlation": mean_correlation,
        "per_joint_correlation": correlations.tolist(),
        "per_joint_rmse_degrees": (per_joint_rmse * RAD_TO_DEG).tolist(),
        "per_joint_mae_degrees": (per_joint_mae * RAD_TO_DEG).tolist(),
    }
