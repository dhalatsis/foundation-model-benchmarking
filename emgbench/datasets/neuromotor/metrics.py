"""Metrics for generic neuromotor interface evaluation.

Three tasks with different metrics:
- discrete_gestures: Classification accuracy
- handwriting: Character Error Rate (CER)
- wrist: Target acquisition metrics
"""

from typing import Dict, List, Union

import torch


def accuracy(
    predictions: torch.Tensor, targets: torch.Tensor, top_k: int = 1
) -> float:
    """Compute classification accuracy.

    Args:
        predictions: Predicted logits or probabilities (N, C) or class indices (N,)
        targets: Ground truth class indices (N,)
        top_k: Consider prediction correct if target is in top-k predictions

    Returns:
        Accuracy as a float between 0 and 1
    """
    if predictions.dim() == 2:
        # predictions are logits/probabilities
        if top_k == 1:
            pred_classes = predictions.argmax(dim=1)
            correct = (pred_classes == targets).sum().item()
        else:
            _, top_k_preds = predictions.topk(top_k, dim=1)
            correct = (top_k_preds == targets.unsqueeze(1)).any(dim=1).sum().item()
    else:
        # predictions are already class indices
        correct = (predictions == targets).sum().item()

    return correct / len(targets)


def confusion_matrix(
    predictions: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Compute confusion matrix.

    Args:
        predictions: Predicted class indices (N,)
        targets: Ground truth class indices (N,)
        num_classes: Number of classes

    Returns:
        Confusion matrix of shape (num_classes, num_classes)
        where [i, j] = count of samples with true label i predicted as j
    """
    if predictions.dim() == 2:
        predictions = predictions.argmax(dim=1)

    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for t, p in zip(targets, predictions):
        cm[t.long(), p.long()] += 1
    return cm


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein (edit) distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def character_error_rate(
    predictions: Union[str, List[str]], targets: Union[str, List[str]]
) -> float:
    """Compute Character Error Rate (CER) for handwriting task.

    Args:
        predictions: Predicted string(s)
        targets: Ground truth string(s)

    Returns:
        CER as a float
    """
    if isinstance(predictions, str):
        predictions = [predictions]
        targets = [targets]

    total_distance = 0
    total_chars = 0

    for pred, target in zip(predictions, targets):
        total_distance += levenshtein_distance(pred, target)
        total_chars += len(target)

    if total_chars == 0:
        return 0.0 if total_distance == 0 else float("inf")

    return total_distance / total_chars


def target_acquisition_rate(
    cursor_positions: torch.Tensor,
    target_positions: torch.Tensor,
    target_radius: float,
    dwell_time_samples: int = 200,
) -> Dict[str, float]:
    """Compute target acquisition metrics for wrist control task.

    Args:
        cursor_positions: Cursor position over time (T,) or (N, T)
        target_positions: Target position(s) (scalar or (N,))
        target_radius: Radius within which target is considered acquired
        dwell_time_samples: Number of samples cursor must stay in target

    Returns:
        Dictionary with:
            - acquisition_rate: Fraction of targets successfully acquired
            - mean_time_to_target: Mean samples to first reach target
    """
    if cursor_positions.dim() == 1:
        cursor_positions = cursor_positions.unsqueeze(0)
        target_positions = target_positions.unsqueeze(0)

    n_trials = cursor_positions.shape[0]
    acquired = 0
    times_to_target = []

    for i in range(n_trials):
        cursor = cursor_positions[i]
        target = target_positions[i]

        # Check if within target radius
        in_target = (cursor - target).abs() < target_radius

        # Find first time reaching target
        reach_indices = torch.where(in_target)[0]
        if len(reach_indices) > 0:
            first_reach = reach_indices[0].item()
            times_to_target.append(first_reach)

            # Check for dwell time (consecutive samples in target)
            for start in reach_indices:
                end = start + dwell_time_samples
                if end <= len(in_target) and in_target[start:end].all():
                    acquired += 1
                    break

    acquisition_rate = acquired / n_trials if n_trials > 0 else 0.0
    mean_time = sum(times_to_target) / len(times_to_target) if times_to_target else float("inf")

    return {
        "acquisition_rate": acquisition_rate,
        "mean_time_to_target": mean_time,
    }


def compute_gesture_metrics(
    predictions: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> Dict[str, float]:
    """Compute all metrics for discrete gestures task.

    Args:
        predictions: Predicted logits (N, C) or class indices (N,)
        targets: Ground truth class indices (N,)
        num_classes: Number of gesture classes

    Returns:
        Dictionary with accuracy, top5_accuracy
    """
    return {
        "accuracy": accuracy(predictions, targets, top_k=1),
        "top5_accuracy": accuracy(predictions, targets, top_k=min(5, num_classes)),
    }


def compute_handwriting_metrics(
    predictions: Union[str, List[str]], targets: Union[str, List[str]]
) -> Dict[str, float]:
    """Compute all metrics for handwriting task.

    Args:
        predictions: Predicted string(s)
        targets: Ground truth string(s)

    Returns:
        Dictionary with cer
    """
    return {
        "cer": character_error_rate(predictions, targets),
    }


def compute_wrist_metrics(
    cursor_positions: torch.Tensor,
    target_positions: torch.Tensor,
    target_radius: float = 0.1,
    dwell_time_samples: int = 200,
) -> Dict[str, float]:
    """Compute all metrics for wrist control task.

    Args:
        cursor_positions: Cursor position over time
        target_positions: Target positions
        target_radius: Target acquisition radius
        dwell_time_samples: Required dwell time in samples

    Returns:
        Dictionary with acquisition_rate, mean_time_to_target
    """
    return target_acquisition_rate(
        cursor_positions, target_positions, target_radius, dwell_time_samples
    )
