"""Metrics for emg2qwerty keystroke decoding evaluation.

The primary metrics are Character Error Rate (CER) and Word Error Rate (WER),
computed using edit distance (Levenshtein distance).
"""

from typing import Dict, List, Union


def levenshtein_distance(s1: str, s2: str) -> int:
    """Compute Levenshtein (edit) distance between two strings.

    Args:
        s1: First string
        s2: Second string

    Returns:
        Minimum number of single-character edits (insertions, deletions,
        substitutions) required to change s1 into s2.
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            # Cost is 0 if characters match, 1 otherwise
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def character_error_rate(
    predictions: Union[str, List[str]], targets: Union[str, List[str]]
) -> float:
    """Compute Character Error Rate (CER).

    CER = (Substitutions + Deletions + Insertions) / Total Characters in Target

    Args:
        predictions: Predicted string(s)
        targets: Ground truth string(s)

    Returns:
        CER as a float between 0 and potentially > 1 (if predictions are longer)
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


def word_error_rate(
    predictions: Union[str, List[str]], targets: Union[str, List[str]]
) -> float:
    """Compute Word Error Rate (WER).

    WER = (Word Substitutions + Deletions + Insertions) / Total Words in Target

    Args:
        predictions: Predicted string(s)
        targets: Ground truth string(s)

    Returns:
        WER as a float between 0 and potentially > 1
    """
    if isinstance(predictions, str):
        predictions = [predictions]
        targets = [targets]

    total_distance = 0
    total_words = 0

    for pred, target in zip(predictions, targets):
        pred_words = pred.split()
        target_words = target.split()

        # Use levenshtein on word lists (convert to comparable format)
        total_distance += _word_levenshtein(pred_words, target_words)
        total_words += len(target_words)

    if total_words == 0:
        return 0.0 if total_distance == 0 else float("inf")

    return total_distance / total_words


def _word_levenshtein(s1: List[str], s2: List[str]) -> int:
    """Compute Levenshtein distance between word lists."""
    if len(s1) < len(s2):
        return _word_levenshtein(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = range(len(s2) + 1)
    for i, w1 in enumerate(s1):
        current_row = [i + 1]
        for j, w2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (w1 != w2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_qwerty_metrics(
    predictions: Union[str, List[str]], targets: Union[str, List[str]]
) -> Dict[str, float]:
    """Compute all emg2qwerty evaluation metrics.

    Args:
        predictions: Predicted string(s)
        targets: Ground truth string(s)

    Returns:
        Dictionary with keys:
            - cer: Character Error Rate
            - wer: Word Error Rate
    """
    return {
        "cer": character_error_rate(predictions, targets),
        "wer": word_error_rate(predictions, targets),
    }
