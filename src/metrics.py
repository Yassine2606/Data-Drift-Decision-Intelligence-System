"""Centralized metrics computation for model evaluation."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute classification metrics for binary/multiclass problems.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Dictionary with computed metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

    # Add ROC-AUC if applicable (binary classification)
    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred)
    except (ValueError, TypeError):
        metrics["roc_auc"] = None

    return metrics


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute regression metrics.

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary with regression metrics
    """
    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(mse)
    r2 = 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute confusion matrix components.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        Dictionary with TP, TN, FP, FN for binary classification
    """
    cm = confusion_matrix(y_true, y_pred)

    if cm.shape == (2, 2):
        return {
            "true_negatives": cm[0, 0],
            "false_positives": cm[0, 1],
            "false_negatives": cm[1, 0],
            "true_positives": cm[1, 1],
        }
    else:
        return {"confusion_matrix": cm.tolist()}
