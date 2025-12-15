"""Monitor model performance degradation over time windows."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from src.metrics import compute_classification_metrics


class PerformanceMonitor:
    """Track and compare model performance across time windows."""

    def __init__(self, metric_names: List[str] = None):
        """
        Initialize performance monitor.

        Args:
            metric_names: List of metrics to track
        """
        self.metric_names = metric_names or ["accuracy", "precision", "recall", "f1", "roc_auc"]
        self.performance_history = []

    def evaluate_window(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        window_name: str,
        timestamp: str = None
    ) -> Dict:
        """
        Evaluate model on a time window.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            window_name: Name/identifier for this window
            timestamp: Optional timestamp for the window

        Returns:
            Dictionary with computed metrics
        """
        metrics = compute_classification_metrics(y_true, y_pred)

        result = {
            "window": window_name,
            "timestamp": timestamp,
            "sample_size": len(y_true),
            "positive_rate": (y_true == 1).sum() / len(y_true),
        }
        result.update(metrics)

        self.performance_history.append(result)
        return result

    def compare_windows(
        self, baseline_window: str, current_window: str
    ) -> Dict:
        """
        Compare performance between two time windows.

        Args:
            baseline_window: Name of baseline window
            current_window: Name of current window

        Returns:
            Dictionary with degradation metrics
        """
        baseline = next(
            (w for w in self.performance_history if w["window"] == baseline_window),
            None
        )
        current = next(
            (w for w in self.performance_history if w["window"] == current_window),
            None
        )

        if baseline is None or current is None:
            raise ValueError(f"Window not found in history")

        comparison = {
            "baseline_window": baseline_window,
            "current_window": current_window,
            "metric_changes": {},
        }

        for metric in self.metric_names:
            if metric in baseline and metric in current:
                baseline_val = baseline[metric]
                current_val = current[metric]

                if baseline_val is not None and current_val is not None:
                    absolute_change = current_val - baseline_val
                    relative_change = (absolute_change / baseline_val) * 100 if baseline_val != 0 else 0

                    comparison["metric_changes"][metric] = {
                        "baseline": baseline_val,
                        "current": current_val,
                        "absolute_change": absolute_change,
                        "relative_change_pct": relative_change,
                        "degraded": absolute_change < 0,
                    }

        return comparison

    def identify_performance_degradation(
        self, threshold: float = -0.05
    ) -> Dict[str, List]:
        """
        Identify metrics that have degraded beyond threshold.

        Args:
            threshold: Minimum acceptable change (default -5%)

        Returns:
            Dictionary with degraded metrics per comparison
        """
        degradation = {}

        # Compare consecutive windows
        for i in range(len(self.performance_history) - 1):
            baseline = self.performance_history[i]
            current = self.performance_history[i + 1]

            comparison_key = f"{baseline['window']} → {current['window']}"
            degraded_metrics = []

            for metric in self.metric_names:
                if metric in baseline and metric in current:
                    baseline_val = baseline[metric]
                    current_val = current[metric]

                    if baseline_val is not None and current_val is not None:
                        relative_change = (
                            (current_val - baseline_val) / baseline_val
                            if baseline_val != 0
                            else 0
                        )

                        if relative_change < threshold:
                            degraded_metrics.append({
                                "metric": metric,
                                "relative_change_pct": relative_change * 100,
                                "baseline": baseline_val,
                                "current": current_val,
                            })

            if degraded_metrics:
                degradation[comparison_key] = degraded_metrics

        return degradation

    def get_history_df(self) -> pd.DataFrame:
        """
        Get performance history as dataframe.

        Returns:
            DataFrame with all performance evaluations
        """
        return pd.DataFrame(self.performance_history)

    def summarize_impact(self) -> Dict:
        """
        Summarize overall performance impact.

        Returns:
            Dictionary with summary statistics
        """
        if len(self.performance_history) < 2:
            return {"status": "Insufficient data for comparison"}

        first_window = self.performance_history[0]
        last_window = self.performance_history[-1]

        summary = {
            "total_windows_evaluated": len(self.performance_history),
            "first_window": first_window["window"],
            "last_window": last_window["window"],
            "metric_changes": {},
        }

        for metric in self.metric_names:
            if metric in first_window and metric in last_window:
                first_val = first_window[metric]
                last_val = last_window[metric]

                if first_val is not None and last_val is not None:
                    summary["metric_changes"][metric] = {
                        "initial": first_val,
                        "final": last_val,
                        "absolute_change": last_val - first_val,
                        "relative_change_pct": ((last_val - first_val) / first_val * 100) if first_val != 0 else 0,
                    }

        return summary
