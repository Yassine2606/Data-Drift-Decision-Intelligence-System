"""Drift detection algorithms: PSI and KS-test."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, List


class PopulationStabilityIndex:
    """Compute Population Stability Index (PSI) for feature distributions."""

    @staticmethod
    def compute_psi(
        baseline: np.ndarray, current: np.ndarray, n_bins: int = 10
    ) -> float:
        """
        Compute PSI between two distributions.

        PSI = sum((current_pct - baseline_pct) * ln(current_pct / baseline_pct))

        Args:
            baseline: Baseline period values
            current: Current period values
            n_bins: Number of bins for histogram

        Returns:
            PSI value (0 = no drift, >0.25 = significant drift)
        """
        # Create bins based on baseline data
        bins = np.linspace(baseline.min(), max(baseline.max(), current.max()), n_bins + 1)
        bins[0] = -np.inf
        bins[-1] = np.inf

        # Compute percentages
        baseline_counts = np.histogram(baseline, bins=bins)[0]
        current_counts = np.histogram(current, bins=bins)[0]

        baseline_pct = baseline_counts / len(baseline)
        current_pct = current_counts / len(current)

        # Add small epsilon to avoid log(0)
        epsilon = 1e-10
        baseline_pct = np.maximum(baseline_pct, epsilon)
        current_pct = np.maximum(current_pct, epsilon)

        # Compute PSI
        psi = np.sum((current_pct - baseline_pct) * np.log(current_pct / baseline_pct))

        return float(psi)

    @staticmethod
    def interpret_psi(psi_value: float) -> str:
        """
        Interpret PSI value.

        Args:
            psi_value: PSI value

        Returns:
            Interpretation string
        """
        if psi_value < 0.1:
            return "No significant drift"
        elif psi_value < 0.25:
            return "Small drift"
        else:
            return "Significant drift"


class KolmogorovSmirnovTest:
    """Kolmogorov-Smirnov test for distribution comparison."""

    @staticmethod
    def compute_ks_statistic(baseline: np.ndarray, current: np.ndarray) -> Tuple[float, float]:
        """
        Compute KS statistic and p-value.

        Args:
            baseline: Baseline period values
            current: Current period values

        Returns:
            Tuple of (statistic, p_value)
        """
        statistic, p_value = stats.ks_2samp(baseline, current)
        return float(statistic), float(p_value)

    @staticmethod
    def interpret_ks_test(p_value: float, alpha: float = 0.05) -> str:
        """
        Interpret KS test result.

        Args:
            p_value: p-value from KS test
            alpha: Significance level

        Returns:
            Interpretation string
        """
        if p_value < alpha:
            return "Significant drift detected (reject null hypothesis)"
        else:
            return "No significant drift detected (fail to reject null hypothesis)"


class DriftDetector:
    """Unified interface for drift detection across features."""

    def __init__(self, numeric_cols: List[str], categorical_cols: List[str] = None):
        """
        Initialize drift detector.

        Args:
            numeric_cols: List of numeric feature names
            categorical_cols: List of categorical feature names
        """
        self.numeric_cols = numeric_cols
        self.categorical_cols = categorical_cols or []
        self.psi_computer = PopulationStabilityIndex()
        self.ks_tester = KolmogorovSmirnovTest()

    def detect_drift(
        self, baseline_df: pd.DataFrame, current_df: pd.DataFrame
    ) -> Dict:
        """
        Detect drift in all features.

        Args:
            baseline_df: Baseline period dataframe
            current_df: Current period dataframe

        Returns:
            Dictionary with drift results per feature
        """
        drift_results = {}

        # Numeric features: PSI and KS test
        for col in self.numeric_cols:
            if col in baseline_df.columns and col in current_df.columns:
                baseline_values = baseline_df[col].dropna().values
                current_values = current_df[col].dropna().values

                if len(baseline_values) > 0 and len(current_values) > 0:
                    psi = self.psi_computer.compute_psi(baseline_values, current_values)
                    ks_stat, ks_pval = self.ks_tester.compute_ks_statistic(
                        baseline_values, current_values
                    )

                    drift_results[col] = {
                        "type": "numeric",
                        "psi": psi,
                        "psi_interpretation": self.psi_computer.interpret_psi(psi),
                        "ks_statistic": ks_stat,
                        "ks_pvalue": ks_pval,
                        "ks_interpretation": self.ks_tester.interpret_ks_test(ks_pval),
                    }

        # Categorical features: Chi-square test (optional)
        for col in self.categorical_cols:
            if col in baseline_df.columns and col in current_df.columns:
                baseline_counts = baseline_df[col].value_counts(normalize=True)
                current_counts = current_df[col].value_counts(normalize=True)

                # Align indices
                all_categories = set(baseline_counts.index) | set(current_counts.index)
                baseline_counts = baseline_counts.reindex(all_categories, fill_value=0)
                current_counts = current_counts.reindex(all_categories, fill_value=0)

                chi2, chi2_pval = stats.chisquare(
                    current_counts + 1e-10, baseline_counts + 1e-10
                )

                drift_results[col] = {
                    "type": "categorical",
                    "chi2_statistic": chi2,
                    "chi2_pvalue": chi2_pval,
                    "chi2_interpretation": (
                        "Significant drift" if chi2_pval < 0.05
                        else "No significant drift"
                    ),
                }

        return drift_results

    def summarize_drift(self, drift_results: Dict) -> Dict:
        """
        Summarize drift across all features.

        Args:
            drift_results: Output from detect_drift()

        Returns:
            Dictionary with summary statistics
        """
        numeric_drifts = [
            r for r in drift_results.values() if r["type"] == "numeric"
        ]
        categorical_drifts = [
            r for r in drift_results.values() if r["type"] == "categorical"
        ]

        # Count significant numeric drifts
        significant_numeric = sum(
            1 for d in numeric_drifts
            if "significant" in d.get("psi_interpretation", "").lower()
        )

        # Count significant categorical drifts
        significant_categorical = sum(
            1 for d in categorical_drifts
            if "significant" in d.get("chi2_interpretation", "").lower()
        )

        return {
            "total_features_checked": len(drift_results),
            "numeric_features": len(numeric_drifts),
            "categorical_features": len(categorical_drifts),
            "numeric_drifts_detected": significant_numeric,
            "categorical_drifts_detected": significant_categorical,
            "total_drifts_detected": significant_numeric + significant_categorical,
            "drift_percentage": (
                (significant_numeric + significant_categorical) / len(drift_results) * 100
                if drift_results
                else 0
            ),
        }
