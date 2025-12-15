"""Data validation utilities for quality checks and schema enforcement."""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Set


class SchemaValidator:
    """Validate data against expected schema and data types."""

    def __init__(self, expected_dtypes: Dict[str, str]):
        """
        Initialize schema validator.

        Args:
            expected_dtypes: Dictionary mapping column names to expected dtype strings
        """
        self.expected_dtypes = expected_dtypes

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate dataframe against schema.

        Args:
            df: DataFrame to validate

        Returns:
            Tuple of (is_valid, error_messages)
        """
        errors = []

        # Check column presence
        missing_cols = set(self.expected_dtypes.keys()) - set(df.columns)
        if missing_cols:
            errors.append(f"Missing columns: {missing_cols}")

        # Check column order and dtypes
        for col, expected_dtype in self.expected_dtypes.items():
            if col in df.columns:
                actual_dtype = str(df[col].dtype)
                if expected_dtype not in actual_dtype:
                    errors.append(
                        f"Column '{col}' has dtype {actual_dtype}, "
                        f"expected {expected_dtype}"
                    )

        return len(errors) == 0, errors


class MissingValueAnalyzer:
    """Analyze missing value patterns and distributions."""

    @staticmethod
    def get_missing_summary(df: pd.DataFrame) -> Dict:
        """
        Get summary statistics for missing values.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary with missing value statistics
        """
        missing_counts = df.isnull().sum()
        missing_pct = (df.isnull().sum() / len(df)) * 100

        return {
            "columns_with_missing": missing_counts[missing_counts > 0].to_dict(),
            "missing_percentages": missing_pct[missing_pct > 0].to_dict(),
            "total_missing_values": df.isnull().sum().sum(),
            "total_rows": len(df),
        }

    @staticmethod
    def check_missing_threshold(
        df: pd.DataFrame, threshold: float = 0.5
    ) -> Tuple[bool, List[str]]:
        """
        Check if missing values exceed threshold.

        Args:
            df: DataFrame to check
            threshold: Maximum allowed missing percentage (0-1)

        Returns:
            Tuple of (is_valid, list_of_problematic_columns)
        """
        missing_pct = (df.isnull().sum() / len(df))
        problematic = missing_pct[missing_pct > threshold].index.tolist()
        return len(problematic) == 0, problematic


class StatisticalSanityChecker:
    """Perform basic statistical sanity checks on numeric features."""

    @staticmethod
    def check_numeric_ranges(
        df: pd.DataFrame, numeric_cols: List[str]
    ) -> Dict[str, Dict]:
        """
        Get basic statistics for numeric columns.

        Args:
            df: DataFrame to analyze
            numeric_cols: List of numeric column names

        Returns:
            Dictionary with statistics per column
        """
        stats = {}
        for col in numeric_cols:
            if col in df.columns:
                stats[col] = {
                    "min": df[col].min(),
                    "max": df[col].max(),
                    "mean": df[col].mean(),
                    "std": df[col].std(),
                    "median": df[col].median(),
                }
        return stats

    @staticmethod
    def detect_outliers_iqr(
        df: pd.DataFrame, col: str, multiplier: float = 1.5
    ) -> np.ndarray:
        """
        Detect outliers using Interquartile Range method.

        Args:
            df: DataFrame
            col: Column name
            multiplier: IQR multiplier (default 1.5)

        Returns:
            Boolean array indicating outliers
        """
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        return (df[col] < lower_bound) | (df[col] > upper_bound)

    @staticmethod
    def check_negative_values(
        df: pd.DataFrame, numeric_cols: List[str]
    ) -> Dict[str, int]:
        """
        Check for unexpected negative values in numeric features.

        Args:
            df: DataFrame
            numeric_cols: List of numeric column names

        Returns:
            Dictionary with negative value counts per column
        """
        negatives = {}
        for col in numeric_cols:
            if col in df.columns:
                neg_count = (df[col] < 0).sum()
                if neg_count > 0:
                    negatives[col] = neg_count
        return negatives
