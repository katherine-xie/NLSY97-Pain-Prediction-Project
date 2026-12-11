"""Evaluation helpers that preserve task-specific meaning."""

from dsm_project.evaluation.comparison import comparison_table
from dsm_project.evaluation.regression import evaluate_regression

__all__ = ["comparison_table", "evaluate_regression"]