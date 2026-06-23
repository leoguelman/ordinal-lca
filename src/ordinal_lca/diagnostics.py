"""Diagnostic summaries for fitted ordinal LCA models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ordinal_lca.types import FitResult


@dataclass(frozen=True)
class LabelledArray:
    """Numerical array with class, item, and optional category labels."""

    values: np.ndarray
    class_labels: tuple[str, ...]
    item_labels: tuple[str, ...] = ()
    category_labels: tuple[str, ...] = ()

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape

    def to_dataframe(self) -> pd.DataFrame:
        """Return a labelled pandas representation."""

        if self.values.ndim == 2:
            return pd.DataFrame(
                self.values,
                index=pd.Index(self.class_labels, name="class"),
                columns=pd.Index(self.item_labels, name="item"),
            )
        if self.values.ndim == 3:
            frames = []
            index = []
            for class_idx, class_label in enumerate(self.class_labels):
                for item_idx, item_label in enumerate(self.item_labels):
                    frames.append(self.values[class_idx, item_idx, :])
                    index.append((class_label, item_label))
            return pd.DataFrame(
                np.vstack(frames),
                index=pd.MultiIndex.from_tuples(index, names=("class", "item")),
                columns=pd.Index(self.category_labels, name="category"),
            )
        msg = "Only two- and three-dimensional labelled arrays can be converted"
        raise ValueError(msg)


@dataclass(frozen=True)
class DiagnosticsResult:
    """Diagnostic summary for a fitted model and dataset."""

    class_proportions: np.ndarray
    minimum_effective_class_size: float
    average_maximum_posterior_probability: float
    normalized_classification_entropy: float
    item_profiles: LabelledArray
    item_response_probabilities: LabelledArray
    restart_table: pd.DataFrame
    converged: bool
    convergence_information: dict[str, object]
    gradient_norm: float
    raw_log_likelihood: float
    warnings: tuple[str, ...]


def normalized_entropy(class_probabilities: np.ndarray) -> float:
    """Return normalized entropy for posterior class probabilities."""

    if class_probabilities.ndim != 2:
        msg = "class_probabilities must have shape (N, K)"
        raise ValueError(msg)
    n_classes = class_probabilities.shape[1]
    if n_classes == 1:
        return 0.0
    clipped = np.clip(class_probabilities, 1e-300, 1.0)
    entropy = -np.sum(clipped * np.log(clipped), axis=1).mean()
    return float(entropy / np.log(n_classes))


def validate_fit_result(result: FitResult) -> None:
    """Validate internal consistency of a fit result."""

    result.params.validate(result.dimensions)
    if result.config.n_classes != result.dimensions.n_classes:
        msg = "result config and dimensions disagree on n_classes"
        raise ValueError(msg)
    if result.config.n_categories != result.dimensions.n_categories:
        msg = "result config and dimensions disagree on n_categories"
        raise ValueError(msg)
