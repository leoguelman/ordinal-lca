"""Synthetic data generation for ordinal latent class regression."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import expit, softmax

from ordinal_lca.core import helmert_basis, inverse_softplus
from ordinal_lca.types import ModelParams


@dataclass(frozen=True)
class SimulatedData:
    """Synthetic ordinal LCA data and true generation quantities."""

    Y: np.ndarray
    X: np.ndarray
    latent_classes: np.ndarray
    membership_probabilities: np.ndarray
    item_response_probabilities: np.ndarray
    params: ModelParams
    full_membership_coefficients: np.ndarray
    eta: np.ndarray
    cutpoints: np.ndarray
    feature_names: tuple[str, ...]
    continuous_covariates: np.ndarray
    binary_covariates: np.ndarray
    categorical_covariates: np.ndarray
    missing_mask: np.ndarray
    min_cutpoint_gap: float


def simulate_ordinal_lca(
    *,
    n_samples: int = 200,
    n_items: int = 5,
    n_classes: int = 2,
    n_categories: int = 5,
    n_continuous: int = 2,
    n_binary: int = 0,
    categorical_cardinalities: Sequence[int] = (),
    missing_rate: float = 0.0,
    seed: int = 0,
    separation: float = 1.5,
    covariate_correlation: float = 0.3,
    class_intercepts: Sequence[float] | None = None,
    rare_category: bool = False,
    min_cutpoint_gap: float = 0.05,
    dtype: str | np.dtype = "float64",
) -> SimulatedData:
    """Generate a model-ready synthetic ordinal LCA dataset."""

    if n_samples < 1:
        msg = "n_samples must be at least 1"
        raise ValueError(msg)
    if n_items < 1:
        msg = "n_items must be at least 1"
        raise ValueError(msg)
    if n_classes < 1:
        msg = "n_classes must be at least 1"
        raise ValueError(msg)
    if n_categories < 2:
        msg = "n_categories must be at least 2"
        raise ValueError(msg)
    if not 0 <= missing_rate < 1:
        msg = "missing_rate must be in [0, 1)"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    continuous = _correlated_continuous(
        rng,
        n_samples,
        n_continuous,
        covariate_correlation,
    )
    binary = (
        rng.binomial(1, 0.45, size=(n_samples, n_binary)).astype(float)
        if n_binary
        else np.empty((n_samples, 0))
    )
    categorical_raw, categorical_encoded, categorical_names = _categorical_features(
        rng,
        n_samples,
        categorical_cardinalities,
    )
    X = np.ascontiguousarray(
        np.column_stack((continuous, binary, categorical_encoded)).astype(dtype)
    )
    feature_names = (
        tuple(f"cont_{idx}" for idx in range(n_continuous))
        + tuple(f"binary_{idx}" for idx in range(n_binary))
        + categorical_names
    )

    full_coefficients = _membership_coefficients(
        rng,
        n_features=X.shape[1],
        n_classes=n_classes,
        separation=separation,
        class_intercepts=class_intercepts,
        dtype=dtype,
    )
    H = np.asarray(helmert_basis(n_classes, dtype=dtype))
    A = full_coefficients @ H

    eta = _class_item_effects(n_classes, n_items, separation, dtype)
    D = H.T @ eta
    cutpoints = _ordered_cutpoints(
        n_items,
        n_categories,
        rare_category=rare_category,
        dtype=dtype,
    )
    cutpoint_base, cutpoint_gap_raw = _encode_cutpoints(
        cutpoints,
        min_cutpoint_gap,
        dtype,
    )
    item_probabilities = _item_probabilities(eta, cutpoints)

    logits = np.column_stack((np.ones(n_samples), X)) @ full_coefficients
    membership_probabilities = softmax(logits, axis=1)
    latent_classes = np.array(
        [
            rng.choice(n_classes, p=membership_probabilities[row_idx])
            for row_idx in range(n_samples)
        ],
        dtype=np.int64,
    )
    Y = np.empty((n_samples, n_items), dtype=np.int64)
    for row_idx, class_idx in enumerate(latent_classes):
        for item_idx in range(n_items):
            Y[row_idx, item_idx] = rng.choice(
                n_categories,
                p=item_probabilities[class_idx, item_idx],
            )

    missing_mask = rng.random(size=Y.shape) < missing_rate
    Y_missing = Y.copy()
    Y_missing[missing_mask] = -1

    params = ModelParams(
        A=np.ascontiguousarray(A, dtype=dtype),
        D=np.ascontiguousarray(D, dtype=dtype),
        cutpoint_base=np.ascontiguousarray(cutpoint_base, dtype=dtype),
        cutpoint_gap_raw=np.ascontiguousarray(cutpoint_gap_raw, dtype=dtype),
    )
    return SimulatedData(
        Y=np.ascontiguousarray(Y_missing),
        X=X,
        latent_classes=latent_classes,
        membership_probabilities=np.ascontiguousarray(
            membership_probabilities,
            dtype=dtype,
        ),
        item_response_probabilities=np.ascontiguousarray(
            item_probabilities,
            dtype=dtype,
        ),
        params=params,
        full_membership_coefficients=np.ascontiguousarray(
            full_coefficients,
            dtype=dtype,
        ),
        eta=np.ascontiguousarray(eta, dtype=dtype),
        cutpoints=np.ascontiguousarray(cutpoints, dtype=dtype),
        feature_names=feature_names,
        continuous_covariates=np.ascontiguousarray(continuous, dtype=dtype),
        binary_covariates=np.ascontiguousarray(binary, dtype=dtype),
        categorical_covariates=categorical_raw,
        missing_mask=np.ascontiguousarray(missing_mask),
        min_cutpoint_gap=min_cutpoint_gap,
    )


def _correlated_continuous(
    rng: np.random.Generator,
    n_samples: int,
    n_continuous: int,
    correlation: float,
) -> np.ndarray:
    if n_continuous == 0:
        return np.empty((n_samples, 0))
    if not -1 / max(n_continuous - 1, 1) < correlation < 1:
        msg = "covariate_correlation must define a positive-definite equicorrelation"
        raise ValueError(msg)
    covariance = np.full((n_continuous, n_continuous), correlation)
    np.fill_diagonal(covariance, 1.0)
    return rng.multivariate_normal(
        mean=np.zeros(n_continuous),
        cov=covariance,
        size=n_samples,
    )


def _categorical_features(
    rng: np.random.Generator,
    n_samples: int,
    cardinalities: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    raw_columns = []
    encoded_columns = []
    names = []
    for cat_idx, cardinality in enumerate(cardinalities):
        if cardinality < 2:
            msg = "categorical cardinalities must be at least 2"
            raise ValueError(msg)
        raw = rng.integers(0, cardinality, size=n_samples)
        raw_columns.append(raw)
        for level in range(1, cardinality):
            encoded_columns.append((raw == level).astype(float))
            names.append(f"cat_{cat_idx}_{level}")
    raw_matrix = (
        np.column_stack(raw_columns).astype(np.int64)
        if raw_columns
        else np.empty((n_samples, 0), dtype=np.int64)
    )
    encoded_matrix = (
        np.column_stack(encoded_columns).astype(float)
        if encoded_columns
        else np.empty((n_samples, 0))
    )
    return raw_matrix, encoded_matrix, tuple(names)


def _membership_coefficients(
    rng: np.random.Generator,
    *,
    n_features: int,
    n_classes: int,
    separation: float,
    class_intercepts: Sequence[float] | None,
    dtype: np.dtype,
) -> np.ndarray:
    coefficients = rng.normal(0.0, 0.25, size=(n_features + 1, n_classes))
    if class_intercepts is None:
        intercept = np.linspace(-0.5, 0.5, n_classes) * separation
    else:
        intercept = np.asarray(class_intercepts, dtype=dtype)
        if intercept.shape != (n_classes,):
            msg = "class_intercepts must have shape (n_classes,)"
            raise ValueError(msg)
    coefficients[0, :] = intercept
    if n_features:
        trend = np.linspace(-0.4, 0.4, n_classes)
        coefficients[1, :] += separation * trend
    coefficients -= coefficients.mean(axis=1, keepdims=True)
    return np.ascontiguousarray(coefficients, dtype=dtype)


def _class_item_effects(
    n_classes: int,
    n_items: int,
    separation: float,
    dtype: np.dtype,
) -> np.ndarray:
    class_scores = np.linspace(-1.0, 1.0, n_classes)
    item_loadings = np.linspace(0.85, 1.15, n_items)
    eta = separation * class_scores[:, None] * item_loadings[None, :]
    eta -= eta.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(eta, dtype=dtype)


def _ordered_cutpoints(
    n_items: int,
    n_categories: int,
    *,
    rare_category: bool,
    dtype: np.dtype,
) -> np.ndarray:
    if rare_category and n_categories >= 3:
        base = np.linspace(-3.25, 1.75, n_categories - 1)
    else:
        base = np.linspace(-1.75, 1.75, n_categories - 1)
    item_offsets = np.linspace(-0.2, 0.2, n_items)
    return np.ascontiguousarray(base[None, :] + item_offsets[:, None], dtype=dtype)


def _encode_cutpoints(
    cutpoints: np.ndarray,
    min_gap: float,
    dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    base = cutpoints[:, 0].astype(dtype, copy=False)
    if cutpoints.shape[1] == 1:
        return base, np.empty((cutpoints.shape[0], 0), dtype=dtype)
    gaps = np.diff(cutpoints, axis=1)
    if np.any(gaps <= min_gap):
        msg = "cutpoints must be separated by more than min_cutpoint_gap"
        raise ValueError(msg)
    gap_raw = inverse_softplus(gaps - min_gap).astype(dtype, copy=False)
    return base, np.ascontiguousarray(gap_raw, dtype=dtype)


def _item_probabilities(eta: np.ndarray, cutpoints: np.ndarray) -> np.ndarray:
    n_classes, n_items = eta.shape
    n_categories = cutpoints.shape[1] + 1
    probs = np.empty((n_classes, n_items, n_categories), dtype=eta.dtype)
    for class_idx in range(n_classes):
        for item_idx in range(n_items):
            cdf = expit(cutpoints[item_idx] - eta[class_idx, item_idx])
            probs[class_idx, item_idx, 0] = cdf[0]
            if n_categories > 2:
                probs[class_idx, item_idx, 1:-1] = cdf[1:] - cdf[:-1]
            probs[class_idx, item_idx, -1] = 1.0 - cdf[-1]
    return probs
