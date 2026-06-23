"""Initialization helpers for ordinal latent class regression."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from ordinal_lca.core import (
    decode_cutpoints,
    helmert_basis as _jax_helmert_basis,
    inverse_softplus,
)
from ordinal_lca.preprocessing import PreparedData
from ordinal_lca.types import FitConfig, ModelDimensions, ModelParams

_KMEANS_RETRIES = 25
_ETA_SCALE = 1.25
_MAX_ABS_ETA = 1.0
_JITTER_SCALE = 0.05


def helmert_basis(n_classes: int, dtype: str | np.dtype[Any] = "float64") -> np.ndarray:
    """Return a K x (K - 1) orthonormal Helmert basis."""

    return np.asarray(_jax_helmert_basis(n_classes, dtype=dtype))


def make_initial_params(
    data: PreparedData | tuple[Any, Any],
    config: FitConfig,
    seed: int | None,
) -> ModelParams:
    """Create deterministic data-driven initial parameters."""

    Y, X = _extract_arrays(data, config.dtype)
    _validate_observed_arrays(Y, X, config)
    cutpoint_base, cutpoint_gap_raw = _empirical_cutpoint_params(Y, config)

    n_samples, n_items = Y.shape
    n_covariates = X.shape[1]
    n_contrasts = config.n_classes - 1
    dtype = config.dtype

    if config.n_classes == 1:
        return ModelParams(
            A=np.empty((n_covariates + 1, 0), dtype=dtype),
            D=np.empty((0, n_items), dtype=dtype),
            cutpoint_base=cutpoint_base,
            cutpoint_gap_raw=cutpoint_gap_raw,
        )

    labels = _initial_cluster_labels(Y, config.n_classes, config.n_categories, seed)
    cluster_counts = np.bincount(labels, minlength=config.n_classes).astype(dtype)
    H = helmert_basis(config.n_classes, dtype=dtype)
    eta = _initial_eta_from_labels(Y, labels, config)
    D = (H.T @ eta).astype(dtype, copy=False)

    proportions = (cluster_counts + 0.5) / (n_samples + 0.5 * config.n_classes)
    intercept_logits = np.log(proportions)
    intercept_logits -= np.mean(intercept_logits)
    A = np.zeros((n_covariates + 1, n_contrasts), dtype=dtype)
    A[0, :] = intercept_logits @ H

    params = ModelParams(
        A=A,
        D=D,
        cutpoint_base=cutpoint_base,
        cutpoint_gap_raw=cutpoint_gap_raw,
    )
    params.validate(_dimensions_from_arrays(Y, X, config))
    return params


def make_restart_initializations(
    data: PreparedData | tuple[Any, Any],
    config: FitConfig,
) -> tuple[ModelParams, ...]:
    """Create restart initializations, with data-driven first restart."""

    base_seed = 0 if config.random_seed is None else config.random_seed
    first = make_initial_params(data, config, base_seed)
    if config.n_restarts == 1:
        return (first,)

    restarts = [first]
    for restart_idx in range(1, config.n_restarts):
        jitter_seed = base_seed + restart_idx
        rng = np.random.default_rng(jitter_seed)
        restarts.append(_jitter_params(first, config, rng))
    return tuple(restarts)


def initialize_params(
    dimensions: ModelDimensions,
    config: FitConfig,
    rng: np.random.Generator | None = None,
) -> ModelParams:
    """Create a deterministic-shape fallback parameter initialization."""

    if dimensions.n_classes != config.n_classes:
        msg = "dimensions.n_classes must match config.n_classes"
        raise ValueError(msg)
    if dimensions.n_categories != config.n_categories:
        msg = "dimensions.n_categories must match config.n_categories"
        raise ValueError(msg)

    generator = rng or np.random.default_rng(config.random_seed)
    dtype = config.dtype
    n_contrasts = dimensions.n_class_contrasts
    A = generator.normal(
        loc=0.0,
        scale=0.01,
        size=(dimensions.n_membership_features, n_contrasts),
    ).astype(dtype)
    D = generator.normal(
        loc=0.0,
        scale=0.01,
        size=(n_contrasts, dimensions.n_items),
    ).astype(dtype)
    cutpoint_base = np.zeros(dimensions.n_items, dtype=dtype)
    n_gaps = max(dimensions.n_categories - 2, 0)
    target_gap = max(1.0 - config.min_cutpoint_gap, np.finfo(dtype).eps)
    raw_gap = inverse_softplus(target_gap)
    cutpoint_gap_raw = np.full((dimensions.n_items, n_gaps), raw_gap, dtype=dtype)
    params = ModelParams(
        A=A,
        D=D,
        cutpoint_base=cutpoint_base,
        cutpoint_gap_raw=cutpoint_gap_raw,
    )
    params.validate(dimensions)
    return params


def _extract_arrays(
    data: PreparedData | tuple[Any, Any],
    dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(data, PreparedData):
        Y = data.Y
        X = data.X
    else:
        if len(data) != 2:
            msg = "data tuple must contain (Y, X)"
            raise ValueError(msg)
        Y, X = data

    Y_array = np.asarray(Y, dtype=np.int64)
    X_array = np.asarray(X, dtype=dtype)
    if X_array.ndim == 1:
        X_array = X_array.reshape(-1, 1)
    return (
        np.ascontiguousarray(Y_array, dtype=np.int64),
        np.ascontiguousarray(X_array, dtype=dtype),
    )


def _validate_observed_arrays(Y: np.ndarray, X: np.ndarray, config: FitConfig) -> None:
    if Y.ndim != 2:
        msg = "Y must have shape (N, J)"
        raise ValueError(msg)
    if X.ndim != 2:
        msg = "X must have shape (N, P)"
        raise ValueError(msg)
    if Y.shape[0] != X.shape[0]:
        msg = "Y and X must have the same number of rows"
        raise ValueError(msg)
    if Y.shape[0] < 1 or Y.shape[1] < 1:
        msg = "Y must contain at least one respondent and one item"
        raise ValueError(msg)
    invalid = (Y < -1) | (Y >= config.n_categories)
    if np.any(invalid):
        msg = "Y values must be -1 or 0,...,n_categories-1"
        raise ValueError(msg)
    if config.n_classes > 1 and Y.shape[0] < config.n_classes:
        msg = "KMeans initialization requires at least as many rows as classes"
        raise ValueError(msg)
    if not np.all(np.isfinite(X)):
        msg = "X must contain only finite values"
        raise ValueError(msg)


def _dimensions_from_arrays(
    Y: np.ndarray,
    X: np.ndarray,
    config: FitConfig,
) -> ModelDimensions:
    return ModelDimensions(
        n_samples=Y.shape[0],
        n_items=Y.shape[1],
        n_covariates=X.shape[1],
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )


def _empirical_cutpoint_params(
    Y: np.ndarray,
    config: FitConfig,
) -> tuple[np.ndarray, np.ndarray]:
    dtype = config.dtype
    n_items = Y.shape[1]
    n_categories = config.n_categories
    cutpoints = np.empty((n_items, n_categories - 1), dtype=dtype)
    eps = np.finfo(dtype).eps

    for item_idx in range(n_items):
        observed = Y[:, item_idx]
        observed = observed[observed >= 0]
        counts = np.bincount(observed, minlength=n_categories).astype(dtype)
        counts += 0.5
        probabilities = counts / np.sum(counts)
        cumulative = np.cumsum(probabilities)[:-1]
        cumulative = np.clip(cumulative, eps, 1.0 - eps)
        cutpoints[item_idx, :] = _logit(cumulative)

    return _encode_cutpoint_params(cutpoints, config)


def _encode_cutpoint_params(
    cutpoints: np.ndarray,
    config: FitConfig,
) -> tuple[np.ndarray, np.ndarray]:
    dtype = config.dtype
    cutpoint_base = np.ascontiguousarray(cutpoints[:, 0], dtype=dtype)
    if cutpoints.shape[1] == 1:
        return cutpoint_base, np.empty((cutpoints.shape[0], 0), dtype=dtype)

    empirical_gaps = np.diff(cutpoints, axis=1)
    min_gap = np.asarray(config.min_cutpoint_gap, dtype=dtype)
    positive_margin = np.sqrt(np.finfo(dtype).eps)
    decoded_gaps = np.maximum(empirical_gaps, min_gap + positive_margin)
    softplus_target = decoded_gaps - min_gap
    gap_raw = inverse_softplus(softplus_target).astype(dtype, copy=False)
    return cutpoint_base, np.ascontiguousarray(gap_raw, dtype=dtype)


def _logit(probabilities: np.ndarray) -> np.ndarray:
    return np.log(probabilities) - np.log1p(-probabilities)


def _initial_cluster_labels(
    Y: np.ndarray,
    n_classes: int,
    n_categories: int,
    seed: int | None,
) -> np.ndarray:
    imputed = _median_impute_and_scale_y(Y, n_categories)
    min_cluster_size = _minimum_cluster_size(Y.shape[0], n_classes)
    best_labels: np.ndarray | None = None
    best_min_count = -1
    base_seed = 0 if seed is None else seed

    for attempt in range(_KMEANS_RETRIES):
        random_state = base_seed + attempt
        kmeans = MiniBatchKMeans(
            n_clusters=n_classes,
            random_state=random_state,
            n_init=5,
            batch_size=max(32, min(1024, Y.shape[0])),
            reassignment_ratio=0.01,
        )
        labels = kmeans.fit_predict(imputed)
        counts = np.bincount(labels, minlength=n_classes)
        min_count = int(np.min(counts))
        if min_count > best_min_count:
            best_labels = labels
            best_min_count = min_count
        if np.all(counts >= min_cluster_size):
            return labels.astype(np.int64, copy=False)

    if best_labels is not None and best_min_count > 0:
        return best_labels.astype(np.int64, copy=False)
    return _balanced_score_labels(imputed, n_classes)


def _median_impute_and_scale_y(Y: np.ndarray, n_categories: int) -> np.ndarray:
    imputed = Y.astype(np.float64, copy=True)
    midpoint = 0.5 * (n_categories - 1)
    for item_idx in range(Y.shape[1]):
        observed = Y[:, item_idx] >= 0
        fill_value = np.median(Y[observed, item_idx]) if np.any(observed) else midpoint
        imputed[~observed, item_idx] = fill_value
    scale = max(n_categories - 1, 1)
    return np.ascontiguousarray(imputed / scale, dtype=np.float64)


def _minimum_cluster_size(n_samples: int, n_classes: int) -> int:
    if n_samples < 10 * n_classes:
        return 1
    return max(2, int(np.ceil(0.01 * n_samples)))


def _balanced_score_labels(imputed_y: np.ndarray, n_classes: int) -> np.ndarray:
    scores = np.mean(imputed_y, axis=1)
    order = np.argsort(scores, kind="mergesort")
    labels = np.empty(imputed_y.shape[0], dtype=np.int64)
    for label, indices in enumerate(np.array_split(order, n_classes)):
        labels[indices] = label
    return labels


def _initial_eta_from_labels(
    Y: np.ndarray,
    labels: np.ndarray,
    config: FitConfig,
) -> np.ndarray:
    dtype = config.dtype
    n_classes = config.n_classes
    n_items = Y.shape[1]
    midpoint = 0.5 * (config.n_categories - 1)
    item_means = np.empty(n_items, dtype=dtype)
    for item_idx in range(n_items):
        observed = Y[:, item_idx] >= 0
        item_means[item_idx] = (
            np.mean(Y[observed, item_idx]) if np.any(observed) else midpoint
        )

    cluster_means = np.empty((n_classes, n_items), dtype=dtype)
    for class_idx in range(n_classes):
        in_cluster = labels == class_idx
        for item_idx in range(n_items):
            observed = in_cluster & (Y[:, item_idx] >= 0)
            cluster_means[class_idx, item_idx] = (
                np.mean(Y[observed, item_idx])
                if np.any(observed)
                else item_means[item_idx]
            )

    scale = max(config.n_categories - 1, 1)
    eta = _ETA_SCALE * (cluster_means - item_means[None, :]) / scale
    eta -= np.mean(eta, axis=0, keepdims=True)
    eta = np.clip(eta, -_MAX_ABS_ETA, _MAX_ABS_ETA)
    eta -= np.mean(eta, axis=0, keepdims=True)
    return np.ascontiguousarray(eta, dtype=dtype)


def _jitter_params(
    params: ModelParams,
    config: FitConfig,
    rng: np.random.Generator,
) -> ModelParams:
    dtype = config.dtype
    A = np.asarray(params.A, dtype=dtype).copy()
    D = np.asarray(params.D, dtype=dtype).copy()
    cutpoint_base = np.asarray(params.cutpoint_base, dtype=dtype).copy()
    cutpoint_gap_raw = np.asarray(params.cutpoint_gap_raw, dtype=dtype).copy()

    if A.shape[0] > 1 and A.shape[1] > 0:
        A[1:, :] += rng.normal(0.0, _JITTER_SCALE, size=A[1:, :].shape).astype(dtype)
    if D.size:
        D += rng.normal(0.0, _JITTER_SCALE, size=D.shape).astype(dtype)
    if cutpoint_base.size:
        cutpoint_base += rng.normal(
            0.0, _JITTER_SCALE, size=cutpoint_base.shape
        ).astype(dtype)
    if cutpoint_gap_raw.size:
        cutpoint_gap_raw += rng.normal(
            0.0,
            _JITTER_SCALE,
            size=cutpoint_gap_raw.shape,
        ).astype(dtype)

    jittered = ModelParams(
        A=np.ascontiguousarray(A, dtype=dtype),
        D=np.ascontiguousarray(D, dtype=dtype),
        cutpoint_base=np.ascontiguousarray(cutpoint_base, dtype=dtype),
        cutpoint_gap_raw=np.ascontiguousarray(cutpoint_gap_raw, dtype=dtype),
    )
    decoded = np.asarray(
        decode_cutpoints(
            jittered.cutpoint_base,
            jittered.cutpoint_gap_raw,
            config.min_cutpoint_gap,
        )
    )
    if decoded.shape[1] > 1 and not np.all(np.diff(decoded, axis=1) > 0):
        msg = "Jittered cutpoint initialization is not strictly ordered"
        raise RuntimeError(msg)
    return jittered
