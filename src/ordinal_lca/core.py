"""JAX numerical core for ordinal latent class regression."""

from __future__ import annotations

from typing import Any

from jax import config as jax_config

jax_config.update("jax_enable_x64", True)

import jax
import jax.numpy as jnp
import numpy as np
from jax import core as jax_core
from jax.nn import log_sigmoid, log_softmax, softplus
from jax.scipy.special import logsumexp

from ordinal_lca.preprocessing import add_intercept
from ordinal_lca.types import FitConfig, IntArray, ModelDimensions, ModelParams

DEFAULT_MIN_CUTPOINT_GAP = 1e-3


def _as_dtype(dtype: str | np.dtype[Any] | None) -> np.dtype[Any]:
    return np.dtype("float64" if dtype is None else dtype)


def _param_dtype(params: ModelParams) -> np.dtype[Any]:
    return np.dtype(
        jnp.result_type(
            params.A,
            params.D,
            params.cutpoint_base,
            params.cutpoint_gap_raw,
            jnp.float32,
        )
    )


def _contains_tracer(value: Any) -> bool:
    return any(
        isinstance(leaf, jax_core.Tracer) for leaf in jax.tree_util.tree_leaves(value)
    )


def _verify_zero_sum(value: jnp.ndarray, axis: int, name: str) -> None:
    if _contains_tracer(value):
        return
    sums = np.asarray(jax.device_get(jnp.sum(value, axis=axis)))
    if not np.allclose(sums, 0.0, atol=1e-6, rtol=1e-6):
        msg = f"{name} must sum approximately to zero across classes"
        raise ValueError(msg)


def softplus_np(x: np.ndarray | float) -> np.ndarray | float:
    """NumPy softplus for non-JAX initialization code."""

    return np.logaddexp(0.0, x)


def inverse_softplus(y: np.ndarray | float) -> np.ndarray | float:
    """Inverse of softplus for positive non-JAX inputs."""

    values = np.asarray(y)
    if np.any(values <= 0):
        msg = "inverse_softplus input must be positive"
        raise ValueError(msg)
    result = values + np.log(-np.expm1(-values))
    if np.isscalar(y):
        return float(result)
    return result


def log1mexp(x: jnp.ndarray) -> jnp.ndarray:
    """Compute ``log(1 - exp(x))`` stably for ``x <= 0``."""

    x = jnp.asarray(x)
    tiny = jnp.asarray(jnp.finfo(x.dtype).tiny, dtype=x.dtype)
    x = jnp.minimum(x, -tiny)
    cutoff = -jnp.log(jnp.asarray(2.0, dtype=x.dtype))
    return jnp.where(x < cutoff, jnp.log1p(-jnp.exp(x)), jnp.log(-jnp.expm1(x)))


def helmert_basis(
    n_classes: int,
    dtype: str | np.dtype[Any] | None = "float64",
) -> jnp.ndarray:
    """Return a K x (K - 1) orthonormal zero-sum Helmert basis."""

    if n_classes < 1:
        msg = "n_classes must be at least 1"
        raise ValueError(msg)
    jax_dtype = _as_dtype(dtype)
    if n_classes == 1:
        return jnp.empty((1, 0), dtype=jax_dtype)

    rows = jnp.arange(n_classes, dtype=jnp.int32)[:, None]
    cols_int = jnp.arange(n_classes - 1, dtype=jnp.int32)[None, :]
    cols = cols_int.astype(jax_dtype)
    denominator = jnp.sqrt((cols + 1.0) * (cols + 2.0))
    leading_value = 1.0 / denominator
    pivot_value = -(cols + 1.0) / denominator
    basis = jnp.where(rows <= cols_int, leading_value, 0.0)
    basis = jnp.where(rows == cols_int + 1, pivot_value, basis)
    return basis.astype(jax_dtype)


def decode_cutpoints(
    base: jnp.ndarray,
    gap_raw: jnp.ndarray,
    min_gap: float,
) -> jnp.ndarray:
    """Decode item cutpoints with shape J x (C - 1)."""

    base = jnp.asarray(base)
    gap_raw = jnp.asarray(gap_raw, dtype=base.dtype)
    if gap_raw.shape[1] == 0:
        return base[:, None]

    gaps = softplus(gap_raw) + jnp.asarray(min_gap, dtype=base.dtype)
    cumulative = jnp.cumsum(gaps, axis=1)
    return jnp.concatenate((base[:, None], base[:, None] + cumulative), axis=1)


def decode_item_effects(D: jnp.ndarray, H: jnp.ndarray) -> jnp.ndarray:
    """Decode zero-sum class/item locations ``eta = H @ D``."""

    H = jnp.asarray(H)
    D = jnp.asarray(D, dtype=H.dtype)
    eta = H @ D
    _verify_zero_sum(eta, axis=0, name="eta")
    return eta


def decode_membership_coefficients(A: jnp.ndarray, H: jnp.ndarray) -> jnp.ndarray:
    """Decode full zero-sum membership coefficients with shape (P + 1) x K."""

    H = jnp.asarray(H)
    A = jnp.asarray(A, dtype=H.dtype)
    coefficients = A @ H.T
    _verify_zero_sum(coefficients, axis=1, name="membership coefficients")
    return coefficients


def ordered_log_probabilities(
    eta: jnp.ndarray,
    cutpoints: jnp.ndarray,
) -> jnp.ndarray:
    """Return K x J x C ordered-logistic log probabilities."""

    dtype = jnp.result_type(eta, cutpoints, jnp.float32)
    eta = jnp.asarray(eta, dtype=dtype)
    cutpoints = jnp.asarray(cutpoints, dtype=dtype)
    if cutpoints.shape[0] != eta.shape[1]:
        msg = "cutpoints must have one row per item"
        raise ValueError(msg)

    shifted_cutpoints = cutpoints[None, :, :] - eta[:, :, None]
    first = log_sigmoid(shifted_cutpoints[:, :, 0])
    last = log_sigmoid(-shifted_cutpoints[:, :, -1])
    if cutpoints.shape[1] == 1:
        return jnp.stack((first, last), axis=-1)

    upper_log_cdf = log_sigmoid(shifted_cutpoints[:, :, 1:])
    lower_log_cdf = log_sigmoid(shifted_cutpoints[:, :, :-1])
    middle = upper_log_cdf + log1mexp(lower_log_cdf - upper_log_cdf)
    return jnp.concatenate((first[:, :, None], middle, last[:, :, None]), axis=-1)


def _decoded_measurement(
    params: ModelParams,
    min_cutpoint_gap: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    dtype = _param_dtype(params)
    H = helmert_basis(params.D.shape[0] + 1, dtype=dtype)
    eta = decode_item_effects(jnp.asarray(params.D, dtype=dtype), H)
    cutpoints = decode_cutpoints(
        jnp.asarray(params.cutpoint_base, dtype=dtype),
        jnp.asarray(params.cutpoint_gap_raw, dtype=dtype),
        min_cutpoint_gap,
    )
    return eta, cutpoints


def response_log_likelihood_by_class(
    params: ModelParams,
    Y: IntArray,
    *,
    min_cutpoint_gap: float = DEFAULT_MIN_CUTPOINT_GAP,
) -> jnp.ndarray:
    """Return item response log likelihoods by respondent and class, N x K."""

    Y = jnp.asarray(Y, dtype=jnp.int32)
    eta, cutpoints = _decoded_measurement(params, min_cutpoint_gap)
    log_probs = ordered_log_probabilities(eta, cutpoints)
    row_ll = jnp.zeros((Y.shape[0], eta.shape[0]), dtype=log_probs.dtype)

    for item_idx in range(Y.shape[1]):
        y_item = Y[:, item_idx]
        observed = y_item >= 0
        safe_category = jnp.where(observed, y_item, 0)
        item_log_probs = log_probs[:, item_idx, :]
        gathered = jnp.take(item_log_probs, safe_category, axis=1).T
        row_ll = row_ll + jnp.where(observed[:, None], gathered, 0.0)

    return row_ll


def membership_log_probabilities(params: ModelParams, X: jnp.ndarray) -> jnp.ndarray:
    """Return N x K class-membership log probabilities."""

    dtype = _param_dtype(params)
    X = jnp.asarray(X, dtype=dtype)
    H = helmert_basis(params.A.shape[1] + 1, dtype=dtype)
    coefficients = decode_membership_coefficients(jnp.asarray(params.A, dtype=dtype), H)
    X_aug = jnp.concatenate((jnp.ones((X.shape[0], 1), dtype=dtype), X), axis=1)
    logits = X_aug @ coefficients
    return log_softmax(logits, axis=1)


def marginal_log_likelihood_per_row(
    params: ModelParams,
    Y: IntArray,
    X: jnp.ndarray,
    *,
    min_cutpoint_gap: float = DEFAULT_MIN_CUTPOINT_GAP,
) -> jnp.ndarray:
    """Return respondent-level marginal log likelihoods."""

    response_ll = response_log_likelihood_by_class(
        params,
        Y,
        min_cutpoint_gap=min_cutpoint_gap,
    )
    log_membership = membership_log_probabilities(params, X)
    return logsumexp(log_membership + response_ll, axis=1)


def posterior_responsibilities(
    params: ModelParams,
    Y: IntArray,
    X: jnp.ndarray,
    *,
    min_cutpoint_gap: float = DEFAULT_MIN_CUTPOINT_GAP,
) -> jnp.ndarray:
    """Return N x K posterior class probabilities."""

    response_ll = response_log_likelihood_by_class(
        params,
        Y,
        min_cutpoint_gap=min_cutpoint_gap,
    )
    log_membership = membership_log_probabilities(params, X)
    joint = log_membership + response_ll
    return jnp.exp(joint - logsumexp(joint, axis=1, keepdims=True))


def total_log_likelihood(
    params: ModelParams,
    Y: IntArray,
    X: jnp.ndarray,
    config: FitConfig,
) -> jnp.ndarray:
    """Return the unpenalized total marginal log likelihood."""

    return jnp.sum(
        marginal_log_likelihood_per_row(
            params,
            Y,
            X,
            min_cutpoint_gap=config.min_cutpoint_gap,
        )
    )


def l2_penalty(params: ModelParams, config: FitConfig) -> jnp.ndarray:
    """Return the configured L2 penalty, excluding membership intercepts."""

    dtype = _param_dtype(params)
    A = jnp.asarray(params.A, dtype=dtype)
    D = jnp.asarray(params.D, dtype=dtype)
    membership = A[1:, :]
    return jnp.asarray(config.l2_membership, dtype=dtype) * jnp.sum(
        membership * membership
    ) + jnp.asarray(config.l2_measurement, dtype=dtype) * jnp.sum(D * D)


def penalized_objective(
    params: ModelParams,
    Y: IntArray,
    X: jnp.ndarray,
    config: FitConfig,
) -> jnp.ndarray:
    """Return mean negative log likelihood plus configured L2 penalties."""

    row_ll = marginal_log_likelihood_per_row(
        params,
        Y,
        X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )
    return -jnp.mean(row_ll) + l2_penalty(params, config)


def objective_and_total_log_likelihood(
    params: ModelParams,
    Y: IntArray,
    X: jnp.ndarray,
    config: FitConfig,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``(penalized_objective, unpenalized_total_log_likelihood)``."""

    row_ll = marginal_log_likelihood_per_row(
        params,
        Y,
        X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )
    objective = -jnp.mean(row_ll) + l2_penalty(params, config)
    return objective, jnp.sum(row_ll)


# Backward-compatible public utility names from docs/model_spec.md.
def softplus(x: jnp.ndarray | float) -> jnp.ndarray:
    """JAX softplus."""

    return jax.nn.softplus(x)


def cutpoints_from_params(
    params: ModelParams,
    min_cutpoint_gap: float,
) -> jnp.ndarray:
    """Construct ordered item cutpoints with shape J x (C - 1)."""

    return decode_cutpoints(
        params.cutpoint_base,
        params.cutpoint_gap_raw,
        min_cutpoint_gap,
    )


def membership_logits(
    X: jnp.ndarray,
    params: ModelParams,
    n_classes: int,
    dtype: str | np.dtype[Any] = "float64",
) -> jnp.ndarray:
    """Compute class membership logits with shape N x K."""

    H = helmert_basis(n_classes, dtype=dtype)
    coefficients = decode_membership_coefficients(params.A, H)
    X_aug = add_intercept(np.asarray(X, dtype=np.dtype(dtype)))
    return jnp.asarray(X_aug, dtype=np.dtype(dtype)) @ coefficients


def class_locations(
    params: ModelParams,
    n_classes: int,
    dtype: str | np.dtype[Any] = "float64",
) -> jnp.ndarray:
    """Compute class/item locations eta with shape K x J."""

    H = helmert_basis(n_classes, dtype=dtype)
    return decode_item_effects(params.D, H)


def ordered_logistic_log_probs(
    eta: jnp.ndarray,
    cutpoints: jnp.ndarray,
) -> jnp.ndarray:
    """Return class/item/category log probabilities with shape K x J x C."""

    return ordered_log_probabilities(eta, cutpoints)


def respondent_log_likelihood(
    Y: IntArray,
    X: jnp.ndarray,
    params: ModelParams,
    config: FitConfig,
) -> jnp.ndarray:
    """Compute each respondent's marginalized log likelihood."""

    dimensions = ModelDimensions(
        n_samples=Y.shape[0],
        n_items=Y.shape[1],
        n_covariates=X.shape[1],
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )
    params.validate(dimensions)
    return marginal_log_likelihood_per_row(
        params,
        Y,
        X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )


def mean_negative_log_likelihood(
    Y: IntArray,
    X: jnp.ndarray,
    params: ModelParams,
    config: FitConfig,
) -> jnp.ndarray:
    """Return mean negative log likelihood plus L2 penalties."""

    return penalized_objective(params, Y, X, config)


def posterior_class_probabilities(
    Y: IntArray,
    X: jnp.ndarray,
    params: ModelParams,
    config: FitConfig,
) -> jnp.ndarray:
    """Return posterior class probabilities p(z=k | y, x)."""

    dimensions = ModelDimensions(
        n_samples=Y.shape[0],
        n_items=Y.shape[1],
        n_covariates=X.shape[1],
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )
    params.validate(dimensions)
    return posterior_responsibilities(
        params,
        Y,
        X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )
