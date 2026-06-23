import jax
import jax.numpy as jnp
import numpy as np

from ordinal_lca.core import (
    decode_cutpoints,
    decode_item_effects,
    helmert_basis,
    marginal_log_likelihood_per_row,
    membership_log_probabilities,
    objective_and_total_log_likelihood,
    ordered_log_probabilities,
    penalized_objective,
    posterior_responsibilities,
    response_log_likelihood_by_class,
    total_log_likelihood,
)
from ordinal_lca.types import FitConfig, ModelParams


def _tiny_params() -> ModelParams:
    return ModelParams(
        A=jnp.array(
            [
                [0.15, -0.25],
                [0.40, 0.10],
                [-0.20, 0.30],
            ],
            dtype=jnp.float64,
        ),
        D=jnp.array(
            [
                [0.35, -0.20],
                [0.10, 0.25],
            ],
            dtype=jnp.float64,
        ),
        cutpoint_base=jnp.array([-0.60, -0.10], dtype=jnp.float64),
        cutpoint_gap_raw=jnp.array(
            [
                [0.20, -0.35],
                [0.45, 0.10],
            ],
            dtype=jnp.float64,
        ),
    )


def _tiny_data() -> tuple[jnp.ndarray, jnp.ndarray]:
    Y = jnp.array(
        [
            [0, 2],
            [1, -1],
            [3, 1],
        ],
        dtype=jnp.int32,
    )
    X = jnp.array(
        [
            [0.20, -1.00],
            [1.50, 0.30],
            [-0.70, 0.80],
        ],
        dtype=jnp.float64,
    )
    return Y, X


def _np_logsumexp(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    max_value = np.max(values, axis=axis, keepdims=True)
    result = max_value + np.log(
        np.sum(np.exp(values - max_value), axis=axis, keepdims=True)
    )
    if axis is None:
        return np.squeeze(result)
    return np.squeeze(result, axis=axis)


def _np_sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.longdouble)
    return np.where(
        values >= 0,
        1.0 / (1.0 + np.exp(-values)),
        np.exp(values) / (1.0 + np.exp(values)),
    )


def _np_reference_row_log_likelihood(
    params: ModelParams,
    Y: np.ndarray,
    X: np.ndarray,
    min_gap: float,
) -> np.ndarray:
    A = np.asarray(params.A, dtype=np.longdouble)
    D = np.asarray(params.D, dtype=np.longdouble)
    base = np.asarray(params.cutpoint_base, dtype=np.longdouble)
    gap_raw = np.asarray(params.cutpoint_gap_raw, dtype=np.longdouble)
    H = np.asarray(helmert_basis(D.shape[0] + 1), dtype=np.longdouble)
    coefficients = A @ H.T
    X_aug = np.concatenate((np.ones((X.shape[0], 1), dtype=np.longdouble), X), axis=1)
    logits = X_aug @ coefficients
    log_membership = logits - _np_logsumexp(logits, axis=1)[:, None]
    eta = H @ D
    gaps = np.logaddexp(0.0, gap_raw) + np.longdouble(min_gap)
    cutpoints = np.concatenate(
        (base[:, None], base[:, None] + np.cumsum(gaps, axis=1)), axis=1
    )

    response_ll = np.zeros((Y.shape[0], H.shape[0]), dtype=np.longdouble)
    for item_idx in range(Y.shape[1]):
        for class_idx in range(H.shape[0]):
            cdf = _np_sigmoid(cutpoints[item_idx] - eta[class_idx, item_idx])
            probabilities = np.concatenate(
                (
                    cdf[:1],
                    cdf[1:] - cdf[:-1],
                    np.asarray([1.0 - cdf[-1]], dtype=np.longdouble),
                )
            )
            for row_idx in range(Y.shape[0]):
                category = Y[row_idx, item_idx]
                if category >= 0:
                    response_ll[row_idx, class_idx] += np.log(probabilities[category])

    return _np_logsumexp(log_membership + response_ll, axis=1)


def test_helmert_basis_is_orthonormal_and_zero_sum() -> None:
    H = np.asarray(helmert_basis(5))

    assert H.shape == (5, 4)
    np.testing.assert_allclose(H.T @ H, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(H.sum(axis=0), np.zeros(4), atol=1e-12)


def test_decode_cutpoints_are_increasing_and_handles_binary_items() -> None:
    base = jnp.array([-1.0, 0.5], dtype=jnp.float64)
    gap_raw = jnp.array([[0.0, -2.0], [1.5, 0.2]], dtype=jnp.float64)

    cutpoints = decode_cutpoints(base, gap_raw, min_gap=0.05)
    binary_cutpoints = decode_cutpoints(base, jnp.empty((2, 0)), min_gap=0.05)

    assert cutpoints.shape == (2, 3)
    assert binary_cutpoints.shape == (2, 1)
    assert bool(jnp.all(jnp.diff(cutpoints, axis=1) > 0.05))
    np.testing.assert_allclose(binary_cutpoints[:, 0], np.asarray(base))


def test_ordered_category_probabilities_sum_to_one() -> None:
    eta = jnp.array([[0.0, 0.5], [-0.5, 1.0]], dtype=jnp.float64)
    cutpoints = jnp.array([[-1.0, 0.2, 1.4], [-0.8, 0.4, 1.2]], dtype=jnp.float64)

    log_probs = ordered_log_probabilities(eta, cutpoints)
    probabilities = jnp.exp(log_probs)

    assert log_probs.shape == (2, 2, 4)
    assert bool(jnp.all(jnp.isfinite(log_probs)))
    np.testing.assert_allclose(probabilities.sum(axis=-1), np.ones((2, 2)), atol=1e-12)


def test_ordered_log_probabilities_are_finite_for_extreme_values() -> None:
    eta = jnp.array([[-50.0, 0.0, 50.0], [50.0, -50.0, 0.0]], dtype=jnp.float64)
    cutpoints = jnp.array(
        [
            [-50.0, 0.0, 50.0],
            [-45.0, 5.0, 50.0],
            [-50.0, -5.0, 45.0],
        ],
        dtype=jnp.float64,
    )

    log_probs = ordered_log_probabilities(eta, cutpoints)
    probabilities = jnp.exp(log_probs)

    assert bool(jnp.all(jnp.isfinite(log_probs)))
    np.testing.assert_allclose(probabilities.sum(axis=-1), np.ones((2, 3)), atol=1e-12)


def test_missing_responses_contribute_zero_item_log_likelihood() -> None:
    params = _tiny_params()
    Y = jnp.array([[-1, -1], [1, -1]], dtype=jnp.int32)
    min_gap = 0.05

    response_ll = response_log_likelihood_by_class(
        params,
        Y,
        min_cutpoint_gap=min_gap,
    )
    eta, cutpoints = (
        decode_item_effects(params.D, helmert_basis(3)),
        decode_cutpoints(params.cutpoint_base, params.cutpoint_gap_raw, min_gap),
    )
    item_log_probs = ordered_log_probabilities(eta, cutpoints)

    np.testing.assert_allclose(response_ll[0], np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(response_ll[1], item_log_probs[:, 0, 1], atol=1e-12)


def test_k_one_core_outputs() -> None:
    config = FitConfig(n_classes=1, n_categories=3, min_cutpoint_gap=0.05)
    params = ModelParams(
        A=jnp.empty((2, 0), dtype=jnp.float64),
        D=jnp.empty((0, 2), dtype=jnp.float64),
        cutpoint_base=jnp.array([-0.2, 0.3], dtype=jnp.float64),
        cutpoint_gap_raw=jnp.array([[0.1], [-0.3]], dtype=jnp.float64),
    )
    Y = jnp.array([[0, 2], [1, -1]], dtype=jnp.int32)
    X = jnp.array([[0.5], [-1.0]], dtype=jnp.float64)

    log_membership = membership_log_probabilities(params, X)
    responsibilities = posterior_responsibilities(
        params,
        Y,
        X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )
    objective = penalized_objective(params, Y, X, config)

    assert log_membership.shape == (2, 1)
    np.testing.assert_allclose(log_membership, np.zeros((2, 1)), atol=1e-12)
    np.testing.assert_allclose(responsibilities, np.ones((2, 1)), atol=1e-12)
    assert bool(jnp.isfinite(objective))


def test_jax_core_agrees_with_high_precision_numpy_reference() -> None:
    params = _tiny_params()
    Y, X = _tiny_data()
    min_gap = 0.05

    actual = marginal_log_likelihood_per_row(params, Y, X, min_cutpoint_gap=min_gap)
    expected = _np_reference_row_log_likelihood(
        params,
        np.asarray(Y),
        np.asarray(X, dtype=np.longdouble),
        min_gap,
    )

    np.testing.assert_allclose(
        actual, np.asarray(expected, dtype=np.float64), atol=1e-10
    )


def test_gradients_are_finite_for_every_parameter_block() -> None:
    params = _tiny_params()
    Y, X = _tiny_data()
    config = FitConfig(
        n_classes=3,
        n_categories=4,
        min_cutpoint_gap=0.05,
        l2_membership=0.1,
        l2_measurement=0.2,
    )

    gradients = jax.grad(lambda p: penalized_objective(p, Y, X, config))(params)

    for block in (
        gradients.A,
        gradients.D,
        gradients.cutpoint_base,
        gradients.cutpoint_gap_raw,
    ):
        assert bool(jnp.all(jnp.isfinite(block)))


def test_marginal_likelihood_matches_brute_force_class_enumeration() -> None:
    params = _tiny_params()
    Y, X = _tiny_data()
    config = FitConfig(n_classes=3, n_categories=4, min_cutpoint_gap=0.05)

    log_membership = np.asarray(membership_log_probabilities(params, X))
    response_ll = np.asarray(
        response_log_likelihood_by_class(
            params,
            Y,
            min_cutpoint_gap=config.min_cutpoint_gap,
        )
    )
    expected = []
    for row_idx in range(Y.shape[0]):
        class_terms = []
        for class_idx in range(config.n_classes):
            class_terms.append(
                log_membership[row_idx, class_idx] + response_ll[row_idx, class_idx]
            )
        expected.append(_np_logsumexp(np.asarray(class_terms), axis=0))

    actual = marginal_log_likelihood_per_row(
        params,
        Y,
        X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )

    np.testing.assert_allclose(actual, np.asarray(expected), atol=1e-12)


def test_total_log_likelihood_exposure_matches_objective_pair() -> None:
    params = _tiny_params()
    Y, X = _tiny_data()
    config = FitConfig(
        n_classes=3,
        n_categories=4,
        min_cutpoint_gap=0.05,
        l2_membership=0.1,
        l2_measurement=0.2,
    )

    objective, total_ll = objective_and_total_log_likelihood(params, Y, X, config)

    np.testing.assert_allclose(total_ll, total_log_likelihood(params, Y, X, config))
    np.testing.assert_allclose(objective, penalized_objective(params, Y, X, config))
