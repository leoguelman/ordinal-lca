from dataclasses import replace

import jax
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logsumexp

from ordinal_lca import FitConfig, ModelParams, OrdinalLCA, simulate_ordinal_lca
from ordinal_lca.core import (
    decode_cutpoints,
    decode_membership_coefficients,
    helmert_basis,
    marginal_log_likelihood_per_row,
    ordered_log_probabilities,
    penalized_objective,
)


def _naive_marginal_log_likelihood(
    params: ModelParams,
    Y: np.ndarray,
    X: np.ndarray,
    min_gap: float,
) -> np.ndarray:
    H = np.asarray(helmert_basis(params.D.shape[0] + 1))
    coefficients = np.asarray(decode_membership_coefficients(params.A, H))
    eta = H @ np.asarray(params.D)
    cutpoints = np.asarray(
        decode_cutpoints(params.cutpoint_base, params.cutpoint_gap_raw, min_gap)
    )
    logits = np.column_stack((np.ones(X.shape[0]), X)) @ coefficients
    log_membership = logits - logsumexp(logits, axis=1, keepdims=True)
    output = np.empty(Y.shape[0])
    for row_idx in range(Y.shape[0]):
        class_terms = []
        for class_idx in range(H.shape[0]):
            value = log_membership[row_idx, class_idx]
            for item_idx in range(Y.shape[1]):
                category = Y[row_idx, item_idx]
                if category < 0:
                    continue
                cdf = expit(cutpoints[item_idx] - eta[class_idx, item_idx])
                probabilities = np.concatenate(
                    (cdf[:1], cdf[1:] - cdf[:-1], [1.0 - cdf[-1]])
                )
                value += np.log(probabilities[category])
            class_terms.append(value)
        output[row_idx] = logsumexp(class_terms)
    return output


def _with_replaced_block(
    params: ModelParams, block_name: str, index: tuple[int, ...], value: float
) -> ModelParams:
    block = np.array(getattr(params, block_name), copy=True)
    block[index] = value
    return replace(params, **{block_name: block})


def _best_profile_permutation(estimated: np.ndarray, truth: np.ndarray) -> np.ndarray:
    cost = np.mean(np.abs(estimated[:, None, :, :] - truth[None, :, :, :]), axis=(2, 3))
    row_ind, col_ind = linear_sum_assignment(cost)
    order = np.empty_like(row_ind)
    order[col_ind] = row_ind
    return order


def _classification_accuracy(
    posterior: np.ndarray, truth: np.ndarray, order: np.ndarray
) -> float:
    estimated_labels = order[np.argmax(posterior, axis=1)]
    return float(np.mean(estimated_labels == truth))


def test_level1_jax_likelihood_matches_naive_class_enumeration() -> None:
    data = simulate_ordinal_lca(
        n_samples=5,
        n_items=2,
        n_classes=3,
        n_categories=4,
        n_continuous=1,
        seed=10,
        separation=1.2,
    )

    actual = np.asarray(
        marginal_log_likelihood_per_row(
            data.params,
            data.Y,
            data.X,
            min_cutpoint_gap=data.min_cutpoint_gap,
        )
    )
    expected = _naive_marginal_log_likelihood(
        data.params,
        data.Y,
        data.X,
        data.min_cutpoint_gap,
    )

    np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_level1_selected_gradients_match_central_finite_differences() -> None:
    data = simulate_ordinal_lca(
        n_samples=6,
        n_items=2,
        n_classes=2,
        n_categories=4,
        n_continuous=1,
        seed=12,
        separation=1.1,
    )
    config = FitConfig(
        n_classes=2,
        n_categories=4,
        min_cutpoint_gap=data.min_cutpoint_gap,
        l2_membership=0.01,
        l2_measurement=0.01,
    )
    gradient = jax.grad(
        lambda params: penalized_objective(params, data.Y, data.X, config)
    )(data.params)
    checks = [
        ("A", (0, 0), gradient.A[0, 0]),
        ("D", (0, 0), gradient.D[0, 0]),
        ("cutpoint_base", (0,), gradient.cutpoint_base[0]),
        ("cutpoint_gap_raw", (0, 0), gradient.cutpoint_gap_raw[0, 0]),
    ]
    eps = 1e-5
    for block_name, index, actual in checks:
        center = getattr(data.params, block_name)[index]
        plus = _with_replaced_block(data.params, block_name, index, center + eps)
        minus = _with_replaced_block(data.params, block_name, index, center - eps)
        finite_difference = (
            penalized_objective(plus, data.Y, data.X, config)
            - penalized_objective(minus, data.Y, data.X, config)
        ) / (2.0 * eps)
        np.testing.assert_allclose(actual, finite_difference, rtol=3e-4, atol=3e-4)


def test_level1_extreme_cutpoints_and_predictors_are_finite() -> None:
    H = np.asarray(helmert_basis(2))
    full_coefficients = np.array([[0.0, 0.0], [-8.0, 8.0]])
    eta = np.array([[-20.0, 20.0], [20.0, -20.0]])
    cutpoints = np.array([[-50.0, 0.0, 50.0], [-45.0, 5.0, 45.0]])
    params = ModelParams(
        A=full_coefficients @ H,
        D=H.T @ eta,
        cutpoint_base=cutpoints[:, 0],
        cutpoint_gap_raw=np.log(np.expm1(np.diff(cutpoints, axis=1) - 0.05)),
    )
    X = np.array([[-50.0], [50.0], [0.0]])
    Y = np.array([[0, 3], [3, 0], [1, 2]])
    log_probs = ordered_log_probabilities(eta, cutpoints)
    row_ll = marginal_log_likelihood_per_row(params, Y, X, min_cutpoint_gap=0.05)

    assert np.all(np.isfinite(np.asarray(log_probs)))
    assert np.all(np.isfinite(np.asarray(row_ll)))


def test_level2_small_separated_k2_fit_beats_k1_and_orders_profiles() -> None:
    data = simulate_ordinal_lca(
        n_samples=70,
        n_items=3,
        n_classes=2,
        n_categories=5,
        n_continuous=1,
        seed=31,
        separation=2.5,
    )
    k2 = OrdinalLCA(
        n_classes=2,
        n_categories=5,
        maxiter=70,
        tolerance=1e-4,
        n_restarts=2,
        random_seed=31,
        l2_membership=1e-4,
        l2_measurement=1e-4,
    ).fit(data.Y, data.X)
    k1 = OrdinalLCA(
        n_classes=1,
        n_categories=5,
        maxiter=30,
        tolerance=1e-5,
        random_seed=31,
    ).fit(data.Y, data.X)

    profiles = k2.expected_item_scores().values
    proportions = k2.class_proportions(data.Y, data.X)
    assert k2.converged_ is True
    assert np.all(np.isfinite(proportions))
    assert np.all(proportions > 0.10)
    assert profiles[0].mean() < profiles[1].mean()
    assert k2.score(data.Y, data.X) > k1.score(data.Y, data.X)


def test_regression_nearly_empty_class_is_generated() -> None:
    data = simulate_ordinal_lca(
        n_samples=300,
        n_items=3,
        n_classes=3,
        n_categories=4,
        n_continuous=1,
        seed=41,
        class_intercepts=(-4.0, 1.8, 2.2),
    )
    proportions = np.bincount(data.latent_classes, minlength=3) / data.Y.shape[0]
    assert proportions.min() < 0.05
    assert np.all(proportions > 0.0)


def test_regression_highly_correlated_covariates_are_generated() -> None:
    data = simulate_ordinal_lca(
        n_samples=120,
        n_items=2,
        n_classes=2,
        n_categories=3,
        n_continuous=3,
        seed=42,
        covariate_correlation=0.95,
    )
    corr = np.corrcoef(data.continuous_covariates, rowvar=False)
    assert np.min(corr[np.triu_indices(3, k=1)]) > 0.85
    assert np.all(np.isfinite(data.X))


def test_regression_rare_response_category_is_present() -> None:
    data = simulate_ordinal_lca(
        n_samples=500,
        n_items=4,
        n_classes=2,
        n_categories=5,
        n_continuous=1,
        seed=43,
        rare_category=True,
    )
    counts = np.bincount(data.Y[data.Y >= 0], minlength=5)
    assert counts[0] > 0
    assert counts[0] < counts[2]


def test_regression_identical_generation_seed_is_reproducible() -> None:
    first = simulate_ordinal_lca(seed=44, n_samples=30, n_items=2)
    second = simulate_ordinal_lca(seed=44, n_samples=30, n_items=2)
    np.testing.assert_array_equal(first.Y, second.Y)
    np.testing.assert_allclose(first.X, second.X)
    np.testing.assert_array_equal(first.latent_classes, second.latent_classes)
    np.testing.assert_allclose(first.params.A, second.params.A)


@pytest.mark.slow
def test_level3_k3_recovery_without_missing_items() -> None:
    data = simulate_ordinal_lca(
        n_samples=140,
        n_items=5,
        n_classes=3,
        n_categories=5,
        n_continuous=2,
        n_binary=1,
        categorical_cardinalities=(3,),
        seed=101,
        separation=2.4,
    )
    model = OrdinalLCA(
        n_classes=3,
        n_categories=5,
        maxiter=90,
        tolerance=2e-4,
        n_restarts=3,
        random_seed=101,
        l2_membership=1e-4,
        l2_measurement=1e-4,
    ).fit(data.Y, data.X)
    fitted_probs = model.item_response_probabilities().values
    order = _best_profile_permutation(fitted_probs, data.item_response_probabilities)
    aligned_fitted = fitted_probs[order]
    posterior = model.predict_posterior_proba(data.Y, data.X)
    accuracy = _classification_accuracy(posterior, data.latent_classes, order)
    fitted_coefficients = model.membership_coefficients(reference_class=0).to_numpy()[
        1:, :
    ]
    true_direction = (
        data.full_membership_coefficients[1:, -1]
        - data.full_membership_coefficients[1:, 0]
    )
    fitted_direction = fitted_coefficients[:, -1]

    assert model.converged_ is True
    assert np.mean(np.abs(aligned_fitted - data.item_response_probabilities)) < 0.18
    assert accuracy > 0.70
    assert np.dot(fitted_direction, true_direction) > 0


@pytest.mark.slow
def test_level3_k3_recovery_with_missing_items() -> None:
    data = simulate_ordinal_lca(
        n_samples=140,
        n_items=5,
        n_classes=3,
        n_categories=5,
        n_continuous=2,
        seed=102,
        separation=2.5,
        missing_rate=0.12,
    )
    model = OrdinalLCA(
        n_classes=3,
        n_categories=5,
        maxiter=90,
        tolerance=2e-4,
        n_restarts=3,
        random_seed=102,
        l2_membership=1e-4,
        l2_measurement=1e-4,
    ).fit(data.Y, data.X)
    fitted_probs = model.item_response_probabilities().values
    order = _best_profile_permutation(fitted_probs, data.item_response_probabilities)
    posterior = model.predict_posterior_proba(data.Y, data.X)
    accuracy = _classification_accuracy(posterior, data.latent_classes, order)

    assert model.converged_ is True
    assert (
        np.mean(np.abs(fitted_probs[order] - data.item_response_probabilities)) < 0.22
    )
    assert accuracy > 0.62
    assert np.any(data.Y == -1)
