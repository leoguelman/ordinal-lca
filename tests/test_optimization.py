import numpy as np
import pytest

from ordinal_lca import FitConfig, ModelParams, OrdinalLCA
from ordinal_lca.initialization import make_initial_params


def _simulated_k2_data(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_samples = 60
    labels = np.r_[
        np.zeros(n_samples // 2, dtype=int), np.ones(n_samples // 2, dtype=int)
    ]
    Y = np.empty((n_samples, 3), dtype=np.int64)
    low_probs = np.array([0.55, 0.25, 0.12, 0.06, 0.02])
    high_probs = low_probs[::-1]
    for row_idx, label in enumerate(labels):
        probabilities = low_probs if label == 0 else high_probs
        Y[row_idx, :] = rng.choice(5, size=3, p=probabilities)
    X = rng.normal(size=(n_samples, 1))
    return Y, X


def _small_k1_data() -> tuple[np.ndarray, np.ndarray]:
    Y = np.array(
        [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 0],
            [0, 2],
            [1, 3],
            [2, 4],
            [3, 0],
            [4, 1],
        ],
        dtype=np.int64,
    )
    X = np.linspace(-1.0, 1.0, Y.shape[0])[:, None]
    return Y, X


def test_k2_fit_converges_improves_and_records_restarts() -> None:
    Y, X = _simulated_k2_data()
    model = OrdinalLCA(
        n_classes=2,
        n_categories=5,
        maxiter=60,
        tolerance=1e-4,
        n_restarts=2,
        random_seed=2,
        l2_membership=1e-4,
        l2_measurement=1e-4,
    )

    returned = model.fit(Y, X)
    result = model.fit_result_

    assert returned is model
    assert model.params_ is result.params
    assert model.n_features_in_ == 1
    assert model.n_items_ == 3
    assert model.n_categories_ == 5
    assert model.converged_ is True
    assert result.converged is True
    assert len(result.restarts) == 2
    assert any(restart.converged for restart in result.restarts)
    selected_restart = min(
        (restart for restart in result.restarts if restart.converged),
        key=lambda restart: restart.final_objective,
    )
    assert selected_restart.final_objective < selected_restart.initialization_objective
    assert np.isfinite(result.objective_value)
    assert np.isfinite(result.total_log_likelihood)
    assert np.isfinite(result.mean_log_likelihood)
    for block in (
        result.params.A,
        result.params.D,
        result.params.cutpoint_base,
        result.params.cutpoint_gap_raw,
    ):
        assert np.all(np.isfinite(block))
    for restart in result.restarts:
        assert np.isfinite(restart.initialization_objective)
        assert np.isfinite(restart.final_objective)
        assert np.isfinite(restart.total_log_likelihood)
        assert np.isfinite(restart.mean_log_likelihood)
        assert np.isfinite(restart.gradient_norm)
        np.testing.assert_allclose(
            np.sum(restart.effective_class_proportions),
            1.0,
            atol=1e-8,
        )


def test_k_one_fit_works_without_dummy_class_parameters() -> None:
    Y, X = _small_k1_data()
    model = OrdinalLCA(
        n_classes=1,
        n_categories=5,
        maxiter=10,
        tolerance=1e-6,
        random_seed=0,
    )

    model.fit(Y, X)

    assert model.converged_ is True
    assert model.params_.A.shape == (2, 0)
    assert model.params_.D.shape == (0, 2)
    assert model.fit_result_.restarts[0].effective_class_proportions == (1.0,)


def test_failed_start_does_not_prevent_successful_selection(monkeypatch) -> None:
    Y, X = _simulated_k2_data(seed=3)
    good_config = FitConfig(n_classes=2, n_categories=5, random_seed=5)
    good = make_initial_params((Y, X), good_config, seed=5)
    bad = ModelParams(
        A=np.full_like(good.A, np.nan),
        D=good.D.copy(),
        cutpoint_base=good.cutpoint_base.copy(),
        cutpoint_gap_raw=good.cutpoint_gap_raw.copy(),
    )

    def fake_initializations(data, config):
        del data, config
        return (bad, good)

    import ordinal_lca.optimization as optimization

    monkeypatch.setattr(
        optimization, "make_restart_initializations", fake_initializations
    )
    model = OrdinalLCA(
        n_classes=2,
        n_categories=5,
        maxiter=50,
        tolerance=1e-4,
        n_restarts=2,
        random_seed=5,
        l2_membership=1e-4,
        l2_measurement=1e-4,
    )

    model.fit(Y, X)

    assert len(model.fit_result_.restarts) == 2
    assert model.fit_result_.restarts[0].nan_or_inf_occurred is True
    assert model.fit_result_.restarts[1].converged is True
    assert model.converged_ is True
    assert np.isfinite(model.fit_result_.objective_value)


def test_repeated_fits_with_same_seed_are_reproducible() -> None:
    Y, X = _simulated_k2_data(seed=9)
    kwargs = dict(
        n_classes=2,
        n_categories=5,
        maxiter=50,
        tolerance=1e-4,
        n_restarts=2,
        random_seed=8,
        l2_membership=1e-4,
        l2_measurement=1e-4,
    )

    first = OrdinalLCA(**kwargs).fit(Y, X)
    second = OrdinalLCA(**kwargs).fit(Y, X)

    np.testing.assert_allclose(first.params_.A, second.params_.A)
    np.testing.assert_allclose(first.params_.D, second.params_.D)
    np.testing.assert_allclose(
        first.params_.cutpoint_base, second.params_.cutpoint_base
    )
    np.testing.assert_allclose(
        first.params_.cutpoint_gap_raw, second.params_.cutpoint_gap_raw
    )
    np.testing.assert_allclose(
        first.fit_result_.objective_value,
        second.fit_result_.objective_value,
    )


def test_fit_rejects_all_response_missing_rows() -> None:
    Y = np.array([[0, 1], [-1, -1], [1, 0]], dtype=np.int64)
    X = np.zeros((3, 0))
    model = OrdinalLCA(n_classes=1, n_categories=2)

    with pytest.raises(ValueError, match="all response items missing"):
        model.fit(Y, X)


def test_fit_rejects_items_with_insufficient_observed_categories() -> None:
    Y = np.array([[0, 0], [1, 0], [1, 0]], dtype=np.int64)
    X = np.zeros((3, 0))
    model = OrdinalLCA(n_classes=1, n_categories=2)

    with pytest.raises(ValueError, match="at least two observed response categories"):
        model.fit(Y, X)
