import numpy as np

from ordinal_lca import FitConfig, FitResult, ModelDimensions, ModelParams, OrdinalLCA
from ordinal_lca.core import decode_membership_coefficients, helmert_basis


def _manual_k2_model() -> OrdinalLCA:
    config = FitConfig(n_classes=2, n_categories=3, prediction_batch_size=3)
    H = np.asarray(helmert_basis(2, dtype=config.dtype))
    eta = np.array([[1.0, 1.0], [-1.0, -1.0]])
    full_coefficients = np.array([[0.4, -0.4], [0.2, -0.2]])
    params = ModelParams(
        A=full_coefficients @ H,
        D=H.T @ eta,
        cutpoint_base=np.array([-0.5, -0.5]),
        cutpoint_gap_raw=np.zeros((2, 1)),
    )
    dimensions = ModelDimensions(
        n_samples=8,
        n_items=2,
        n_covariates=1,
        n_classes=2,
        n_categories=3,
    )
    fit_result = FitResult(
        params=params,
        config=config,
        dimensions=dimensions,
        objective_value=1.0,
        converged=True,
        n_iter=2,
        total_log_likelihood=-8.0,
        mean_log_likelihood=-1.0,
        message="manual",
    )
    model = OrdinalLCA(
        n_classes=2,
        n_categories=3,
        prediction_batch_size=3,
    )
    model.fit_result_ = fit_result
    model.result_ = fit_result
    model.params_ = params
    model.dimensions_ = dimensions
    model.n_features_in_ = 1
    model.n_items_ = 2
    model.n_categories_ = 3
    model.converged_ = True
    model.item_names_ = ("q1", "q2")
    model.feature_names_ = ("x",)
    model.category_labels_ = ("0", "1", "2")
    model.class_labels_ = ("class_0", "class_1")
    return model


def _manual_k1_model() -> OrdinalLCA:
    config = FitConfig(n_classes=1, n_categories=3)
    params = ModelParams(
        A=np.empty((1, 0)),
        D=np.empty((0, 2)),
        cutpoint_base=np.array([-0.2, 0.1]),
        cutpoint_gap_raw=np.zeros((2, 1)),
    )
    dimensions = ModelDimensions(5, 2, 0, 1, 3)
    fit_result = FitResult(
        params=params,
        config=config,
        dimensions=dimensions,
        objective_value=1.0,
        converged=True,
        n_iter=1,
        total_log_likelihood=-5.0,
        mean_log_likelihood=-1.0,
    )
    model = OrdinalLCA(n_classes=1, n_categories=3)
    model.fit_result_ = fit_result
    model.result_ = fit_result
    model.params_ = params
    model.dimensions_ = dimensions
    model.n_features_in_ = 0
    model.n_items_ = 2
    model.n_categories_ = 3
    model.converged_ = True
    model.item_names_ = ("q1", "q2")
    model.category_labels_ = ("0", "1", "2")
    model.class_labels_ = ("class_0",)
    return model


def test_class_permutation_consistency() -> None:
    model = _manual_k2_model()
    X = np.array([[0.0], [1.0]])
    before_probs = model.item_response_probabilities().values
    before_prior = model.predict_prior_proba(X)

    model.canonicalize_classes()

    assert model.class_order_ == (1, 0)
    np.testing.assert_allclose(
        model.item_response_probabilities().values,
        before_probs[[1, 0], :, :],
    )
    np.testing.assert_allclose(model.predict_prior_proba(X), before_prior[:, [1, 0]])

    H = np.asarray(helmert_basis(2))
    full = np.asarray(decode_membership_coefficients(model.params_.A, H))
    np.testing.assert_allclose(full, np.array([[-0.4, 0.4], [-0.2, 0.2]]))


def test_posterior_rows_sum_to_one_and_are_retained_after_predict() -> None:
    model = _manual_k2_model().canonicalize_classes()
    Y = np.array([[0, 0], [2, 2], [1, 1]])
    X = np.zeros((3, 1))

    posterior = model.predict_posterior_proba(Y, X)
    labels = model.predict(Y, X)

    np.testing.assert_allclose(posterior.sum(axis=1), np.ones(3), atol=1e-12)
    np.testing.assert_array_equal(
        labels, np.argmax(model.last_posterior_proba_, axis=1)
    )
    np.testing.assert_allclose(model.last_posterior_proba_.sum(axis=1), np.ones(3))


def test_prior_and_posterior_probabilities_are_distinct() -> None:
    model = _manual_k2_model().canonicalize_classes()
    X = np.zeros((2, 1))
    Y = np.array([[0, 0], [2, 2]])

    prior = model.predict_prior_proba(X)
    posterior = model.predict_posterior_proba(Y, X)

    assert not np.allclose(prior, posterior)


def test_reference_class_coefficient_conversion() -> None:
    model = _manual_k2_model().canonicalize_classes()

    coefficients = model.membership_coefficients(reference_class=0)

    assert tuple(coefficients.index) == ("intercept", "x")
    assert tuple(coefficients.columns) == ("class_0", "class_1")
    np.testing.assert_allclose(coefficients["class_0"], np.array([0.0, 0.0]))
    np.testing.assert_allclose(coefficients["class_1"], np.array([0.8, 0.4]))


def test_batched_and_unbatched_predictions_agree() -> None:
    model = _manual_k2_model().canonicalize_classes()
    Y = np.array([[0, 0], [1, 1], [2, 2], [0, 1], [1, 2], [2, 0], [1, 0]])
    X = np.linspace(-1.0, 1.0, Y.shape[0])[:, None]

    np.testing.assert_allclose(
        model.predict_posterior_proba(Y, X, batch_size=2),
        model.predict_posterior_proba(Y, X, batch_size=99),
    )
    np.testing.assert_allclose(
        model.score_samples(Y, X, batch_size=2),
        model.score_samples(Y, X, batch_size=99),
    )
    np.testing.assert_allclose(
        model.predict_prior_proba(X, batch_size=2),
        model.predict_prior_proba(X, batch_size=99),
    )


def test_save_load_numerical_predictions_agree(tmp_path) -> None:
    model = _manual_k2_model().canonicalize_classes()
    Y = np.array([[0, 0], [2, 2], [1, 1]])
    X = np.array([[0.0], [0.5], [-0.5]])
    path = tmp_path / "model.json"

    model.save(path)
    loaded = OrdinalLCA.load(path)

    np.testing.assert_allclose(
        loaded.predict_prior_proba(X), model.predict_prior_proba(X)
    )
    np.testing.assert_allclose(
        loaded.predict_posterior_proba(Y, X),
        model.predict_posterior_proba(Y, X),
    )
    np.testing.assert_allclose(loaded.score_samples(Y, X), model.score_samples(Y, X))


def test_k_one_prediction_and_diagnostics_behavior() -> None:
    model = _manual_k1_model()
    Y = np.array([[0, 1], [2, 2], [1, 0]])
    X = np.empty((3, 0))

    np.testing.assert_allclose(model.predict_prior_proba(X), np.ones((3, 1)))
    np.testing.assert_allclose(model.predict_posterior_proba(Y, X), np.ones((3, 1)))
    np.testing.assert_array_equal(model.predict(Y, X), np.zeros(3, dtype=int))
    np.testing.assert_allclose(model.class_proportions(Y, X), np.ones(1))
    assert model.item_response_probabilities().shape == (1, 2, 3)
    assert model.expected_item_scores().shape == (1, 2)
    np.testing.assert_allclose(
        model.membership_coefficients().to_numpy(), np.zeros((1, 1))
    )
    diagnostics = model.diagnostics(Y, X)
    assert diagnostics.class_proportions.shape == (1,)
    assert diagnostics.normalized_classification_entropy == 0.0


def test_k_one_save_load_preserves_empty_parameter_shapes(tmp_path) -> None:
    model = _manual_k1_model()
    Y = np.array([[0, 1], [2, 2], [1, 0]])
    X = np.empty((3, 0))
    path = tmp_path / "k1_model.json"

    model.save(path)
    loaded = OrdinalLCA.load(path)

    assert loaded.params_.A.shape == (1, 0)
    assert loaded.params_.D.shape == (0, 2)
    assert loaded.params_.cutpoint_gap_raw.shape == (2, 1)
    np.testing.assert_allclose(
        loaded.predict_posterior_proba(Y, X),
        model.predict_posterior_proba(Y, X),
    )
