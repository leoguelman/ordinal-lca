import numpy as np
import pytest

from ordinal_lca import FitConfig, ModelDimensions, ModelParams, OrdinalLCA
from ordinal_lca.initialization import helmert_basis, initialize_params
from ordinal_lca.preprocessing import validate_data


def test_public_imports() -> None:
    config = FitConfig(n_classes=2, n_categories=4)
    model = OrdinalLCA(n_classes=2, n_categories=4)

    assert config.n_classes == 2
    assert model.get_params()["n_categories"] == 4


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_classes", 0),
        ("n_categories", 1),
        ("maxiter", 0),
        ("tolerance", 0.0),
        ("n_restarts", 0),
        ("random_seed", -1),
        ("l2_membership", -0.1),
        ("l2_measurement", -0.1),
        ("min_cutpoint_gap", 0.0),
        ("prediction_batch_size", 0),
    ],
)
def test_fit_config_rejects_invalid_values(field: str, value: object) -> None:
    kwargs = {"n_classes": 2, "n_categories": 3, field: value}

    with pytest.raises(ValueError):
        FitConfig(**kwargs)


def test_fit_config_normalizes_dtype() -> None:
    config = FitConfig(n_classes=1, n_categories=2, dtype="float32")

    assert config.dtype == np.dtype("float32")


def test_data_validation_accepts_missing_response_and_no_covariates() -> None:
    config = FitConfig(n_classes=1, n_categories=3)
    Y = np.array([[0, -1], [1, 2]])

    response, covariates, dimensions = validate_data(Y, None, config)

    assert response.shape == (2, 2)
    assert covariates.shape == (2, 0)
    assert dimensions == ModelDimensions(2, 2, 0, 1, 3)


def test_data_validation_rejects_intercept_column() -> None:
    config = FitConfig(n_classes=2, n_categories=3)
    Y = np.array([[0], [1]])
    X = np.ones((2, 1))

    with pytest.raises(ValueError, match="intercept"):
        validate_data(Y, X, config)


def test_helmert_basis_shape_and_orthonormality() -> None:
    H = helmert_basis(4)

    assert H.shape == (4, 3)
    np.testing.assert_allclose(H.T @ H, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(H.sum(axis=0), np.zeros(3), atol=1e-12)


def test_model_params_validation_for_k_one() -> None:
    config = FitConfig(n_classes=1, n_categories=3)
    dimensions = ModelDimensions(
        n_samples=5,
        n_items=2,
        n_covariates=0,
        n_classes=1,
        n_categories=3,
    )

    params = initialize_params(dimensions, config)

    assert params.A.shape == (1, 0)
    assert params.D.shape == (0, 2)
    params.validate(dimensions)


def test_model_params_validation_rejects_wrong_shape() -> None:
    dimensions = ModelDimensions(
        n_samples=5,
        n_items=2,
        n_covariates=1,
        n_classes=2,
        n_categories=3,
    )
    params = ModelParams(
        A=np.zeros((1, 1)),
        D=np.zeros((1, 2)),
        cutpoint_base=np.zeros(2),
        cutpoint_gap_raw=np.zeros((2, 1)),
    )

    with pytest.raises(ValueError, match="A has shape"):
        params.validate(dimensions)
