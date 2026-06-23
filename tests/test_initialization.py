import numpy as np

from ordinal_lca.core import (
    decode_cutpoints,
    marginal_log_likelihood_per_row,
)
from ordinal_lca.initialization import (
    make_initial_params,
    make_restart_initializations,
)
from ordinal_lca.preprocessing import PreparedData
from ordinal_lca.types import FitConfig, ModelDimensions, ModelParams


def _prepared_data() -> PreparedData:
    labels = np.repeat(np.arange(3), 20)
    offsets = np.array(
        [
            [0, 1, 0, 1],
            [2, 2, 1, 3],
            [4, 3, 4, 2],
        ]
    )
    Y = np.vstack([offsets[label] for label in labels]).astype(np.int64)
    Y[::9, 1] = -1
    Y[5::11, 3] = -1
    X = np.column_stack(
        (
            np.linspace(-1.0, 1.0, labels.size),
            (labels == 2).astype(float) - 0.25,
        )
    )
    return PreparedData(
        Y=np.ascontiguousarray(Y),
        X=np.ascontiguousarray(X, dtype=np.float64),
        row_ids=np.arange(labels.size),
        item_names=("q1", "q2", "q3", "q4"),
        feature_names=("x1", "x2"),
        covariate_transformer=None,
        all_items_missing=np.zeros(labels.size, dtype=bool),
        warnings=(),
        removed_feature_names=(),
    )


def _assert_valid_initialization(
    params: ModelParams,
    data: PreparedData,
    config: FitConfig,
) -> None:
    dimensions = ModelDimensions(
        n_samples=data.Y.shape[0],
        n_items=data.Y.shape[1],
        n_covariates=data.X.shape[1],
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )
    params.validate(dimensions)
    cutpoints = np.asarray(
        decode_cutpoints(
            params.cutpoint_base,
            params.cutpoint_gap_raw,
            config.min_cutpoint_gap,
        )
    )
    assert np.all(np.isfinite(params.A))
    assert np.all(np.isfinite(params.D))
    assert np.all(np.isfinite(params.cutpoint_base))
    assert np.all(np.isfinite(params.cutpoint_gap_raw))
    assert np.all(np.isfinite(cutpoints))
    if config.n_categories > 2:
        assert np.all(np.diff(cutpoints, axis=1) > 0)

    row_ll = marginal_log_likelihood_per_row(
        params,
        data.Y,
        data.X,
        min_cutpoint_gap=config.min_cutpoint_gap,
    )
    assert np.all(np.isfinite(np.asarray(row_ll)))


def test_initial_params_have_correct_shapes_and_finite_likelihoods() -> None:
    data = _prepared_data()
    config = FitConfig(
        n_classes=3,
        n_categories=5,
        random_seed=77,
        min_cutpoint_gap=0.02,
    )

    params = make_initial_params(data, config, seed=77)

    assert params.A.shape == (3, 2)
    assert params.D.shape == (2, 4)
    assert params.cutpoint_base.shape == (4,)
    assert params.cutpoint_gap_raw.shape == (4, 3)
    _assert_valid_initialization(params, data, config)


def test_initial_params_are_reproducible_for_same_seed() -> None:
    data = _prepared_data()
    config = FitConfig(n_classes=3, n_categories=5, random_seed=11)

    first = make_initial_params(data, config, seed=11)
    second = make_initial_params(data, config, seed=11)

    np.testing.assert_allclose(first.A, second.A)
    np.testing.assert_allclose(first.D, second.D)
    np.testing.assert_allclose(first.cutpoint_base, second.cutpoint_base)
    np.testing.assert_allclose(first.cutpoint_gap_raw, second.cutpoint_gap_raw)


def test_restart_initializations_differ_after_first_seed() -> None:
    data = _prepared_data()
    config = FitConfig(n_classes=3, n_categories=5, n_restarts=3, random_seed=123)

    restarts = make_restart_initializations(data, config)

    assert len(restarts) == 3
    _assert_valid_initialization(restarts[0], data, config)
    _assert_valid_initialization(restarts[1], data, config)
    _assert_valid_initialization(restarts[2], data, config)
    assert not np.allclose(restarts[0].D, restarts[1].D)
    assert not np.allclose(restarts[1].cutpoint_base, restarts[2].cutpoint_base)
    assert not np.allclose(restarts[1].A[1:, :], restarts[2].A[1:, :])


def test_restart_initializations_are_reproducible() -> None:
    data = _prepared_data()
    config = FitConfig(n_classes=3, n_categories=5, n_restarts=3, random_seed=7)

    first = make_restart_initializations(data, config)
    second = make_restart_initializations(data, config)

    for left, right in zip(first, second):
        np.testing.assert_allclose(left.A, right.A)
        np.testing.assert_allclose(left.D, right.D)
        np.testing.assert_allclose(left.cutpoint_base, right.cutpoint_base)
        np.testing.assert_allclose(left.cutpoint_gap_raw, right.cutpoint_gap_raw)


def test_initialization_works_for_k_one() -> None:
    data = _prepared_data()
    config = FitConfig(
        n_classes=1,
        n_categories=5,
        n_restarts=2,
        random_seed=4,
        min_cutpoint_gap=0.02,
    )

    params = make_initial_params(data, config, seed=4)
    restarts = make_restart_initializations(data, config)

    assert params.A.shape == (3, 0)
    assert params.D.shape == (0, 4)
    _assert_valid_initialization(params, data, config)
    assert len(restarts) == 2
    assert restarts[1].A.shape == (3, 0)
    assert restarts[1].D.shape == (0, 4)
    _assert_valid_initialization(restarts[1], data, config)
    assert not np.allclose(restarts[0].cutpoint_base, restarts[1].cutpoint_base)
