from types import SimpleNamespace

import numpy as np

from ordinal_lca.selection import (
    fit_class_grid,
    count_free_parameters,
)
from ordinal_lca.types import ModelDimensions


class _FakeProfiles:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values


class _FakeOrdinalLCA:
    specs: dict[int, dict] = {}
    fit_calls: list[dict] = []

    def __init__(
        self,
        *,
        n_classes: int,
        n_categories: int,
        n_restarts: int,
        random_seed: int | None,
        **kwargs,
    ) -> None:
        del kwargs
        self.n_classes = n_classes
        self.n_categories = n_categories
        self.n_restarts = n_restarts
        self.random_seed = random_seed
        self.config = SimpleNamespace(n_classes=n_classes)
        self.spec = self.specs[n_classes]
        self.fit_result_ = None
        self.converged_ = None

    def fit(self, Y, X):
        Y_array = np.asarray(Y)
        X_array = np.asarray(X) if X is not None else np.empty((Y_array.shape[0], 0))
        self.fit_calls.append(
            {
                "K": self.n_classes,
                "n_restarts": self.n_restarts,
                "seed": self.random_seed,
                "rows": tuple(int(row) for row in Y_array[:, 0]),
            }
        )
        if self.spec.get("fail", False):
            raise RuntimeError(f"K={self.n_classes} failed intentionally")

        restart_lls = self.spec.get(
            "restart_lls",
            [self.spec["train_ll"], self.spec["train_ll"] - 0.0001],
        )
        objective = self.spec.get("objective", -max(restart_lls))
        restarts = tuple(
            SimpleNamespace(
                converged=self.spec.get("converged", True),
                total_log_likelihood=ll,
                final_objective=objective if idx == 0 else objective + idx,
                gradient_norm=self.spec.get("gradient_norm", 0.01),
            )
            for idx, ll in enumerate(restart_lls[: self.n_restarts])
        )
        dimensions = ModelDimensions(
            n_samples=Y_array.shape[0],
            n_items=Y_array.shape[1],
            n_covariates=X_array.shape[1],
            n_classes=self.n_classes,
            n_categories=self.n_categories,
        )
        self.fit_result_ = SimpleNamespace(
            dimensions=dimensions,
            total_log_likelihood=self.spec["train_ll"],
            converged=self.spec.get("converged", True),
            objective_value=objective,
            restarts=restarts,
        )
        self.converged_ = self.fit_result_.converged
        return self

    def score(self, Y, X=None):
        del Y, X
        return self.spec["validation_mean_ll"]

    def diagnostics(self, Y, X=None):
        del Y, X
        return SimpleNamespace(
            class_proportions=np.asarray(
                self.spec.get(
                    "class_proportions",
                    np.full(self.n_classes, 1.0 / self.n_classes),
                )
            ),
            average_maximum_posterior_probability=self.spec.get("mean_max", 0.9),
            normalized_classification_entropy=self.spec.get("entropy", 0.2),
        )

    def expected_item_scores(self):
        profiles = np.asarray(
            self.spec.get(
                "profiles",
                np.arange(self.n_classes, dtype=float)[:, None]
                + np.zeros((self.n_classes, 2)),
            )
        )
        return _FakeProfiles(profiles)


def test_parameter_count_uses_shared_cutpoint_formula() -> None:
    dimensions = ModelDimensions(
        n_samples=20,
        n_items=4,
        n_covariates=3,
        n_classes=3,
        n_categories=5,
    )

    assert count_free_parameters(dimensions) == 32


def test_fit_class_grid_reuses_repeatable_split(monkeypatch) -> None:
    import ordinal_lca.selection as selection

    _FakeOrdinalLCA.specs = {
        1: {"train_ll": -20.0, "validation_mean_ll": -1.2},
    }
    _FakeOrdinalLCA.fit_calls = []
    monkeypatch.setattr(selection, "OrdinalLCA", _FakeOrdinalLCA)
    Y = np.column_stack((np.arange(24), np.arange(24) % 3))
    X = np.arange(48, dtype=float).reshape(24, 2)

    first = fit_class_grid(
        Y,
        X,
        [1],
        n_categories=3,
        validation_fraction=0.25,
        random_seed=11,
        screening_restarts=1,
    )
    first_rows = _FakeOrdinalLCA.fit_calls[-1]["rows"]
    second = fit_class_grid(
        Y,
        X,
        [1],
        n_categories=3,
        validation_fraction=0.25,
        random_seed=11,
        screening_restarts=1,
    )
    second_rows = _FakeOrdinalLCA.fit_calls[-1]["rows"]

    np.testing.assert_array_equal(first.train_indices, second.train_indices)
    np.testing.assert_array_equal(
        first.validation_indices,
        second.validation_indices,
    )
    assert first_rows == second_rows


def test_fit_class_grid_records_failed_candidates(monkeypatch) -> None:
    import ordinal_lca.selection as selection

    _FakeOrdinalLCA.specs = {
        1: {"train_ll": -20.0, "validation_mean_ll": -1.2},
        2: {"fail": True},
    }
    _FakeOrdinalLCA.fit_calls = []
    monkeypatch.setattr(selection, "OrdinalLCA", _FakeOrdinalLCA)
    Y = np.column_stack((np.arange(18), np.arange(18) % 3))
    X = np.ones((18, 1))

    result = fit_class_grid(
        Y,
        X,
        [1, 2],
        n_categories=3,
        random_seed=3,
        screening_restarts=1,
    )

    failed = result.table[result.table["K"] == 2].iloc[0]
    assert len(result.fits) == 2
    assert len(result.successful_fits) == 1
    assert bool(failed["fit_success"]) is False
    assert "failed intentionally" in failed["error_message"]
    assert result.recommended_k == 1


def test_fit_class_grid_sorts_by_documented_selection_rule(monkeypatch) -> None:
    import ordinal_lca.selection as selection

    _FakeOrdinalLCA.specs = {
        1: {
            "train_ll": -100.0,
            "validation_mean_ll": -2.0,
            "restart_lls": [-100.0, -100.0001],
        },
        2: {
            "train_ll": -40.0,
            "validation_mean_ll": -0.8,
            "restart_lls": [-40.0, -40.0001],
            "profiles": [[0.2, 0.3], [2.2, 2.4]],
        },
        3: {
            "train_ll": -20.0,
            "validation_mean_ll": -0.5,
            "converged": False,
            "restart_lls": [-20.0, -22.0],
        },
    }
    _FakeOrdinalLCA.fit_calls = []
    monkeypatch.setattr(selection, "OrdinalLCA", _FakeOrdinalLCA)
    Y = np.column_stack((np.arange(30), np.arange(30) % 3))
    X = np.linspace(-1.0, 1.0, 30)[:, None]

    result = fit_class_grid(
        Y,
        X,
        [1, 2, 3],
        n_categories=3,
        random_seed=7,
        screening_restarts=2,
    )

    assert result.table.iloc[0]["K"] == 2
    assert result.recommended_k == 2
    assert result.table.iloc[-1]["K"] == 3
    assert "entropy is diagnostic only" in result.selection_rule


def test_fit_class_grid_refits_requested_finalists(monkeypatch) -> None:
    import ordinal_lca.selection as selection

    _FakeOrdinalLCA.specs = {
        1: {"train_ll": -20.0, "validation_mean_ll": -1.2},
        2: {"train_ll": -12.0, "validation_mean_ll": -0.9},
    }
    _FakeOrdinalLCA.fit_calls = []
    monkeypatch.setattr(selection, "OrdinalLCA", _FakeOrdinalLCA)
    Y = np.column_stack((np.arange(24), np.arange(24) % 3))
    X = np.linspace(-1.0, 1.0, 24)[:, None]

    result = fit_class_grid(
        Y,
        X,
        [1, 2],
        n_categories=3,
        random_seed=5,
        screening_restarts=1,
        finalist_k_values=[2],
        finalist_restarts=4,
    )

    assert set(result.table["stage"]) == {"screening", "finalist"}
    assert result.table[result.table["stage"] == "finalist"].iloc[0]["K"] == 2
    assert _FakeOrdinalLCA.fit_calls[-1]["K"] == 2
    assert _FakeOrdinalLCA.fit_calls[-1]["n_restarts"] == 4
