"""Public estimator for ordinal latent class regression."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from ordinal_lca.core import (
    class_locations,
    cutpoints_from_params,
    decode_membership_coefficients,
    helmert_basis,
    marginal_log_likelihood_per_row,
    membership_log_probabilities,
    ordered_logistic_log_probs,
    posterior_responsibilities,
)
from ordinal_lca.diagnostics import (
    DiagnosticsResult,
    LabelledArray,
    normalized_entropy,
)
from ordinal_lca.optimization import fit_with_restarts
from ordinal_lca.preprocessing import as_2d_covariate_array, validate_data
from ordinal_lca.types import (
    FitConfig,
    FitResult,
    ModelDimensions,
    ModelParams,
    RestartResult,
)

_CANONICAL_TIE_TOL = 1e-8


class OrdinalLCA:
    """Ordinal latent class regression estimator."""

    def __init__(
        self,
        n_classes: int,
        n_categories: int,
        *,
        dtype: str | np.dtype[Any] = "float64",
        maxiter: int = 500,
        tolerance: float = 1e-6,
        n_restarts: int = 1,
        random_seed: int | None = None,
        l2_membership: float = 0.0,
        l2_measurement: float = 0.0,
        min_cutpoint_gap: float = 1e-3,
        prediction_batch_size: int = 2048,
        lbfgs_history_size: int = 10,
        lbfgs_linesearch: str = "zoom",
        lbfgs_linesearch_init: str = "increase",
        lbfgs_maxls: int = 30,
        lbfgs_min_stepsize: float = 1e-6,
        lbfgs_max_stepsize: float = 1.0,
        class_ordering_items: Sequence[int | str] | None = None,
        class_ordering_item_weights: Sequence[float] | None = None,
    ) -> None:
        self.config = FitConfig(
            n_classes=n_classes,
            n_categories=n_categories,
            dtype=dtype,
            maxiter=maxiter,
            tolerance=tolerance,
            n_restarts=n_restarts,
            random_seed=random_seed,
            l2_membership=l2_membership,
            l2_measurement=l2_measurement,
            min_cutpoint_gap=min_cutpoint_gap,
            prediction_batch_size=prediction_batch_size,
            lbfgs_history_size=lbfgs_history_size,
            lbfgs_linesearch=lbfgs_linesearch,
            lbfgs_linesearch_init=lbfgs_linesearch_init,
            lbfgs_maxls=lbfgs_maxls,
            lbfgs_min_stepsize=lbfgs_min_stepsize,
            lbfgs_max_stepsize=lbfgs_max_stepsize,
        )
        self.class_ordering_items = (
            tuple(class_ordering_items) if class_ordering_items is not None else None
        )
        self.class_ordering_item_weights = (
            tuple(class_ordering_item_weights)
            if class_ordering_item_weights is not None
            else None
        )
        self.result_: FitResult | None = None
        self.fit_result_: FitResult | None = None
        self.params_: ModelParams | None = None
        self.dimensions_: ModelDimensions | None = None
        self.n_features_in_: int | None = None
        self.n_items_: int | None = None
        self.n_categories_: int | None = None
        self.converged_: bool | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.item_names_: tuple[str, ...] = ()
        self.category_labels_: tuple[str, ...] = ()
        self.class_labels_: tuple[str, ...] = ()
        self.class_order_: tuple[int, ...] = ()
        self.last_posterior_proba_: np.ndarray | None = None
        self.last_prediction_: np.ndarray | None = None

    def fit(self, Y: Any, X: Any | None = None) -> "OrdinalLCA":
        """Validate inputs, fit the model, and canonicalize class order."""

        item_names = self._infer_item_names(Y)
        feature_names = self._infer_feature_names(X)
        response, covariates, dimensions = validate_data(Y, X, self.config)
        self.dimensions_ = dimensions
        self.n_features_in_ = covariates.shape[1]
        self.n_items_ = response.shape[1]
        self.n_categories_ = self.config.n_categories
        self.item_names_ = item_names or tuple(
            f"item_{idx}" for idx in range(self.n_items_)
        )
        self.feature_names_ = feature_names or tuple(
            f"x{idx}" for idx in range(self.n_features_in_)
        )
        self.category_labels_ = tuple(str(idx) for idx in range(self.n_categories_))
        self.class_labels_ = tuple(
            f"class_{idx}" for idx in range(self.config.n_classes)
        )
        self.fit_result_ = fit_with_restarts(response, covariates, self.config)
        self.result_ = self.fit_result_
        self.params_ = self.fit_result_.params
        self.converged_ = self.fit_result_.converged
        self.canonicalize_classes(
            ordering_items=self.class_ordering_items,
            item_weights=self.class_ordering_item_weights,
        )
        return self

    def canonicalize_classes(
        self,
        ordering_items: Sequence[int | str] | None = None,
        item_weights: Sequence[float] | None = None,
    ) -> "OrdinalLCA":
        """Sort classes from lowest to highest expected response profile."""

        result = self._require_fit()
        params = result.params
        if self.config.n_classes == 1:
            self.class_order_ = (0,)
            return self

        expected = self._expected_item_score_values(params)
        item_indices = self._resolve_item_indices(ordering_items)
        weights = self._resolve_item_weights(item_weights, len(item_indices))
        scores = np.average(expected[:, item_indices], axis=1, weights=weights)
        order = self._canonical_order(scores, expected[:, item_indices])
        if np.array_equal(order, np.arange(self.config.n_classes)):
            self.class_order_ = tuple(int(idx) for idx in order)
            return self

        canonical_params = self._permute_params(params, order)
        self.params_ = canonical_params
        self.fit_result_ = replace(result, params=canonical_params)
        self.result_ = self.fit_result_
        self.class_order_ = tuple(int(idx) for idx in order)
        self.last_posterior_proba_ = None
        self.last_prediction_ = None
        return self

    def predict_prior_proba(
        self,
        X: Any,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Return prior class probabilities P(class | covariates)."""

        result = self._require_fit()
        covariates = self._prepare_prediction_X(X)
        outputs = []
        for X_batch in self._batch_rows(covariates, batch_size):
            log_probs = membership_log_probabilities(result.params, X_batch)
            outputs.append(np.exp(np.asarray(log_probs)))
        return np.vstack(outputs)

    def predict_posterior_proba(
        self,
        Y: Any,
        X: Any | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Return posterior class probabilities P(class | responses, covariates)."""

        result = self._require_fit()
        response, covariates = self._prepare_prediction_YX(Y, X)
        outputs = []
        for response_batch, X_batch in self._batch_response_covariates(
            response,
            covariates,
            batch_size,
        ):
            outputs.append(
                np.asarray(
                    posterior_responsibilities(
                        result.params,
                        response_batch,
                        X_batch,
                        min_cutpoint_gap=result.config.min_cutpoint_gap,
                    )
                )
            )
        posterior = np.vstack(outputs)
        self.last_posterior_proba_ = posterior
        return posterior

    def predict_class_proba(self, Y: Any, X: Any | None = None) -> np.ndarray:
        """Backward-compatible alias for posterior class probabilities."""

        return self.predict_posterior_proba(Y, X)

    def predict(self, Y: Any, X: Any | None = None) -> np.ndarray:
        """Return modal posterior class labels and retain posterior probabilities."""

        posterior = self.predict_posterior_proba(Y, X)
        labels = np.argmax(posterior, axis=1)
        self.last_prediction_ = labels
        return labels

    def score_samples(
        self,
        Y: Any,
        X: Any | None = None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Return respondent-level marginal log likelihoods."""

        result = self._require_fit()
        response, covariates = self._prepare_prediction_YX(Y, X)
        outputs = []
        for response_batch, X_batch in self._batch_response_covariates(
            response,
            covariates,
            batch_size,
        ):
            outputs.append(
                np.asarray(
                    marginal_log_likelihood_per_row(
                        result.params,
                        response_batch,
                        X_batch,
                        min_cutpoint_gap=result.config.min_cutpoint_gap,
                    )
                )
            )
        return np.concatenate(outputs)

    def score(self, Y: Any, X: Any | None = None) -> float:
        """Return mean marginal log likelihood."""

        return float(np.mean(self.score_samples(Y, X)))

    def item_response_probabilities(self) -> LabelledArray:
        """Return labelled K x J x C item response probabilities."""

        result = self._require_fit()
        values = self._item_response_probability_values(result.params)
        return LabelledArray(
            values=values,
            class_labels=self._class_labels(),
            item_labels=self._item_labels(),
            category_labels=self._category_labels(),
        )

    def expected_item_scores(self) -> LabelledArray:
        """Return labelled K x J expected category scores."""

        values = self._expected_item_score_values(self._require_fit().params)
        return LabelledArray(
            values=values,
            class_labels=self._class_labels(),
            item_labels=self._item_labels(),
        )

    def membership_coefficients(self, reference_class: int | str = 0) -> pd.DataFrame:
        """Return class membership coefficients versus a reference class."""

        result = self._require_fit()
        ref_idx = self._resolve_class_index(reference_class)
        H = np.asarray(
            helmert_basis(result.config.n_classes, dtype=result.config.dtype)
        )
        full = np.asarray(decode_membership_coefficients(result.params.A, H))
        contrasts = full - full[:, [ref_idx]]
        return pd.DataFrame(
            contrasts,
            index=pd.Index(("intercept",) + self._feature_labels(), name="term"),
            columns=pd.Index(self._class_labels(), name="class"),
        )

    def class_proportions(self, Y: Any, X: Any | None = None) -> np.ndarray:
        """Return mean posterior class memberships."""

        posterior = self.predict_posterior_proba(Y, X)
        return posterior.mean(axis=0)

    def diagnostics(
        self,
        Y: Any,
        X: Any | None = None,
        batch_size: int | None = None,
    ) -> DiagnosticsResult:
        """Return prediction and convergence diagnostics."""

        result = self._require_fit()
        posterior = self.predict_posterior_proba(Y, X, batch_size=batch_size)
        log_likelihoods = self.score_samples(Y, X, batch_size=batch_size)
        class_proportions = posterior.mean(axis=0)
        max_posterior = np.max(posterior, axis=1)
        restart_table = self._restart_table(result)
        gradient_norm = self._selected_gradient_norm(result)
        warnings = self._diagnostic_warnings(class_proportions, max_posterior)
        return DiagnosticsResult(
            class_proportions=class_proportions,
            minimum_effective_class_size=float(
                np.min(class_proportions) * posterior.shape[0]
            ),
            average_maximum_posterior_probability=float(np.mean(max_posterior)),
            normalized_classification_entropy=normalized_entropy(posterior),
            item_profiles=self.expected_item_scores(),
            item_response_probabilities=self.item_response_probabilities(),
            restart_table=restart_table,
            converged=result.converged,
            convergence_information={
                "message": result.message,
                "objective_value": result.objective_value,
                "n_iter": result.n_iter,
            },
            gradient_norm=gradient_norm,
            raw_log_likelihood=float(np.sum(log_likelihoods)),
            warnings=warnings,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable numerical model state."""

        result = self._require_fit()
        params = result.params
        return {
            "format_version": 1,
            "config": self._config_to_dict(),
            "dimensions": {
                "n_samples": result.dimensions.n_samples,
                "n_items": result.dimensions.n_items,
                "n_covariates": result.dimensions.n_covariates,
                "n_classes": result.dimensions.n_classes,
                "n_categories": result.dimensions.n_categories,
            },
            "params": {
                "A": np.asarray(params.A).tolist(),
                "D": np.asarray(params.D).tolist(),
                "cutpoint_base": np.asarray(params.cutpoint_base).tolist(),
                "cutpoint_gap_raw": np.asarray(params.cutpoint_gap_raw).tolist(),
            },
            "fit_result": {
                "objective_value": result.objective_value,
                "converged": result.converged,
                "n_iter": result.n_iter,
                "total_log_likelihood": result.total_log_likelihood,
                "mean_log_likelihood": result.mean_log_likelihood,
                "message": result.message,
                "restarts": [
                    self._restart_to_dict(restart) for restart in result.restarts
                ],
            },
            "metadata": {
                "feature_names": self._feature_labels(),
                "item_names": self._item_labels(),
                "category_labels": self._category_labels(),
                "class_labels": self._class_labels(),
                "class_order": self.class_order_,
            },
        }

    def save(self, path: str | Path) -> None:
        """Save numerical parameters and metadata as JSON."""

        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> "OrdinalLCA":
        """Load an estimator from a JSON-compatible numerical state."""

        config = dict(state["config"])
        model = cls(**config)
        dimensions = ModelDimensions(**state["dimensions"])
        dtype = np.dtype(config["dtype"])
        n_contrasts = dimensions.n_class_contrasts
        params = ModelParams(
            A=np.asarray(state["params"]["A"], dtype=dtype).reshape(
                dimensions.n_membership_features,
                n_contrasts,
            ),
            D=np.asarray(state["params"]["D"], dtype=dtype).reshape(
                n_contrasts,
                dimensions.n_items,
            ),
            cutpoint_base=np.asarray(
                state["params"]["cutpoint_base"],
                dtype=dtype,
            ).reshape(dimensions.n_items),
            cutpoint_gap_raw=np.asarray(
                state["params"]["cutpoint_gap_raw"],
                dtype=dtype,
            ).reshape(dimensions.n_items, max(dimensions.n_categories - 2, 0)),
        )
        fit_state = state["fit_result"]
        restarts = tuple(
            RestartResult(**restart) for restart in fit_state.get("restarts", ())
        )
        fit_result = FitResult(
            params=params,
            config=model.config,
            dimensions=dimensions,
            objective_value=float(fit_state["objective_value"]),
            converged=bool(fit_state["converged"]),
            n_iter=int(fit_state["n_iter"]),
            restarts=restarts,
            total_log_likelihood=float(fit_state["total_log_likelihood"]),
            mean_log_likelihood=float(fit_state["mean_log_likelihood"]),
            message=str(fit_state.get("message", "")),
        )
        metadata = state.get("metadata", {})
        model.fit_result_ = fit_result
        model.result_ = fit_result
        model.params_ = params
        model.dimensions_ = dimensions
        model.n_features_in_ = dimensions.n_covariates
        model.n_items_ = dimensions.n_items
        model.n_categories_ = dimensions.n_categories
        model.converged_ = fit_result.converged
        model.feature_names_ = tuple(metadata.get("feature_names", ()))
        model.item_names_ = tuple(metadata.get("item_names", ()))
        model.category_labels_ = tuple(metadata.get("category_labels", ()))
        model.class_labels_ = tuple(metadata.get("class_labels", ()))
        model.class_order_ = tuple(
            metadata.get("class_order", range(dimensions.n_classes))
        )
        return model

    @classmethod
    def load(cls, path: str | Path) -> "OrdinalLCA":
        """Load an estimator saved with ``save``."""

        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor parameters for sklearn-style tooling."""

        del deep
        return self._config_to_dict() | {
            "class_ordering_items": self.class_ordering_items,
            "class_ordering_item_weights": self.class_ordering_item_weights,
        }

    def set_params(self, **params: Any) -> "OrdinalLCA":
        """Set constructor parameters and clear fitted state."""

        current = self.get_params()
        unknown = set(params) - set(current)
        if unknown:
            msg = f"Unknown parameter(s): {sorted(unknown)}"
            raise ValueError(msg)
        current.update(params)
        class_ordering_items = current.pop("class_ordering_items")
        class_ordering_item_weights = current.pop("class_ordering_item_weights")
        self.config = FitConfig(**current)
        self.class_ordering_items = class_ordering_items
        self.class_ordering_item_weights = class_ordering_item_weights
        self._clear_fit_state()
        return self

    def _require_fit(self) -> FitResult:
        if self.fit_result_ is None:
            msg = "This OrdinalLCA instance is not fitted yet."
            raise NotFittedError(msg)
        return self.fit_result_

    def _clear_fit_state(self) -> None:
        self.result_ = None
        self.fit_result_ = None
        self.params_ = None
        self.dimensions_ = None
        self.n_features_in_ = None
        self.n_items_ = None
        self.n_categories_ = None
        self.converged_ = None
        self.feature_names_ = ()
        self.item_names_ = ()
        self.category_labels_ = ()
        self.class_labels_ = ()
        self.class_order_ = ()
        self.last_posterior_proba_ = None
        self.last_prediction_ = None

    def _prepare_prediction_X(self, X: Any) -> np.ndarray:
        result = self._require_fit()
        if X is None:
            msg = "X is required so the number of prediction rows is known"
            raise ValueError(msg)
        covariates = as_2d_covariate_array(
            X,
            n_samples=np.asarray(X).shape[0],
            dtype=result.config.dtype,
        )
        if covariates.shape[1] != result.dimensions.n_covariates:
            msg = (
                f"X has {covariates.shape[1]} columns, expected "
                f"{result.dimensions.n_covariates}"
            )
            raise ValueError(msg)
        return covariates

    def _prepare_prediction_YX(
        self, Y: Any, X: Any | None
    ) -> tuple[np.ndarray, np.ndarray]:
        result = self._require_fit()
        response, covariates, dimensions = validate_data(Y, X, result.config)
        if dimensions.n_items != result.dimensions.n_items:
            msg = f"Y has {dimensions.n_items} items, expected {result.dimensions.n_items}"
            raise ValueError(msg)
        if dimensions.n_covariates != result.dimensions.n_covariates:
            msg = (
                f"X has {dimensions.n_covariates} columns, expected "
                f"{result.dimensions.n_covariates}"
            )
            raise ValueError(msg)
        return response, covariates

    def _batch_rows(
        self,
        X: np.ndarray,
        batch_size: int | None,
    ):
        size = self._prediction_batch_size(batch_size)
        for start in range(0, X.shape[0], size):
            yield X[start : start + size]

    def _batch_response_covariates(
        self,
        Y: np.ndarray,
        X: np.ndarray,
        batch_size: int | None,
    ):
        size = self._prediction_batch_size(batch_size)
        for start in range(0, Y.shape[0], size):
            yield Y[start : start + size], X[start : start + size]

    def _prediction_batch_size(self, batch_size: int | None) -> int:
        size = self.config.prediction_batch_size if batch_size is None else batch_size
        if size < 1:
            msg = "batch_size must be at least 1"
            raise ValueError(msg)
        return int(size)

    def _item_response_probability_values(self, params: ModelParams) -> np.ndarray:
        result = self._require_fit()
        eta = class_locations(
            params,
            result.config.n_classes,
            result.config.dtype,
        )
        cutpoints = cutpoints_from_params(params, result.config.min_cutpoint_gap)
        return np.exp(np.asarray(ordered_logistic_log_probs(eta, cutpoints)))

    def _expected_item_score_values(self, params: ModelParams) -> np.ndarray:
        probabilities = self._item_response_probability_values(params)
        category_scores = np.arange(probabilities.shape[2], dtype=probabilities.dtype)
        return probabilities @ category_scores

    def _permute_params(self, params: ModelParams, order: np.ndarray) -> ModelParams:
        result = self._require_fit()
        dtype = result.config.dtype
        H = np.asarray(helmert_basis(result.config.n_classes, dtype=dtype))
        eta = np.asarray(class_locations(params, result.config.n_classes, dtype))
        full_coefficients = np.asarray(decode_membership_coefficients(params.A, H))
        eta_permuted = eta[order, :]
        coefficients_permuted = full_coefficients[:, order]
        D = H.T @ eta_permuted
        A = coefficients_permuted @ H
        canonical = ModelParams(
            A=np.ascontiguousarray(A, dtype=dtype),
            D=np.ascontiguousarray(D, dtype=dtype),
            cutpoint_base=np.ascontiguousarray(params.cutpoint_base, dtype=dtype),
            cutpoint_gap_raw=np.ascontiguousarray(params.cutpoint_gap_raw, dtype=dtype),
        )
        canonical.validate(result.dimensions)
        return canonical

    def _resolve_item_indices(self, items: Sequence[int | str] | None) -> np.ndarray:
        n_items = self._require_fit().dimensions.n_items
        if items is None:
            return np.arange(n_items)
        resolved = []
        item_labels = self._item_labels()
        for item in items:
            if isinstance(item, str):
                if item not in item_labels:
                    msg = f"Unknown ordering item: {item!r}"
                    raise ValueError(msg)
                resolved.append(item_labels.index(item))
            else:
                item_idx = int(item)
                if item_idx < 0 or item_idx >= n_items:
                    msg = f"Ordering item index {item_idx} is out of bounds"
                    raise ValueError(msg)
                resolved.append(item_idx)
        if not resolved:
            msg = "At least one ordering item is required"
            raise ValueError(msg)
        return np.asarray(resolved, dtype=np.int64)

    @staticmethod
    def _resolve_item_weights(
        weights: Sequence[float] | None,
        n_items: int,
    ) -> np.ndarray | None:
        if weights is None:
            return None
        array = np.asarray(weights, dtype=float)
        if array.shape != (n_items,):
            msg = "item_weights must have one value per ordering item"
            raise ValueError(msg)
        if not np.all(np.isfinite(array)) or np.allclose(array.sum(), 0.0):
            msg = "item_weights must be finite and not sum to zero"
            raise ValueError(msg)
        return array

    @staticmethod
    def _canonical_order(scores: np.ndarray, expected_subset: np.ndarray) -> np.ndarray:
        rounded_scores = np.round(scores / _CANONICAL_TIE_TOL).astype(np.int64)
        rounded_profile = np.round(expected_subset / _CANONICAL_TIE_TOL).astype(
            np.int64
        )
        keys = [np.arange(scores.shape[0])]
        keys.extend(
            rounded_profile[:, idx] for idx in reversed(range(rounded_profile.shape[1]))
        )
        keys.append(rounded_scores)
        return np.lexsort(tuple(keys))

    def _resolve_class_index(self, reference_class: int | str) -> int:
        labels = self._class_labels()
        if isinstance(reference_class, str):
            if reference_class not in labels:
                msg = f"Unknown reference class: {reference_class!r}"
                raise ValueError(msg)
            return labels.index(reference_class)
        class_idx = int(reference_class)
        if class_idx < 0 or class_idx >= len(labels):
            msg = f"reference_class index {class_idx} is out of bounds"
            raise ValueError(msg)
        return class_idx

    def _diagnostic_warnings(
        self,
        class_proportions: np.ndarray,
        max_posterior: np.ndarray,
    ) -> tuple[str, ...]:
        warnings = []
        n_rows = max_posterior.shape[0]
        min_size = np.min(class_proportions) * n_rows
        if min_size < 5 or np.min(class_proportions) < 0.01:
            warnings.append("One or more classes have very small effective size.")
        if np.mean(max_posterior) < 0.70:
            warnings.append("Posterior class assignments are poorly separated.")
        if not self._require_fit().converged:
            warnings.append("The selected optimization result did not converge.")
        return tuple(warnings)

    def _restart_table(self, result: FitResult) -> pd.DataFrame:
        rows = []
        for restart in result.restarts:
            rows.append(
                {
                    "seed": restart.seed,
                    "initialization_objective": restart.initialization_objective,
                    "final_objective": restart.final_objective,
                    "total_log_likelihood": restart.total_log_likelihood,
                    "mean_log_likelihood": restart.mean_log_likelihood,
                    "converged": restart.converged,
                    "optimizer_status": restart.optimizer_status,
                    "iterations": restart.iterations,
                    "gradient_norm": restart.gradient_norm,
                    "nan_or_inf_occurred": restart.nan_or_inf_occurred,
                    "effective_class_proportions": restart.effective_class_proportions,
                }
            )
        return pd.DataFrame(rows)

    def _selected_gradient_norm(self, result: FitResult) -> float:
        for restart in result.restarts:
            if restart.params is result.params or np.isclose(
                restart.final_objective,
                result.objective_value,
            ):
                return float(restart.gradient_norm)
        return float("nan")

    def _config_to_dict(self) -> dict[str, Any]:
        return {
            "n_classes": self.config.n_classes,
            "n_categories": self.config.n_categories,
            "dtype": str(np.dtype(self.config.dtype)),
            "maxiter": self.config.maxiter,
            "tolerance": self.config.tolerance,
            "n_restarts": self.config.n_restarts,
            "random_seed": self.config.random_seed,
            "l2_membership": self.config.l2_membership,
            "l2_measurement": self.config.l2_measurement,
            "min_cutpoint_gap": self.config.min_cutpoint_gap,
            "prediction_batch_size": self.config.prediction_batch_size,
            "lbfgs_history_size": self.config.lbfgs_history_size,
            "lbfgs_linesearch": self.config.lbfgs_linesearch,
            "lbfgs_linesearch_init": self.config.lbfgs_linesearch_init,
            "lbfgs_maxls": self.config.lbfgs_maxls,
            "lbfgs_min_stepsize": self.config.lbfgs_min_stepsize,
            "lbfgs_max_stepsize": self.config.lbfgs_max_stepsize,
        }

    @staticmethod
    def _restart_to_dict(restart: RestartResult) -> dict[str, Any]:
        return {
            "seed": restart.seed,
            "success": restart.success,
            "objective_value": restart.objective_value,
            "params": None,
            "n_iter": restart.n_iter,
            "message": restart.message,
            "initialization_objective": restart.initialization_objective,
            "final_objective": restart.final_objective,
            "total_log_likelihood": restart.total_log_likelihood,
            "mean_log_likelihood": restart.mean_log_likelihood,
            "converged": restart.converged,
            "optimizer_status": restart.optimizer_status,
            "iterations": restart.iterations,
            "gradient_norm": restart.gradient_norm,
            "nan_or_inf_occurred": restart.nan_or_inf_occurred,
            "effective_class_proportions": tuple(restart.effective_class_proportions),
        }

    @staticmethod
    def _infer_item_names(Y: Any) -> tuple[str, ...]:
        if isinstance(Y, pd.DataFrame):
            return tuple(str(column) for column in Y.columns)
        return ()

    @staticmethod
    def _infer_feature_names(X: Any) -> tuple[str, ...]:
        if isinstance(X, pd.DataFrame):
            return tuple(str(column) for column in X.columns)
        return ()

    def _class_labels(self) -> tuple[str, ...]:
        if self.class_labels_:
            return self.class_labels_
        return tuple(
            f"class_{idx}" for idx in range(self._require_fit().config.n_classes)
        )

    def _item_labels(self) -> tuple[str, ...]:
        if self.item_names_:
            return self.item_names_
        return tuple(
            f"item_{idx}" for idx in range(self._require_fit().dimensions.n_items)
        )

    def _feature_labels(self) -> tuple[str, ...]:
        if self.feature_names_:
            return self.feature_names_
        return tuple(
            f"x{idx}" for idx in range(self._require_fit().dimensions.n_covariates)
        )

    def _category_labels(self) -> tuple[str, ...]:
        if self.category_labels_:
            return self.category_labels_
        return tuple(str(idx) for idx in range(self._require_fit().config.n_categories))
