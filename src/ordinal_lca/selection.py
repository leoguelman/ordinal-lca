"""Model selection helpers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ordinal_lca.model import OrdinalLCA
from ordinal_lca.types import ModelDimensions


_CONTROLLED_MODEL_KWARGS = {
    "n_classes",
    "n_categories",
    "n_restarts",
    "random_seed",
}


@dataclass(frozen=True)
class GridSearchFit:
    """Machine-readable record for one attempted K/stage fit."""

    n_classes: int
    stage: str
    model: Any | None
    fit_result: Any | None
    success: bool
    error_message: str = ""


@dataclass(frozen=True)
class ClassGridResult:
    """Result returned by :func:`fit_class_grid`."""

    table: pd.DataFrame
    fits: tuple[GridSearchFit, ...]
    train_indices: np.ndarray
    validation_indices: np.ndarray
    recommended_k: int | None
    recommended_stage: str | None
    selection_rule: str
    approximate_information_criteria: bool

    @property
    def successful_fits(self) -> tuple[GridSearchFit, ...]:
        """Fits that completed without raising and produced a fitted model."""

        return tuple(fit for fit in self.fits if fit.success)


def count_free_parameters(dimensions: ModelDimensions) -> int:
    """Count free parameters for the shared-cutpoint MVP specification.

    The count is ``q = (K - 1) * (P + 1 + J) + J * (C - 1)``.
    """

    membership = dimensions.n_membership_features * dimensions.n_class_contrasts
    measurement = dimensions.n_class_contrasts * dimensions.n_items
    cutpoints = dimensions.n_items * (dimensions.n_categories - 1)
    return membership + measurement + cutpoints


def information_criteria(
    log_likelihood: float,
    n_parameters: int,
    n_samples: int,
) -> dict[str, float]:
    """Return AIC and BIC for a fitted model."""

    if n_parameters < 0:
        msg = "n_parameters must be non-negative"
        raise ValueError(msg)
    if n_samples < 1:
        msg = "n_samples must be at least 1"
        raise ValueError(msg)
    return {
        "aic": 2.0 * n_parameters - 2.0 * log_likelihood,
        "bic": n_parameters * math.log(n_samples) - 2.0 * log_likelihood,
    }


def fit_class_grid(
    Y: Any,
    X: Any | None,
    k_values: Iterable[int],
    *,
    n_categories: int,
    validation_fraction: float = 0.2,
    random_seed: int | None = None,
    screening_restarts: int = 2,
    finalist_k_values: Iterable[int] | None = None,
    n_finalists: int = 0,
    finalist_restarts: int | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    min_class_proportion: float = 0.01,
    min_profile_distance: float = 0.05,
    restart_stability_tolerance: float = 1e-3,
) -> ClassGridResult:
    """Fit an ordinal LCA class-count grid using one shared validation split.

    The returned table contains every attempted screening and finalist refit.
    The recommendation rule does not select by entropy alone. It ranks the
    latest usable fit for each K by convergence, restart stability, BIC,
    validation log likelihood, absence of negligible classes, and distinct item
    profiles.
    """

    k_tuple = _normalize_k_values(k_values)
    kwargs = _normalize_model_kwargs(model_kwargs)
    if screening_restarts < 1:
        msg = "screening_restarts must be at least 1"
        raise ValueError(msg)
    if n_finalists < 0:
        msg = "n_finalists must be non-negative"
        raise ValueError(msg)
    if finalist_restarts is not None and finalist_restarts < 1:
        msg = "finalist_restarts must be at least 1 when provided"
        raise ValueError(msg)
    if not 0.0 < min_class_proportion < 1.0:
        msg = "min_class_proportion must be in (0, 1)"
        raise ValueError(msg)
    if min_profile_distance < 0:
        msg = "min_profile_distance must be non-negative"
        raise ValueError(msg)
    if restart_stability_tolerance < 0:
        msg = "restart_stability_tolerance must be non-negative"
        raise ValueError(msg)

    n_samples = _n_rows(Y)
    if X is not None and _n_rows(X) != n_samples:
        msg = "X and Y must have the same number of rows"
        raise ValueError(msg)
    train_indices, validation_indices = _train_validation_split(
        n_samples,
        validation_fraction,
        random_seed,
    )
    Y_train = _take_rows(Y, train_indices)
    Y_validation = _take_rows(Y, validation_indices)
    X_train = None if X is None else _take_rows(X, train_indices)
    X_validation = None if X is None else _take_rows(X, validation_indices)

    penalties_used = (
        float(kwargs.get("l2_membership", 0.0)) > 0.0
        or float(kwargs.get("l2_measurement", 0.0)) > 0.0
    )
    fits: list[GridSearchFit] = []

    for position, n_classes in enumerate(k_tuple):
        fits.append(
            _fit_one_candidate(
                Y_train=Y_train,
                X_train=X_train,
                Y_validation=Y_validation,
                X_validation=X_validation,
                n_classes=n_classes,
                n_categories=n_categories,
                n_restarts=screening_restarts,
                random_seed=_candidate_seed(random_seed, position, stage_offset=0),
                model_kwargs=kwargs,
                stage="screening",
            )
        )

    screening_table = _build_table(
        fits=fits,
        n_train=train_indices.size,
        penalties_used=penalties_used,
        min_class_proportion=min_class_proportion,
        min_profile_distance=min_profile_distance,
        restart_stability_tolerance=restart_stability_tolerance,
    )
    finalists = _resolve_finalist_k_values(
        screening_table,
        explicit=finalist_k_values,
        n_finalists=n_finalists,
        finalist_restarts=finalist_restarts,
        screening_restarts=screening_restarts,
    )
    for position, n_classes in enumerate(finalists):
        fits.append(
            _fit_one_candidate(
                Y_train=Y_train,
                X_train=X_train,
                Y_validation=Y_validation,
                X_validation=X_validation,
                n_classes=n_classes,
                n_categories=n_categories,
                n_restarts=int(finalist_restarts),
                random_seed=_candidate_seed(
                    random_seed,
                    position,
                    stage_offset=100_000,
                ),
                model_kwargs=kwargs,
                stage="finalist",
            )
        )

    table = _build_table(
        fits=fits,
        n_train=train_indices.size,
        penalties_used=penalties_used,
        min_class_proportion=min_class_proportion,
        min_profile_distance=min_profile_distance,
        restart_stability_tolerance=restart_stability_tolerance,
    )
    recommended = _recommended_row(table)
    return ClassGridResult(
        table=table,
        fits=tuple(fits),
        train_indices=train_indices,
        validation_indices=validation_indices,
        recommended_k=(None if recommended is None else int(recommended["K"])),
        recommended_stage=(None if recommended is None else str(recommended["stage"])),
        selection_rule=(
            "Rank latest usable fits by convergence, restart stability, BIC, "
            "validation mean log likelihood, absence of negligible classes, "
            "and distinct item profiles; entropy is diagnostic only."
        ),
        approximate_information_criteria=penalties_used,
    )


def _fit_one_candidate(
    *,
    Y_train: Any,
    X_train: Any | None,
    Y_validation: Any,
    X_validation: Any | None,
    n_classes: int,
    n_categories: int,
    n_restarts: int,
    random_seed: int | None,
    model_kwargs: Mapping[str, Any],
    stage: str,
) -> GridSearchFit:
    try:
        model = OrdinalLCA(
            n_classes=n_classes,
            n_categories=n_categories,
            n_restarts=n_restarts,
            random_seed=random_seed,
            **model_kwargs,
        )
        model.fit(Y_train, X_train)
        # Cache split-dependent metrics while the fit is still local to this
        # candidate. They are intentionally not estimator public state.
        model._selection_validation_mean_log_likelihood = model.score(  # noqa: SLF001
            Y_validation,
            X_validation,
        )
        model._selection_training_diagnostics = model.diagnostics(  # noqa: SLF001
            Y_train,
            X_train,
        )
        return GridSearchFit(
            n_classes=n_classes,
            stage=stage,
            model=model,
            fit_result=getattr(model, "fit_result_", None),
            success=True,
        )
    except Exception as exc:  # pragma: no cover - specific failures tested.
        return GridSearchFit(
            n_classes=n_classes,
            stage=stage,
            model=None,
            fit_result=None,
            success=False,
            error_message=f"{type(exc).__name__}: {exc}",
        )


def _build_table(
    *,
    fits: Sequence[GridSearchFit],
    n_train: int,
    penalties_used: bool,
    min_class_proportion: float,
    min_profile_distance: float,
    restart_stability_tolerance: float,
) -> pd.DataFrame:
    rows = []
    for attempt_index, fit in enumerate(fits):
        rows.append(
            _row_from_fit(
                fit,
                attempt_index=attempt_index,
                n_train=n_train,
                penalties_used=penalties_used,
                min_class_proportion=min_class_proportion,
                min_profile_distance=min_profile_distance,
                restart_stability_tolerance=restart_stability_tolerance,
            )
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table = _add_selection_columns(table)
    return _sort_result_table(table)


def _row_from_fit(
    fit: GridSearchFit,
    *,
    attempt_index: int,
    n_train: int,
    penalties_used: bool,
    min_class_proportion: float,
    min_profile_distance: float,
    restart_stability_tolerance: float,
) -> dict[str, Any]:
    base = {
        "K": fit.n_classes,
        "stage": fit.stage,
        "attempt_index": attempt_index,
        "q": np.nan,
        "training_total_log_likelihood": np.nan,
        "validation_mean_log_likelihood": np.nan,
        "AIC": np.nan,
        "BIC": np.nan,
        "information_criteria_label": (
            "approximate penalized-fit information criteria"
            if penalties_used
            else "information criteria"
        ),
        "converged": False,
        "gradient_norm": np.nan,
        "minimum_posterior_class_proportion": np.nan,
        "mean_maximum_posterior_probability": np.nan,
        "normalized_entropy": np.nan,
        "successful_restarts": 0,
        "best_restart_log_likelihood_gap": np.nan,
        "minimum_profile_distance": np.nan,
        "negligible_class": True,
        "poorly_distinct_profiles": True,
        "restart_stable": False,
        "fit_success": fit.success,
        "error_message": fit.error_message,
    }
    if not fit.success or fit.model is None or fit.fit_result is None:
        return base

    model = fit.model
    result = fit.fit_result
    dimensions = result.dimensions
    q = count_free_parameters(dimensions)
    criteria = information_criteria(result.total_log_likelihood, q, n_train)
    diagnostics = _safe_diagnostics(model)
    class_proportions = _diagnostic_value(
        diagnostics,
        "class_proportions",
        default=np.full(fit.n_classes, np.nan),
    )
    min_class_prop = float(np.nanmin(class_proportions))
    mean_max = float(
        _diagnostic_value(
            diagnostics,
            "average_maximum_posterior_probability",
            default=np.nan,
        )
    )
    entropy = float(
        _diagnostic_value(
            diagnostics,
            "normalized_classification_entropy",
            default=np.nan,
        )
    )
    gradient_norm = _selected_gradient_norm(result)
    successful_restarts = _successful_restart_count(result)
    restart_gap = _best_restart_log_likelihood_gap(result)
    profile_distance = _minimum_profile_distance(model)
    validation_mean_ll = float(
        getattr(model, "_selection_validation_mean_log_likelihood", np.nan)
    )

    base.update(
        {
            "q": q,
            "training_total_log_likelihood": float(result.total_log_likelihood),
            "validation_mean_log_likelihood": validation_mean_ll,
            "AIC": criteria["aic"],
            "BIC": criteria["bic"],
            "converged": bool(result.converged),
            "gradient_norm": gradient_norm,
            "minimum_posterior_class_proportion": min_class_prop,
            "mean_maximum_posterior_probability": mean_max,
            "normalized_entropy": entropy,
            "successful_restarts": successful_restarts,
            "best_restart_log_likelihood_gap": restart_gap,
            "minimum_profile_distance": profile_distance,
            "negligible_class": (
                not np.isfinite(min_class_prop) or min_class_prop < min_class_proportion
            ),
            "poorly_distinct_profiles": (
                not np.isfinite(profile_distance)
                or profile_distance < min_profile_distance
            ),
            "restart_stable": (
                successful_restarts < 2
                or (
                    np.isfinite(restart_gap)
                    and restart_gap <= restart_stability_tolerance
                )
            ),
        }
    )
    return base


def _safe_diagnostics(model: Any) -> Any:
    diagnostics = getattr(model, "_selection_training_diagnostics", None)
    if diagnostics is not None:
        return diagnostics
    return SimpleNamespace()


def _add_selection_columns(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    rank_frame = table.copy()
    rank_frame["_failed_rank"] = (~rank_frame["fit_success"]).astype(int)
    rank_frame["_unconverged_rank"] = (~rank_frame["converged"]).astype(int)
    rank_frame["_unstable_rank"] = (~rank_frame["restart_stable"]).astype(int)
    rank_frame["_bic_rank_value"] = rank_frame["BIC"].where(
        np.isfinite(rank_frame["BIC"]),
        np.inf,
    )
    rank_frame["_validation_rank_value"] = -rank_frame[
        "validation_mean_log_likelihood"
    ].where(np.isfinite(rank_frame["validation_mean_log_likelihood"]), -np.inf)
    rank_frame["_negligible_rank"] = rank_frame["negligible_class"].astype(int)
    rank_frame["_profile_rank"] = rank_frame["poorly_distinct_profiles"].astype(int)
    rank_frame["_profile_distance_rank"] = -rank_frame[
        "minimum_profile_distance"
    ].where(np.isfinite(rank_frame["minimum_profile_distance"]), -np.inf)
    rank_frame["_restart_count_rank"] = -rank_frame["successful_restarts"]
    sorted_index = rank_frame.sort_values(
        by=[
            "_failed_rank",
            "_unconverged_rank",
            "_unstable_rank",
            "_bic_rank_value",
            "_validation_rank_value",
            "_negligible_rank",
            "_profile_rank",
            "_profile_distance_rank",
            "_restart_count_rank",
            "K",
            "attempt_index",
        ],
        kind="mergesort",
    ).index
    ranks = pd.Series(np.arange(1, len(table) + 1), index=sorted_index)
    table["selection_rank"] = ranks.astype(int)
    return table


def _sort_result_table(table: pd.DataFrame) -> pd.DataFrame:
    return table.sort_values(
        by=["selection_rank", "K", "stage", "attempt_index"],
        kind="mergesort",
    ).reset_index(drop=True)


def _recommended_row(table: pd.DataFrame) -> pd.Series | None:
    if table.empty:
        return None
    successful = table[table["fit_success"]]
    if successful.empty:
        return None
    latest = (
        successful.sort_values("attempt_index", kind="mergesort")
        .groupby("K", as_index=False, sort=False)
        .tail(1)
    )
    latest = _add_selection_columns(latest)
    latest = _sort_result_table(latest)
    if latest.empty:
        return None
    return latest.iloc[0]


def _resolve_finalist_k_values(
    screening_table: pd.DataFrame,
    *,
    explicit: Iterable[int] | None,
    n_finalists: int,
    finalist_restarts: int | None,
    screening_restarts: int,
) -> tuple[int, ...]:
    if finalist_restarts is None or finalist_restarts <= screening_restarts:
        return ()
    finalists: list[int] = []
    if explicit is not None:
        finalists.extend(_normalize_k_values(explicit))
    if n_finalists:
        successful = screening_table[screening_table["fit_success"]]
        for n_classes in successful["K"].tolist():
            if int(n_classes) not in finalists:
                finalists.append(int(n_classes))
            if len(finalists) >= n_finalists:
                break
    return tuple(finalists)


def _normalize_k_values(k_values: Iterable[int]) -> tuple[int, ...]:
    normalized = tuple(int(k) for k in k_values)
    if not normalized:
        msg = "k_values must contain at least one class count"
        raise ValueError(msg)
    if any(k < 1 for k in normalized):
        msg = "All K values must be at least 1"
        raise ValueError(msg)
    if len(set(normalized)) != len(normalized):
        msg = "k_values must not contain duplicates"
        raise ValueError(msg)
    return normalized


def _normalize_model_kwargs(
    model_kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    kwargs = dict(model_kwargs or {})
    controlled = sorted(set(kwargs) & _CONTROLLED_MODEL_KWARGS)
    if controlled:
        msg = (
            "model_kwargs must not include grid-controlled arguments: " f"{controlled}"
        )
        raise ValueError(msg)
    return kwargs


def _n_rows(data: Any) -> int:
    try:
        return int(len(data))
    except TypeError as exc:
        msg = "Y and X must be row-indexable data structures"
        raise ValueError(msg) from exc


def _train_validation_split(
    n_samples: int,
    validation_fraction: float,
    random_seed: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    if n_samples < 2:
        msg = "At least two rows are required for a train/validation split"
        raise ValueError(msg)
    if not 0.0 < validation_fraction < 1.0:
        msg = "validation_fraction must be in (0, 1)"
        raise ValueError(msg)
    n_validation = int(round(n_samples * validation_fraction))
    n_validation = min(max(n_validation, 1), n_samples - 1)
    rng = np.random.default_rng(random_seed)
    validation_indices = np.sort(
        rng.choice(n_samples, size=n_validation, replace=False)
    )
    validation_mask = np.zeros(n_samples, dtype=bool)
    validation_mask[validation_indices] = True
    train_indices = np.flatnonzero(~validation_mask)
    return train_indices, validation_indices


def _take_rows(data: Any, indices: np.ndarray) -> Any:
    if hasattr(data, "iloc"):
        return data.iloc[indices]
    return np.asarray(data)[indices]


def _candidate_seed(
    random_seed: int | None,
    position: int,
    *,
    stage_offset: int,
) -> int | None:
    if random_seed is None:
        return None
    return int(random_seed + stage_offset + position)


def _diagnostic_value(diagnostics: Any, name: str, *, default: Any) -> Any:
    return getattr(diagnostics, name, default)


def _selected_gradient_norm(result: Any) -> float:
    restarts = tuple(getattr(result, "restarts", ()))
    objective = float(getattr(result, "objective_value", np.nan))
    for restart in restarts:
        if np.isfinite(objective) and np.isclose(
            getattr(restart, "final_objective", np.nan),
            objective,
        ):
            return float(getattr(restart, "gradient_norm", np.nan))
    return float("nan")


def _successful_restart_count(result: Any) -> int:
    return sum(
        1
        for restart in getattr(result, "restarts", ())
        if bool(getattr(restart, "converged", False))
        and np.isfinite(getattr(restart, "total_log_likelihood", np.nan))
    )


def _best_restart_log_likelihood_gap(result: Any) -> float:
    likelihoods = sorted(
        (
            float(getattr(restart, "total_log_likelihood", np.nan))
            for restart in getattr(result, "restarts", ())
            if np.isfinite(getattr(restart, "total_log_likelihood", np.nan))
        ),
        reverse=True,
    )
    if len(likelihoods) < 2:
        return float("nan")
    return float(likelihoods[0] - likelihoods[1])


def _minimum_profile_distance(model: Any) -> float:
    if getattr(model, "config", None) is not None and model.config.n_classes == 1:
        return float("inf")
    try:
        profiles = np.asarray(model.expected_item_scores().values)
    except Exception:
        return float("nan")
    if profiles.shape[0] < 2:
        return float("inf")
    distances = []
    for first in range(profiles.shape[0] - 1):
        for second in range(first + 1, profiles.shape[0]):
            distances.append(float(np.mean(np.abs(profiles[first] - profiles[second]))))
    return min(distances) if distances else float("inf")
