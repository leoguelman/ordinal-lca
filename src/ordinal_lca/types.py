"""Typed containers for ordinal latent class regression."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from jax import config as jax_config

jax_config.update("jax_enable_x64", True)

from jax.tree_util import register_pytree_node_class
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating[Any]]
IntArray = NDArray[np.integer[Any]]


def _normalize_dtype(dtype: str | np.dtype[Any]) -> np.dtype[Any]:
    normalized = np.dtype(dtype)
    if normalized not in (np.dtype("float32"), np.dtype("float64")):
        msg = "dtype must be either float32 or float64"
        raise ValueError(msg)
    if normalized == np.dtype("float64"):
        actual = jnp.asarray(0.0, dtype=jnp.float64).dtype
        if actual != jnp.dtype("float64"):
            msg = "dtype='float64' requires JAX x64 support to be enabled"
            raise RuntimeError(msg)
    return normalized


@dataclass(frozen=True)
class FitConfig:
    """Configuration for fitting an ordinal latent class regression model."""

    n_classes: int
    n_categories: int
    dtype: str | np.dtype[Any] = "float64"
    maxiter: int = 500
    tolerance: float = 1e-6
    n_restarts: int = 1
    random_seed: int | None = None
    l2_membership: float = 0.0
    l2_measurement: float = 0.0
    min_cutpoint_gap: float = 1e-3
    prediction_batch_size: int = 2048
    lbfgs_history_size: int = 10
    lbfgs_linesearch: str = "zoom"
    lbfgs_linesearch_init: str = "increase"
    lbfgs_maxls: int = 30
    lbfgs_min_stepsize: float = 1e-6
    lbfgs_max_stepsize: float = 1.0

    def __post_init__(self) -> None:
        if self.n_classes < 1:
            msg = "n_classes must be at least 1"
            raise ValueError(msg)
        if self.n_categories < 2:
            msg = "n_categories must be at least 2"
            raise ValueError(msg)
        if self.maxiter < 1:
            msg = "maxiter must be at least 1"
            raise ValueError(msg)
        if self.tolerance <= 0:
            msg = "tolerance must be positive"
            raise ValueError(msg)
        if self.n_restarts < 1:
            msg = "n_restarts must be at least 1"
            raise ValueError(msg)
        if self.random_seed is not None and self.random_seed < 0:
            msg = "random_seed must be non-negative or None"
            raise ValueError(msg)
        if self.l2_membership < 0:
            msg = "l2_membership must be non-negative"
            raise ValueError(msg)
        if self.l2_measurement < 0:
            msg = "l2_measurement must be non-negative"
            raise ValueError(msg)
        if self.min_cutpoint_gap <= 0:
            msg = "min_cutpoint_gap must be positive"
            raise ValueError(msg)
        if self.prediction_batch_size < 1:
            msg = "prediction_batch_size must be at least 1"
            raise ValueError(msg)
        if self.lbfgs_history_size < 1:
            msg = "lbfgs_history_size must be at least 1"
            raise ValueError(msg)
        if self.lbfgs_linesearch not in {"backtracking", "zoom", "hager-zhang"}:
            msg = "lbfgs_linesearch must be one of backtracking, zoom, hager-zhang"
            raise ValueError(msg)
        if self.lbfgs_linesearch_init not in {"increase", "max", "current"}:
            msg = "lbfgs_linesearch_init must be one of increase, max, current"
            raise ValueError(msg)
        if self.lbfgs_maxls < 1:
            msg = "lbfgs_maxls must be at least 1"
            raise ValueError(msg)
        if self.lbfgs_min_stepsize <= 0:
            msg = "lbfgs_min_stepsize must be positive"
            raise ValueError(msg)
        if self.lbfgs_max_stepsize <= 0:
            msg = "lbfgs_max_stepsize must be positive"
            raise ValueError(msg)
        if self.lbfgs_min_stepsize > self.lbfgs_max_stepsize:
            msg = "lbfgs_min_stepsize must not exceed lbfgs_max_stepsize"
            raise ValueError(msg)

        object.__setattr__(self, "dtype", _normalize_dtype(self.dtype))


@dataclass(frozen=True)
class ModelDimensions:
    """Observed data dimensions and model size."""

    n_samples: int
    n_items: int
    n_covariates: int
    n_classes: int
    n_categories: int

    def __post_init__(self) -> None:
        fields = {
            "n_samples": self.n_samples,
            "n_items": self.n_items,
            "n_covariates": self.n_covariates,
            "n_classes": self.n_classes,
            "n_categories": self.n_categories,
        }
        for name, value in fields.items():
            lower_bound = 0 if name == "n_covariates" else 1
            if value < lower_bound:
                msg = f"{name} must be at least {lower_bound}"
                raise ValueError(msg)
        if self.n_categories < 2:
            msg = "n_categories must be at least 2"
            raise ValueError(msg)

    @property
    def n_membership_features(self) -> int:
        """Number of covariate columns after adding the intercept."""

        return self.n_covariates + 1

    @property
    def n_class_contrasts(self) -> int:
        """Number of Helmert contrast columns."""

        return self.n_classes - 1


@register_pytree_node_class
@dataclass(frozen=True)
class ModelParams:
    """Free model parameters.

    Shapes are:
    - A: (P + 1, K - 1)
    - D: (K - 1, J)
    - cutpoint_base: (J,)
    - cutpoint_gap_raw: (J, C - 2)
    """

    A: FloatArray
    D: FloatArray
    cutpoint_base: FloatArray
    cutpoint_gap_raw: FloatArray

    def tree_flatten(self):
        """Register model parameters as JAX PyTree leaves."""

        children = (self.A, self.D, self.cutpoint_base, self.cutpoint_gap_raw)
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        """Rebuild parameters from JAX PyTree leaves."""

        del aux_data
        return cls(*children)

    def validate(self, dimensions: ModelDimensions) -> None:
        """Validate parameter shapes against model dimensions."""

        expected_shapes = {
            "A": (
                dimensions.n_membership_features,
                dimensions.n_class_contrasts,
            ),
            "D": (dimensions.n_class_contrasts, dimensions.n_items),
            "cutpoint_base": (dimensions.n_items,),
            "cutpoint_gap_raw": (
                dimensions.n_items,
                max(dimensions.n_categories - 2, 0),
            ),
        }
        actual_shapes = {
            "A": self.A.shape,
            "D": self.D.shape,
            "cutpoint_base": self.cutpoint_base.shape,
            "cutpoint_gap_raw": self.cutpoint_gap_raw.shape,
        }
        for name, expected in expected_shapes.items():
            if actual_shapes[name] != expected:
                msg = f"{name} has shape {actual_shapes[name]}, " f"expected {expected}"
                raise ValueError(msg)


@dataclass(frozen=True)
class RestartResult:
    """Summary of one optimization restart."""

    seed: int
    success: bool
    objective_value: float
    params: ModelParams | None = None
    n_iter: int = 0
    message: str = ""
    initialization_objective: float = np.nan
    final_objective: float = np.nan
    total_log_likelihood: float = np.nan
    mean_log_likelihood: float = np.nan
    converged: bool = False
    optimizer_status: str = ""
    iterations: int = 0
    gradient_norm: float = np.nan
    nan_or_inf_occurred: bool = False
    effective_class_proportions: tuple[float, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FitResult:
    """Result returned by a fitted model."""

    params: ModelParams
    config: FitConfig
    dimensions: ModelDimensions
    objective_value: float
    converged: bool
    n_iter: int
    restarts: tuple[RestartResult, ...] = field(default_factory=tuple)
    total_log_likelihood: float = np.nan
    mean_log_likelihood: float = np.nan
    message: str = ""

    def __post_init__(self) -> None:
        self.params.validate(self.dimensions)
