"""Full-batch optimization entry points."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp
from jaxopt import LBFGS

from ordinal_lca.core import (
    objective_and_total_log_likelihood,
    penalized_objective,
    posterior_responsibilities,
)
from ordinal_lca.initialization import make_restart_initializations
from ordinal_lca.types import (
    FitConfig,
    FitResult,
    IntArray,
    ModelDimensions,
    ModelParams,
    RestartResult,
)


def fit_with_restarts(
    Y: IntArray,
    X: np.ndarray,
    config: FitConfig,
) -> FitResult:
    """Fit the model with sequential full-batch JAXopt LBFGS restarts."""

    Y_np = np.ascontiguousarray(np.asarray(Y, dtype=np.int64))
    X_np = np.ascontiguousarray(np.asarray(X, dtype=config.dtype))
    _validate_fit_inputs(Y_np, X_np, config)
    dimensions = _dimensions_from_arrays(Y_np, X_np, config)

    Y_device = jax.device_put(jnp.asarray(Y_np, dtype=jnp.int32))
    X_device = jax.device_put(jnp.asarray(X_np, dtype=config.dtype))
    value_and_grad_fn, objective_ll_fn, class_props_fn = _compiled_fit_functions(
        Y_device,
        X_device,
        config,
    )

    solver = LBFGS(
        fun=value_and_grad_fn,
        value_and_grad=True,
        maxiter=config.maxiter,
        tol=config.tolerance,
        linesearch=config.lbfgs_linesearch,
        linesearch_init=config.lbfgs_linesearch_init,
        maxls=config.lbfgs_maxls,
        min_stepsize=config.lbfgs_min_stepsize,
        max_stepsize=config.lbfgs_max_stepsize,
        history_size=config.lbfgs_history_size,
        jit=True,
    )

    initializations = make_restart_initializations((Y_np, X_np), config)
    base_seed = 0 if config.random_seed is None else config.random_seed
    restart_results: list[RestartResult] = []

    for restart_idx, initial_params in enumerate(initializations):
        seed = base_seed + restart_idx
        restart_results.append(
            _run_one_restart(
                solver=solver,
                value_and_grad_fn=value_and_grad_fn,
                objective_ll_fn=objective_ll_fn,
                class_props_fn=class_props_fn,
                initial_params=initial_params,
                dimensions=dimensions,
                config=config,
                seed=seed,
            )
        )

    selected = _select_restart(restart_results)
    if selected is None:
        msg = "No restart produced finite parameters or a finite objective."
        raise RuntimeError(msg)

    converged = selected.converged and not selected.nan_or_inf_occurred
    message = (
        "Converged finite restart selected."
        if converged
        else "No restart converged; selected the best finite unconverged restart."
    )
    return FitResult(
        params=selected.params,
        config=config,
        dimensions=dimensions,
        objective_value=selected.final_objective,
        converged=converged,
        n_iter=selected.iterations,
        restarts=tuple(restart_results),
        total_log_likelihood=selected.total_log_likelihood,
        mean_log_likelihood=selected.mean_log_likelihood,
        message=message,
    )


def _compiled_fit_functions(
    Y_device: jnp.ndarray,
    X_device: jnp.ndarray,
    config: FitConfig,
) -> tuple[
    Callable[[ModelParams], tuple[jnp.ndarray, ModelParams]],
    Callable[[ModelParams], tuple[jnp.ndarray, jnp.ndarray]],
    Callable[[ModelParams], jnp.ndarray],
]:
    def objective(params: ModelParams) -> jnp.ndarray:
        return penalized_objective(params, Y_device, X_device, config)

    value_and_grad_fn = jax.jit(jax.value_and_grad(objective))

    @jax.jit
    def objective_ll_fn(params: ModelParams) -> tuple[jnp.ndarray, jnp.ndarray]:
        return objective_and_total_log_likelihood(params, Y_device, X_device, config)

    @jax.jit
    def class_props_fn(params: ModelParams) -> jnp.ndarray:
        responsibilities = posterior_responsibilities(
            params,
            Y_device,
            X_device,
            min_cutpoint_gap=config.min_cutpoint_gap,
        )
        return jnp.mean(responsibilities, axis=0)

    return value_and_grad_fn, objective_ll_fn, class_props_fn


def _run_one_restart(
    *,
    solver: LBFGS,
    value_and_grad_fn: Callable[[ModelParams], tuple[jnp.ndarray, ModelParams]],
    objective_ll_fn: Callable[[ModelParams], tuple[jnp.ndarray, jnp.ndarray]],
    class_props_fn: Callable[[ModelParams], jnp.ndarray],
    initial_params: ModelParams,
    dimensions: ModelDimensions,
    config: FitConfig,
    seed: int,
) -> RestartResult:
    try:
        initial_device_params = _params_to_device(initial_params, config.dtype)
        init_value, init_grad = value_and_grad_fn(initial_device_params)
        init_objective = _scalar(init_value)
        init_grad_norm = _tree_l2_norm(init_grad)
        init_nonfinite = (not np.isfinite(init_objective)) or (
            not np.isfinite(init_grad_norm)
        )
        if init_nonfinite:
            return _failed_restart(
                seed=seed,
                initialization_objective=init_objective,
                status="nonfinite_initialization",
                message="Initialization objective or gradient was NaN or Inf.",
                gradient_norm=init_grad_norm,
            )

        opt_step = solver.run(initial_device_params)
        final_device_params = opt_step.params
        state = opt_step.state
        final_objective, total_ll = objective_ll_fn(final_device_params)
        final_objective_float = _scalar(final_objective)
        total_ll_float = _scalar(total_ll)
        mean_ll_float = total_ll_float / dimensions.n_samples
        gradient_norm = _tree_l2_norm(state.grad)
        iterations = int(np.asarray(jax.device_get(state.iter_num)))
        failed_linesearch = bool(np.asarray(jax.device_get(state.failed_linesearch)))
        optimizer_error = _scalar(state.error)
        finite = (
            np.isfinite(final_objective_float)
            and np.isfinite(total_ll_float)
            and np.isfinite(mean_ll_float)
            and np.isfinite(gradient_norm)
            and _params_are_finite(final_device_params)
        )
        converged = (
            finite and (optimizer_error <= config.tolerance) and not failed_linesearch
        )
        status = _optimizer_status(
            converged=converged,
            finite=finite,
            failed_linesearch=failed_linesearch,
            iterations=iterations,
            config=config,
        )
        class_props = tuple(
            float(x)
            for x in np.asarray(jax.device_get(class_props_fn(final_device_params)))
        )
        final_params = _params_to_numpy(final_device_params, config.dtype)
        final_params.validate(dimensions)
        return RestartResult(
            seed=seed,
            success=converged,
            objective_value=final_objective_float,
            params=final_params,
            n_iter=iterations,
            message=status,
            initialization_objective=init_objective,
            final_objective=final_objective_float,
            total_log_likelihood=total_ll_float,
            mean_log_likelihood=mean_ll_float,
            converged=converged,
            optimizer_status=status,
            iterations=iterations,
            gradient_norm=gradient_norm,
            nan_or_inf_occurred=not finite,
            effective_class_proportions=class_props,
        )
    except Exception as exc:  # pragma: no cover - exercised by monkeypatch tests.
        return _failed_restart(
            seed=seed,
            initialization_objective=np.nan,
            status="exception",
            message=f"Restart failed with {type(exc).__name__}: {exc}",
            gradient_norm=np.nan,
        )


def _validate_fit_inputs(Y: np.ndarray, X: np.ndarray, config: FitConfig) -> None:
    if config.n_classes < 1:
        msg = "n_classes must be at least 1"
        raise ValueError(msg)
    if config.n_categories < 2:
        msg = "n_categories must be at least 2"
        raise ValueError(msg)
    if Y.ndim != 2:
        msg = "Y must have shape (N, J)"
        raise ValueError(msg)
    if X.ndim != 2:
        msg = "X must have shape (N, P)"
        raise ValueError(msg)
    if Y.shape[0] != X.shape[0]:
        msg = "Y and X must have the same number of rows"
        raise ValueError(msg)
    if Y.shape[0] < 1 or Y.shape[1] < 1:
        msg = "Y must contain at least one respondent and one item"
        raise ValueError(msg)
    invalid_response = (Y < -1) | (Y >= config.n_categories)
    if np.any(invalid_response):
        msg = "Y values must be -1 or 0,...,n_categories-1"
        raise ValueError(msg)
    if not np.all(np.isfinite(X)):
        msg = "X must contain only finite values"
        raise ValueError(msg)
    all_missing_rows = np.all(Y == -1, axis=1)
    if np.any(all_missing_rows):
        msg = "Rows with all response items missing cannot be fit"
        raise ValueError(msg)
    for item_idx in range(Y.shape[1]):
        observed_categories = np.unique(Y[Y[:, item_idx] >= 0, item_idx])
        if observed_categories.size < 2:
            msg = (
                "Each item must have at least two observed response categories "
                f"for fitting; item {item_idx} has {observed_categories.size}."
            )
            raise ValueError(msg)


def _dimensions_from_arrays(
    Y: np.ndarray,
    X: np.ndarray,
    config: FitConfig,
) -> ModelDimensions:
    return ModelDimensions(
        n_samples=Y.shape[0],
        n_items=Y.shape[1],
        n_covariates=X.shape[1],
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )


def _params_to_device(params: ModelParams, dtype: np.dtype[Any]) -> ModelParams:
    return ModelParams(
        A=jax.device_put(jnp.asarray(params.A, dtype=dtype)),
        D=jax.device_put(jnp.asarray(params.D, dtype=dtype)),
        cutpoint_base=jax.device_put(jnp.asarray(params.cutpoint_base, dtype=dtype)),
        cutpoint_gap_raw=jax.device_put(
            jnp.asarray(params.cutpoint_gap_raw, dtype=dtype)
        ),
    )


def _params_to_numpy(params: ModelParams, dtype: np.dtype[Any]) -> ModelParams:
    return ModelParams(
        A=np.ascontiguousarray(np.asarray(jax.device_get(params.A)), dtype=dtype),
        D=np.ascontiguousarray(np.asarray(jax.device_get(params.D)), dtype=dtype),
        cutpoint_base=np.ascontiguousarray(
            np.asarray(jax.device_get(params.cutpoint_base)),
            dtype=dtype,
        ),
        cutpoint_gap_raw=np.ascontiguousarray(
            np.asarray(jax.device_get(params.cutpoint_gap_raw)),
            dtype=dtype,
        ),
    )


def _tree_l2_norm(tree: Any) -> float:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return 0.0
    squared_norm = sum(jnp.sum(jnp.square(leaf)) for leaf in leaves)
    return _scalar(jnp.sqrt(squared_norm))


def _params_are_finite(params: ModelParams) -> bool:
    return all(
        bool(np.all(np.isfinite(np.asarray(jax.device_get(leaf)))))
        for leaf in jax.tree_util.tree_leaves(params)
    )


def _scalar(value: Any) -> float:
    return float(np.asarray(jax.device_get(value)))


def _optimizer_status(
    *,
    converged: bool,
    finite: bool,
    failed_linesearch: bool,
    iterations: int,
    config: FitConfig,
) -> str:
    if not finite:
        return "nonfinite"
    if failed_linesearch:
        return "failed_linesearch"
    if converged:
        return "converged"
    if iterations >= config.maxiter:
        return "maxiter"
    return "unconverged"


def _failed_restart(
    *,
    seed: int,
    initialization_objective: float,
    status: str,
    message: str,
    gradient_norm: float,
) -> RestartResult:
    return RestartResult(
        seed=seed,
        success=False,
        objective_value=np.inf,
        params=None,
        n_iter=0,
        message=message,
        initialization_objective=initialization_objective,
        final_objective=np.inf,
        total_log_likelihood=-np.inf,
        mean_log_likelihood=-np.inf,
        converged=False,
        optimizer_status=status,
        iterations=0,
        gradient_norm=gradient_norm,
        nan_or_inf_occurred=True,
        effective_class_proportions=(),
    )


def _select_restart(restarts: list[RestartResult]) -> RestartResult | None:
    finite_restarts = [
        restart
        for restart in restarts
        if restart.params is not None
        and np.isfinite(restart.final_objective)
        and not restart.nan_or_inf_occurred
    ]
    if not finite_restarts:
        return None
    converged = [restart for restart in finite_restarts if restart.converged]
    candidates = converged if converged else finite_restarts
    return min(candidates, key=lambda restart: restart.final_objective)
