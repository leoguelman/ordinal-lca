#!/usr/bin/env python3
"""Target-scale benchmark harness for ordinal_lca.

The default configuration benchmarks exact full-batch calculations at the
requested target scale:

    N=77_000, J=10, P=50, C=5, K in {3, 5, 7}

Use ``--smoke`` for a tiny correctness run that exercises the same code paths
without making wall-clock timing part of CI.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import platform
import resource
import sys
import time
from typing import Any, Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from jaxopt import LBFGS

from ordinal_lca.core import (
    marginal_log_likelihood_per_row,
    membership_log_probabilities,
    objective_and_total_log_likelihood,
    ordered_log_probabilities,
    penalized_objective,
    posterior_responsibilities,
)
from ordinal_lca.model import OrdinalLCA
from ordinal_lca.optimization import _tree_l2_norm
from ordinal_lca.simulation import simulate_ordinal_lca
from ordinal_lca.types import FitConfig, FitResult, ModelDimensions, ModelParams


@dataclass(frozen=True)
class BenchmarkConfig:
    """Serializable benchmark settings."""

    n_samples: int
    n_items: int
    n_covariates: int
    n_categories: int
    k_values: tuple[int, ...]
    dtype: str
    objective_repeats: int
    gradient_repeats: int
    lbfgs_iterations: int
    prediction_batch_size: int
    seed: int
    missing_rate: float


@dataclass(frozen=True)
class TimedValue:
    """Timing summary for one measured block."""

    seconds: float
    value: float | None = None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    bench_config = config_from_args(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_devices = available_devices(args.devices)
    started_at = datetime.now(timezone.utc).isoformat()
    results: dict[str, Any] = {
        "started_at": started_at,
        "host": host_info(),
        "jax": jax_info(selected_devices),
        "config": asdict(bench_config),
        "performance_audit": audit_core_performance_constraints(),
        "benchmarks": [],
        "dtype_comparison": None,
        "notes": [
            "Benchmarks use exact full-batch objectives and LBFGS; no stochastic "
            "minibatch optimizer is used.",
            "Peak process RSS is monotonic per process. Device memory is reported "
            "only when the JAX backend exposes memory_stats().",
        ],
    }

    for device in selected_devices:
        for n_classes in bench_config.k_values:
            scenario = run_one_scenario(
                config=bench_config,
                n_classes=n_classes,
                device=device,
            )
            results["benchmarks"].append(scenario)

    comparison_device = selected_devices[0]
    results["dtype_comparison"] = run_dtype_comparison(
        base_config=bench_config,
        device=comparison_device,
        subset_n=min(args.dtype_subset_n, bench_config.n_samples),
        n_classes=bench_config.k_values[0],
    )
    results["completed_at"] = datetime.now(timezone.utc).isoformat()

    json_path = output_dir / args.json_name
    markdown_path = output_dir / args.markdown_name
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown_report(results), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=77_000)
    parser.add_argument("--j", type=int, default=10)
    parser.add_argument("--p", type=int, default=50)
    parser.add_argument("--c", type=int, default=5)
    parser.add_argument("--k", type=int, nargs="+", default=[3, 5, 7])
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--objective-repeats", type=int, default=5)
    parser.add_argument("--gradient-repeats", type=int, default=3)
    parser.add_argument("--lbfgs-iterations", type=int, default=5)
    parser.add_argument("--prediction-batch-size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--missing-rate", type=float, default=0.02)
    parser.add_argument(
        "--devices",
        choices=["available", "cpu", "accelerator"],
        default="available",
        help="available means CPU plus all non-CPU JAX devices.",
    )
    parser.add_argument("--output-dir", default="benchmarks/results")
    parser.add_argument("--json-name", default="target_scale_benchmark.json")
    parser.add_argument("--markdown-name", default="target_scale_benchmark.md")
    parser.add_argument("--dtype-subset-n", type=int, default=5_000)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use tiny dimensions for correctness and report-shape checks.",
    )
    args = parser.parse_args(argv)
    if args.smoke:
        args.n = 24
        args.j = 3
        args.p = 4
        args.c = 4
        args.k = [2]
        args.objective_repeats = 1
        args.gradient_repeats = 1
        args.lbfgs_iterations = 1
        args.prediction_batch_size = 8
        args.dtype_subset_n = 16
    return args


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    if args.n < 2:
        msg = "--n must be at least 2"
        raise ValueError(msg)
    if args.j < 1:
        msg = "--j must be at least 1"
        raise ValueError(msg)
    if args.p < 0:
        msg = "--p must be non-negative"
        raise ValueError(msg)
    if args.c < 2:
        msg = "--c must be at least 2"
        raise ValueError(msg)
    if any(k < 1 for k in args.k):
        msg = "all --k values must be at least 1"
        raise ValueError(msg)
    if args.objective_repeats < 1 or args.gradient_repeats < 1:
        msg = "repeat counts must be at least 1"
        raise ValueError(msg)
    if args.lbfgs_iterations < 1:
        msg = "--lbfgs-iterations must be at least 1"
        raise ValueError(msg)
    if args.prediction_batch_size < 1:
        msg = "--prediction-batch-size must be at least 1"
        raise ValueError(msg)
    if not 0 <= args.missing_rate < 1:
        msg = "--missing-rate must be in [0, 1)"
        raise ValueError(msg)
    return BenchmarkConfig(
        n_samples=args.n,
        n_items=args.j,
        n_covariates=args.p,
        n_categories=args.c,
        k_values=tuple(args.k),
        dtype=args.dtype,
        objective_repeats=args.objective_repeats,
        gradient_repeats=args.gradient_repeats,
        lbfgs_iterations=args.lbfgs_iterations,
        prediction_batch_size=args.prediction_batch_size,
        seed=args.seed,
        missing_rate=args.missing_rate,
    )


def available_devices(selection: str) -> list[jax.Device]:
    devices = list(jax.devices())
    cpu_devices = [device for device in devices if device.platform == "cpu"]
    accelerator_devices = [device for device in devices if device.platform != "cpu"]
    if selection == "cpu":
        if not cpu_devices:
            msg = "No CPU JAX device is available"
            raise RuntimeError(msg)
        return [cpu_devices[0]]
    if selection == "accelerator":
        return accelerator_devices
    selected = []
    if cpu_devices:
        selected.append(cpu_devices[0])
    selected.extend(accelerator_devices)
    return selected


def run_one_scenario(
    *,
    config: BenchmarkConfig,
    n_classes: int,
    device: jax.Device,
) -> dict[str, Any]:
    jax.clear_caches()
    data = simulate_ordinal_lca(
        n_samples=config.n_samples,
        n_items=config.n_items,
        n_classes=n_classes,
        n_categories=config.n_categories,
        n_continuous=config.n_covariates,
        missing_rate=config.missing_rate,
        seed=config.seed + n_classes,
        separation=1.8,
        dtype=config.dtype,
        min_cutpoint_gap=0.05,
    )
    fit_config = FitConfig(
        n_classes=n_classes,
        n_categories=config.n_categories,
        dtype=config.dtype,
        maxiter=config.lbfgs_iterations,
        tolerance=1e-4,
        n_restarts=1,
        random_seed=config.seed + n_classes,
        min_cutpoint_gap=data.min_cutpoint_gap,
        prediction_batch_size=config.prediction_batch_size,
        l2_membership=1e-5,
        l2_measurement=1e-5,
    )

    scenario: dict[str, Any] = {
        "device": device_descriptor(device),
        "n_classes": n_classes,
        "shapes": {
            "Y": list(data.Y.shape),
            "X": list(data.X.shape),
            "A": list(data.params.A.shape),
            "D": list(data.params.D.shape),
            "cutpoint_base": list(data.params.cutpoint_base.shape),
            "cutpoint_gap_raw": list(data.params.cutpoint_gap_raw.shape),
            "largest_core_temporary": {
                "response_accumulator": [config.n_samples, n_classes],
                "item_probabilities": [
                    n_classes,
                    config.n_items,
                    config.n_categories,
                ],
            },
        },
        "memory": {},
        "timings": {},
        "outputs": {},
    }

    data_transfer = time_block(
        lambda: params_and_arrays_to_device(
            data.params, data.Y, data.X, device, config.dtype
        )
    )
    params_dev, Y_dev, X_dev = data_transfer.value
    scenario["timings"]["data_transfer_seconds"] = data_transfer.seconds
    scenario["memory"]["after_data_transfer"] = memory_snapshot(device)

    objective = jax.jit(
        lambda params: penalized_objective(params, Y_dev, X_dev, fit_config)
    )
    first_eval = time_block(lambda: block_until_ready(objective(params_dev)))
    scenario["timings"]["first_jit_compile_plus_eval_seconds"] = first_eval.seconds
    scenario["outputs"]["first_objective"] = float(first_eval.value)
    scenario["memory"]["after_first_jit_eval"] = memory_snapshot(device)

    steady_eval = repeat_time(
        lambda: block_until_ready(objective(params_dev)),
        config.objective_repeats,
    )
    scenario["timings"]["steady_objective_eval_seconds"] = steady_eval

    value_and_grad = jax.jit(
        jax.value_and_grad(
            lambda params: penalized_objective(params, Y_dev, X_dev, fit_config)
        )
    )
    first_grad = block_until_ready(value_and_grad(params_dev))
    grad_eval = repeat_time(
        lambda: block_until_ready(value_and_grad(params_dev)),
        config.gradient_repeats,
    )
    scenario["timings"]["objective_and_gradient_eval_seconds"] = grad_eval
    scenario["outputs"]["first_gradient_norm"] = _tree_l2_norm(first_grad[1])
    scenario["memory"]["after_gradient_eval"] = memory_snapshot(device)

    objective_ll = jax.jit(
        lambda params: objective_and_total_log_likelihood(
            params,
            Y_dev,
            X_dev,
            fit_config,
        )
    )
    objective_value, total_ll = block_until_ready(objective_ll(params_dev))
    scenario["outputs"]["unpenalized_total_log_likelihood"] = float(total_ll)
    scenario["outputs"]["objective_from_objective_ll"] = float(objective_value)

    lbfgs_result = time_block(
        lambda: limited_lbfgs(
            params_dev=params_dev,
            Y_dev=Y_dev,
            X_dev=X_dev,
            config=fit_config,
            device=device,
        )
    )
    scenario["timings"]["limited_iteration_lbfgs_seconds"] = lbfgs_result.seconds
    scenario["outputs"]["lbfgs"] = lbfgs_result.value
    scenario["memory"]["after_limited_lbfgs"] = memory_snapshot(device)

    estimator = estimator_from_params(
        params=data.params,
        config=fit_config,
        n_samples=config.n_samples,
        n_items=config.n_items,
        n_covariates=config.n_covariates,
    )
    prior_timing = time_block(
        lambda: estimator.predict_prior_proba(
            data.X,
            batch_size=config.prediction_batch_size,
        )
    )
    posterior_timing = time_block(
        lambda: estimator.predict_posterior_proba(
            data.Y,
            data.X,
            batch_size=config.prediction_batch_size,
        )
    )
    scenario["timings"]["batched_prior_prediction_seconds"] = prior_timing.seconds
    scenario["timings"][
        "batched_posterior_prediction_seconds"
    ] = posterior_timing.seconds
    scenario["outputs"]["prior_prediction_shape"] = list(prior_timing.value.shape)
    scenario["outputs"]["posterior_prediction_shape"] = list(
        posterior_timing.value.shape
    )
    scenario["outputs"]["posterior_row_sum_max_abs_error"] = float(
        np.max(np.abs(posterior_timing.value.sum(axis=1) - 1.0))
    )
    scenario["memory"]["after_prediction"] = memory_snapshot(device)

    scenario["chunked_objective"] = {
        "implemented": False,
        "reason": (
            "This benchmark harness first measures exact full-batch fitting. "
            "No chunked objective is enabled unless target-scale peak memory "
            "is shown to be problematic in benchmark output."
        ),
    }
    return make_jsonable(scenario)


def params_and_arrays_to_device(
    params: ModelParams,
    Y: np.ndarray,
    X: np.ndarray,
    device: jax.Device,
    dtype: str,
) -> tuple[ModelParams, jax.Array, jax.Array]:
    params_dev = ModelParams(
        A=jax.device_put(jnp.asarray(params.A, dtype=dtype), device),
        D=jax.device_put(jnp.asarray(params.D, dtype=dtype), device),
        cutpoint_base=jax.device_put(
            jnp.asarray(params.cutpoint_base, dtype=dtype),
            device,
        ),
        cutpoint_gap_raw=jax.device_put(
            jnp.asarray(params.cutpoint_gap_raw, dtype=dtype),
            device,
        ),
    )
    Y_dev = jax.device_put(jnp.asarray(Y, dtype=jnp.int32), device)
    X_dev = jax.device_put(jnp.asarray(X, dtype=dtype), device)
    block_until_ready((params_dev, Y_dev, X_dev))
    return params_dev, Y_dev, X_dev


def limited_lbfgs(
    *,
    params_dev: ModelParams,
    Y_dev: jax.Array,
    X_dev: jax.Array,
    config: FitConfig,
    device: jax.Device,
) -> dict[str, Any]:
    def objective(params: ModelParams) -> jax.Array:
        return penalized_objective(params, Y_dev, X_dev, config)

    value_and_grad = jax.jit(jax.value_and_grad(objective))
    solver = LBFGS(
        fun=value_and_grad,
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
    result = solver.run(params_dev)
    block_until_ready((result.params, result.state.value, result.state.grad))
    state = result.state
    return {
        "objective": float(jax.device_get(state.value)),
        "iterations": int(jax.device_get(state.iter_num)),
        "error": float(jax.device_get(state.error)),
        "failed_linesearch": bool(jax.device_get(state.failed_linesearch)),
        "gradient_norm": _tree_l2_norm(state.grad),
    }


def estimator_from_params(
    *,
    params: ModelParams,
    config: FitConfig,
    n_samples: int,
    n_items: int,
    n_covariates: int,
) -> OrdinalLCA:
    model = OrdinalLCA(
        n_classes=config.n_classes,
        n_categories=config.n_categories,
        dtype=config.dtype,
        maxiter=config.maxiter,
        tolerance=config.tolerance,
        n_restarts=config.n_restarts,
        random_seed=config.random_seed,
        min_cutpoint_gap=config.min_cutpoint_gap,
        prediction_batch_size=config.prediction_batch_size,
        l2_membership=config.l2_membership,
        l2_measurement=config.l2_measurement,
    )
    dimensions = ModelDimensions(
        n_samples=n_samples,
        n_items=n_items,
        n_covariates=n_covariates,
        n_classes=config.n_classes,
        n_categories=config.n_categories,
    )
    result = FitResult(
        params=params,
        config=config,
        dimensions=dimensions,
        objective_value=np.nan,
        converged=True,
        n_iter=0,
        restarts=(),
        total_log_likelihood=np.nan,
        mean_log_likelihood=np.nan,
        message="Benchmark estimator using known synthetic parameters.",
    )
    model.fit_result_ = result
    model.result_ = result
    model.params_ = params
    model.dimensions_ = dimensions
    model.n_features_in_ = n_covariates
    model.n_items_ = n_items
    model.n_categories_ = config.n_categories
    model.converged_ = True
    model.item_names_ = tuple(f"item_{idx}" for idx in range(n_items))
    model.feature_names_ = tuple(f"x{idx}" for idx in range(n_covariates))
    model.category_labels_ = tuple(str(idx) for idx in range(config.n_categories))
    model.class_labels_ = tuple(f"class_{idx}" for idx in range(config.n_classes))
    model.class_order_ = tuple(range(config.n_classes))
    return model


def run_dtype_comparison(
    *,
    base_config: BenchmarkConfig,
    device: jax.Device,
    subset_n: int,
    n_classes: int,
) -> dict[str, Any]:
    subset_n = max(2, int(subset_n))
    data64 = simulate_ordinal_lca(
        n_samples=subset_n,
        n_items=base_config.n_items,
        n_classes=n_classes,
        n_categories=base_config.n_categories,
        n_continuous=base_config.n_covariates,
        missing_rate=base_config.missing_rate,
        seed=base_config.seed + 99,
        separation=1.8,
        dtype="float64",
        min_cutpoint_gap=0.05,
    )
    params32 = cast_params(data64.params, "float32")
    X32 = np.asarray(data64.X, dtype=np.float32)
    config64 = FitConfig(
        n_classes=n_classes,
        n_categories=base_config.n_categories,
        dtype="float64",
        min_cutpoint_gap=data64.min_cutpoint_gap,
    )
    config32 = FitConfig(
        n_classes=n_classes,
        n_categories=base_config.n_categories,
        dtype="float32",
        min_cutpoint_gap=data64.min_cutpoint_gap,
    )
    with default_device(device):
        ll64 = np.asarray(
            marginal_log_likelihood_per_row(
                data64.params,
                data64.Y,
                data64.X,
                min_cutpoint_gap=data64.min_cutpoint_gap,
            )
        )
        ll32 = np.asarray(
            marginal_log_likelihood_per_row(
                params32,
                data64.Y,
                X32,
                min_cutpoint_gap=data64.min_cutpoint_gap,
            )
        )
        probs64 = np.exp(
            np.asarray(ordered_log_probabilities(data64.eta, data64.cutpoints))
        )
        probs32 = np.exp(
            np.asarray(
                ordered_log_probabilities(
                    np.asarray(data64.eta, dtype=np.float32),
                    np.asarray(data64.cutpoints, dtype=np.float32),
                )
            )
        )
        posterior64 = np.asarray(
            posterior_responsibilities(
                data64.params,
                data64.Y,
                data64.X,
                min_cutpoint_gap=data64.min_cutpoint_gap,
            )
        )
        posterior32 = np.asarray(
            posterior_responsibilities(
                params32,
                data64.Y,
                X32,
                min_cutpoint_gap=data64.min_cutpoint_gap,
            )
        )
        objective64 = penalized_objective(data64.params, data64.Y, data64.X, config64)
        objective32 = penalized_objective(params32, data64.Y, X32, config32)
        block_until_ready((objective64, objective32))

    return {
        "device": device_descriptor(device),
        "subset_n": subset_n,
        "n_classes": n_classes,
        "mean_log_likelihood_difference": float(abs(np.mean(ll64) - np.mean(ll32))),
        "max_item_probability_difference": float(np.max(np.abs(probs64 - probs32))),
        "max_posterior_membership_difference": float(
            np.max(np.abs(posterior64 - posterior32))
        ),
        "float64_nonfinite": not bool(np.all(np.isfinite(ll64)))
        or not bool(np.all(np.isfinite(probs64)))
        or not bool(np.all(np.isfinite(posterior64))),
        "float32_nonfinite": not bool(np.all(np.isfinite(ll32)))
        or not bool(np.all(np.isfinite(probs32)))
        or not bool(np.all(np.isfinite(posterior32))),
        "objective64": float(objective64),
        "objective32": float(objective32),
    }


def cast_params(params: ModelParams, dtype: str) -> ModelParams:
    return ModelParams(
        A=np.asarray(params.A, dtype=dtype),
        D=np.asarray(params.D, dtype=dtype),
        cutpoint_base=np.asarray(params.cutpoint_base, dtype=dtype),
        cutpoint_gap_raw=np.asarray(params.cutpoint_gap_raw, dtype=dtype),
    )


def audit_core_performance_constraints() -> list[dict[str, str]]:
    import ordinal_lca.core as core
    import ordinal_lca.model as model
    import ordinal_lca.optimization as optimization

    response_src = inspect.getsource(core.response_log_likelihood_by_class)
    membership_src = inspect.getsource(core.membership_log_probabilities)
    fit_src = inspect.getsource(optimization.fit_with_restarts)
    compiled_src = inspect.getsource(optimization._compiled_fit_functions)
    model_src = inspect.getsource(model.OrdinalLCA._batch_response_covariates)
    constraints = [
        {
            "constraint": "No Python loop over N in response likelihood.",
            "status": (
                "pass"
                if "for item_idx in range(Y.shape[1])" in response_src
                and "for row" not in response_src
                and "range(Y.shape[0])" not in response_src
                else "review"
            ),
            "evidence": "response_log_likelihood_by_class loops over item_idx only.",
        },
        {
            "constraint": "No N x J x K x C temporary.",
            "status": (
                "pass"
                if "row_ll = jnp.zeros((Y.shape[0], eta.shape[0])" in response_src
                and "ordered_log_probabilities(eta, cutpoints)" in response_src
                else "review"
            ),
            "evidence": "Core stores K x J x C log_probs and accumulates N x K row_ll.",
        },
        {
            "constraint": "Item probabilities calculated once per parameter evaluation.",
            "status": (
                "pass"
                if response_src.count("ordered_log_probabilities") == 1
                else "review"
            ),
            "evidence": "ordered_log_probabilities is called once before the item loop.",
        },
        {
            "constraint": "Response likelihood accumulated item by item into N x K.",
            "status": (
                "pass"
                if "row_ll = row_ll +" in response_src
                and "for item_idx" in response_src
                else "review"
            ),
            "evidence": "Each item gathers from K x C and adds to row_ll.",
        },
        {
            "constraint": "Membership logits use matrix multiplication.",
            "status": (
                "pass"
                if "logits = X_aug @ coefficients" in membership_src
                else "review"
            ),
            "evidence": "membership_log_probabilities uses X_aug @ coefficients.",
        },
        {
            "constraint": "Dataset arrays are transferred once per fit.",
            "status": (
                "pass"
                if fit_src.find("Y_device = jax.device_put")
                < fit_src.find("for restart_idx")
                and fit_src.find("X_device = jax.device_put")
                < fit_src.find("for restart_idx")
                else "review"
            ),
            "evidence": "fit_with_restarts device_puts Y/X before the restart loop.",
        },
        {
            "constraint": "JIT compilation is reused across identical-shape restarts.",
            "status": (
                "pass"
                if "_compiled_fit_functions(" in fit_src
                and fit_src.find("_compiled_fit_functions(")
                < fit_src.find("for restart_idx")
                and "jax.jit" in compiled_src
                else "review"
            ),
            "evidence": "Compiled objective/grad closures are created before restarts.",
        },
        {
            "constraint": "Prediction uses configurable row batches.",
            "status": (
                "pass"
                if "batch_size" in model_src and "yield" in model_src
                else "review"
            ),
            "evidence": "OrdinalLCA._batch_response_covariates yields row batches.",
        },
    ]
    return constraints


def repeat_time(action, repeats: int) -> dict[str, Any]:
    times = []
    last_value = None
    for _ in range(repeats):
        timed = time_block(action)
        times.append(timed.seconds)
        last_value = timed.value
    del last_value
    return {
        "repeats": repeats,
        "seconds": times,
        "mean_seconds": float(np.mean(times)),
        "median_seconds": float(np.median(times)),
        "min_seconds": float(np.min(times)),
        "max_seconds": float(np.max(times)),
    }


def time_block(action) -> TimedValue:
    start = time.perf_counter()
    value = action()
    value = block_until_ready(value)
    elapsed = time.perf_counter() - start
    return TimedValue(seconds=elapsed, value=value)


def block_until_ready(value):
    def _block(leaf):
        if hasattr(leaf, "block_until_ready"):
            return leaf.block_until_ready()
        return leaf

    return jax.tree_util.tree_map(_block, value)


@contextmanager
def default_device(device: jax.Device):
    with jax.default_device(device):
        yield


def memory_snapshot(device: jax.Device) -> dict[str, Any]:
    return {
        "process_peak_rss_mb": process_peak_rss_mb(),
        "device_memory_stats": device_memory_stats(device),
    }


def process_peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def device_memory_stats(device: jax.Device) -> dict[str, Any]:
    try:
        stats = device.memory_stats()
    except Exception:
        return {}
    if not stats:
        return {}
    return make_jsonable(stats)


def host_info() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def jax_info(devices: Sequence[jax.Device]) -> dict[str, Any]:
    return {
        "jax_version": jax.__version__,
        "default_backend": jax.default_backend(),
        "selected_devices": [device_descriptor(device) for device in devices],
        "all_devices": [device_descriptor(device) for device in jax.devices()],
    }


def device_descriptor(device: jax.Device) -> dict[str, Any]:
    return {
        "id": int(device.id),
        "platform": device.platform,
        "device_kind": device.device_kind,
    }


def make_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): make_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, jax.Array):
        array = np.asarray(value)
        if array.shape == ():
            return array.item()
        return array.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def render_markdown_report(results: dict[str, Any]) -> str:
    lines = [
        "# Ordinal LCA Target-Scale Benchmark",
        "",
        f"Started: `{results['started_at']}`",
        f"Completed: `{results.get('completed_at', '')}`",
        "",
        "## Configuration",
        "",
        "```json",
        json.dumps(results["config"], indent=2),
        "```",
        "",
        "## Devices",
        "",
    ]
    for device in results["jax"]["selected_devices"]:
        lines.append(
            f"- `{device['platform']}` id `{device['id']}`: {device['device_kind']}"
        )
    lines.extend(["", "## Performance Audit", ""])
    for item in results["performance_audit"]:
        lines.append(f"- **{item['status']}**: {item['constraint']} {item['evidence']}")

    lines.extend(["", "## Benchmark Results", ""])
    for scenario in results["benchmarks"]:
        device = scenario["device"]
        timings = scenario["timings"]
        outputs = scenario["outputs"]
        lines.extend(
            [
                (
                    f"### K={scenario['n_classes']} on "
                    f"{device['platform']}:{device['id']}"
                ),
                "",
                f"- Data transfer: `{timings['data_transfer_seconds']:.6f}s`",
                (
                    "- First JIT compile + evaluation: "
                    f"`{timings['first_jit_compile_plus_eval_seconds']:.6f}s`"
                ),
                (
                    "- Steady objective mean: "
                    f"`{timings['steady_objective_eval_seconds']['mean_seconds']:.6f}s`"
                ),
                (
                    "- Objective+gradient mean: "
                    f"`{timings['objective_and_gradient_eval_seconds']['mean_seconds']:.6f}s`"
                ),
                (
                    "- Limited LBFGS: "
                    f"`{timings['limited_iteration_lbfgs_seconds']:.6f}s`"
                ),
                (
                    "- Batched prior prediction: "
                    f"`{timings['batched_prior_prediction_seconds']:.6f}s`"
                ),
                (
                    "- Batched posterior prediction: "
                    f"`{timings['batched_posterior_prediction_seconds']:.6f}s`"
                ),
                (
                    "- Posterior row-sum max abs error: "
                    f"`{outputs['posterior_row_sum_max_abs_error']:.3e}`"
                ),
                (
                    "- Peak process RSS after prediction: "
                    f"`{scenario['memory']['after_prediction']['process_peak_rss_mb']:.2f} MB`"
                ),
                "",
            ]
        )

    comparison = results["dtype_comparison"]
    lines.extend(
        [
            "## Float32 Versus Float64",
            "",
            f"- Subset N: `{comparison['subset_n']}`",
            (
                "- Mean log likelihood difference: "
                f"`{comparison['mean_log_likelihood_difference']:.6e}`"
            ),
            (
                "- Max item-probability difference: "
                f"`{comparison['max_item_probability_difference']:.6e}`"
            ),
            (
                "- Max posterior-membership difference: "
                f"`{comparison['max_posterior_membership_difference']:.6e}`"
            ),
            f"- float64 nonfinite: `{comparison['float64_nonfinite']}`",
            f"- float32 nonfinite: `{comparison['float32_nonfinite']}`",
            "",
            "## Chunked Objective",
            "",
            (
                "No chunked objective is implemented by this benchmark script. "
                "The package should add an exact padded `lax.scan` chunked "
                "objective only if these full-batch measurements show "
                "problematic peak memory."
            ),
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
