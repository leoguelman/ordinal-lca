#!/usr/bin/env python3
"""Fully runnable ordinal LCA example with synthetic 1-5 Likert data.

Run with:

    python examples/end_to_end_synthetic.py --output-dir outputs/synthetic_lca

This script intentionally uses modest defaults so it runs quickly on a laptop.
It demonstrates the complete workflow:

1. Create a raw survey-like pandas DataFrame.
2. Declare Likert item levels, mixed covariates, and reverse-scored items.
3. Fit the preprocessing pipeline.
4. Screen candidate class counts.
5. Fit the selected model.
6. Compute posterior class probabilities and modal class assignments.
7. Save outputs.
8. Reload the model and reproduce predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from ordinal_lca import OrdinalLCA, SurveyPreprocessor, fit_class_grid


# Ten raw survey item columns. The package will encode these from 1-5 into
# the required internal 0-4 ordinal codes before fitting.
ITEM_COLUMNS = [
    "q01_belonging",
    "q02_support",
    "q03_confidence",
    "q04_clarity",
    "q05_burnout",
    "q06_autonomy",
    "q07_growth",
    "q08_recognition",
    "q09_overload",
    "q10_recommend",
]

# The raw Likert scale used by this synthetic survey.
LIKERT_LEVELS = [1, 2, 3, 4, 5]

# Items where high raw scores mean a less favorable response. The preprocessor
# flips these so every fitted item points in the same substantive direction.
REVERSE_SCORED_ITEMS = {"q05_burnout", "q09_overload"}

CONTINUOUS_COVARIATES = ["age", "tenure_years", "weekly_hours"]
CATEGORICAL_COVARIATES = ["department", "region", "job_level"]
BINARY_COVARIATES = ["manager", "remote_worker"]


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Create a raw DataFrame that looks like a survey export.
    raw = make_synthetic_survey(n_samples=args.n_samples, seed=args.random_seed)
    raw.to_csv(output_dir / "raw_synthetic_survey.csv", index=False)

    # Step 2: Declare the item scale and covariate roles.
    preprocessor = SurveyPreprocessor(
        item_columns=ITEM_COLUMNS,
        continuous_covariates=CONTINUOUS_COVARIATES,
        categorical_covariates=CATEGORICAL_COVARIATES,
        binary_covariates=BINARY_COVARIATES,
        item_levels={item: LIKERT_LEVELS for item in ITEM_COLUMNS},
        reverse_scored_items=REVERSE_SCORED_ITEMS,
        dtype=args.dtype,
        drop_all_missing_items=True,
    )

    # Step 3: Fit preprocessing and produce model-ready arrays:
    # prepared.Y has values 0-4 and -1 for missing item responses.
    # prepared.X is a dense numeric covariate matrix with no intercept column.
    prepared = preprocessor.fit_transform(raw)
    pd.DataFrame(
        prepared.Y,
        index=pd.Index(prepared.row_ids, name="row_id"),
        columns=prepared.item_names,
    ).to_csv(output_dir / "encoded_responses.csv")
    pd.DataFrame(
        prepared.X,
        index=pd.Index(prepared.row_ids, name="row_id"),
        columns=prepared.feature_names,
    ).to_csv(output_dir / "transformed_covariates.csv")

    # Step 4: Screen possible class counts on one shared train/validation split.
    grid = fit_class_grid(
        prepared.Y,
        prepared.X,
        range(args.min_k, args.max_k + 1),
        n_categories=len(LIKERT_LEVELS),
        validation_fraction=args.validation_fraction,
        random_seed=args.random_seed,
        screening_restarts=args.screening_restarts,
        n_finalists=args.n_finalists,
        finalist_restarts=args.finalist_restarts,
        model_kwargs={
            "dtype": args.dtype,
            "maxiter": args.screening_maxiter,
            "tolerance": args.tolerance,
            "l2_membership": args.l2_membership,
            "l2_measurement": args.l2_measurement,
            "prediction_batch_size": args.prediction_batch_size,
        },
    )
    grid.table.to_csv(output_dir / "model_selection_table.csv", index=False)

    # Step 5: Select K using the package's rank plus practical diagnostics.
    # In real analyses, inspect the table and item profiles before accepting K.
    selected_k = choose_final_k(grid.table, fallback=grid.recommended_k)
    model = OrdinalLCA(
        n_classes=selected_k,
        n_categories=len(LIKERT_LEVELS),
        dtype=args.dtype,
        maxiter=args.final_maxiter,
        tolerance=args.tolerance,
        n_restarts=args.final_restarts,
        random_seed=args.random_seed,
        l2_membership=args.l2_membership,
        l2_measurement=args.l2_measurement,
        prediction_batch_size=args.prediction_batch_size,
    ).fit(prepared.Y, prepared.X)

    # Step 6: Compute class membership probabilities for each respondent.
    # Posterior probabilities use both item responses and covariates.
    posterior = model.predict_posterior_proba(
        prepared.Y,
        prepared.X,
        batch_size=args.prediction_batch_size,
    )
    posterior_df = pd.DataFrame(
        posterior,
        index=pd.Index(prepared.row_ids, name="row_id"),
        columns=pd.Index(model.class_labels_, name="class"),
    )

    # Modal assignments are convenient labels, not certainty statements.
    modal_index = np.argmax(posterior, axis=1)
    assignments = pd.DataFrame(
        {
            "row_id": prepared.row_ids,
            "assigned_class": [model.class_labels_[idx] for idx in modal_index],
            "assignment_probability": np.max(posterior, axis=1),
        }
    )

    # Step 7: Save the fitted model, preprocessor, diagnostics, profiles, and
    # respondent-level class probabilities/assignments.
    model.save(output_dir / "ordinal_lca_model.json")
    with (output_dir / "survey_preprocessor.pkl").open("wb") as handle:
        pickle.dump(preprocessor, handle)
    posterior_df.to_csv(output_dir / "posterior_class_probabilities.csv")
    assignments.to_csv(output_dir / "modal_class_assignments.csv", index=False)
    model.item_response_probabilities().to_dataframe().to_csv(
        output_dir / "class_item_response_probabilities.csv"
    )
    model.expected_item_scores().to_dataframe().to_csv(
        output_dir / "expected_class_item_scores.csv"
    )
    model.membership_coefficients(reference_class="class_0").to_csv(
        output_dir / "membership_coefficients_vs_class_0.csv"
    )
    diagnostics = model.diagnostics(
        prepared.Y,
        prepared.X,
        batch_size=args.prediction_batch_size,
    )
    diagnostics.restart_table.to_csv(
        output_dir / "restart_diagnostics.csv", index=False
    )

    # Step 8: Reload the numerical model state and verify predictions reproduce.
    reloaded = OrdinalLCA.load(output_dir / "ordinal_lca_model.json")
    reloaded_posterior = reloaded.predict_posterior_proba(
        prepared.Y,
        prepared.X,
        batch_size=args.prediction_batch_size,
    )
    np.testing.assert_allclose(posterior, reloaded_posterior, atol=1e-10)

    print(f"Selected K: {selected_k}")
    print(f"Prepared Y shape: {prepared.Y.shape}")
    print(f"Prepared X shape: {prepared.X.shape}")
    print("\nClass proportions:")
    print(
        pd.Series(
            model.class_proportions(prepared.Y, prepared.X), index=model.class_labels_
        )
    )
    print("\nFirst five assignments:")
    print(assignments.head())
    print(f"\nWrote example outputs to {output_dir}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/synthetic_lca")
    parser.add_argument("--n-samples", type=int, default=180)
    parser.add_argument("--min-k", type=int, default=1)
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--random-seed", type=int, default=123)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--screening-restarts", type=int, default=1)
    parser.add_argument("--finalist-restarts", type=int, default=2)
    parser.add_argument("--final-restarts", type=int, default=3)
    parser.add_argument("--n-finalists", type=int, default=2)
    parser.add_argument("--screening-maxiter", type=int, default=60)
    parser.add_argument("--final-maxiter", type=int, default=120)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--l2-membership", type=float, default=1e-4)
    parser.add_argument("--l2-measurement", type=float, default=1e-4)
    parser.add_argument("--prediction-batch-size", type=int, default=512)
    return parser.parse_args()


def make_synthetic_survey(n_samples: int, seed: int) -> pd.DataFrame:
    """Create raw 1-5 Likert responses and mixed covariates."""

    rng = np.random.default_rng(seed)

    # Continuous covariates.
    age = rng.normal(39.0, 10.0, size=n_samples).clip(18, 70)
    tenure = rng.gamma(shape=2.0, scale=2.0, size=n_samples).clip(0, 30)
    weekly_hours = rng.normal(40.0, 5.0, size=n_samples).clip(20, 65)

    # Categorical and binary covariates.
    department = rng.choice(
        ["Engineering", "Operations", "Sales"],
        size=n_samples,
        p=[0.35, 0.40, 0.25],
    )
    region = rng.choice(["East", "Central", "West"], size=n_samples)
    job_level = rng.choice(
        ["IC", "Manager", "Director"], size=n_samples, p=[0.7, 0.2, 0.1]
    )
    manager = (job_level != "IC").astype(int)
    remote_worker = rng.binomial(1, 0.45, size=n_samples)

    # Create true class probabilities from covariates. This is only for data
    # generation; the fitted model will not see these true labels.
    logits = np.column_stack(
        [
            -0.8 + 0.015 * (age - 40) - 0.5 * remote_worker,
            0.2 + 0.08 * (weekly_hours - 40) + 0.4 * manager,
            0.6 - 0.12 * (tenure - 4) + 0.5 * remote_worker,
        ]
    )
    class_probs = softmax_np(logits)
    latent_class = np.array(
        [rng.choice(3, p=class_probs[row_idx]) for row_idx in range(n_samples)]
    )

    # Class-specific probabilities for ten ordinal items after reverse scoring.
    low_profile = np.array([0.55, 0.24, 0.12, 0.07, 0.02])
    middle_profile = np.array([0.12, 0.20, 0.36, 0.22, 0.10])
    high_profile = low_profile[::-1]
    profiles = np.vstack([low_profile, middle_profile, high_profile])

    responses = {}
    for item_idx, item in enumerate(ITEM_COLUMNS):
        # Add a tiny item-specific tilt so profiles are not perfectly identical.
        tilt = (item_idx - (len(ITEM_COLUMNS) - 1) / 2) * 0.01
        item_values = np.empty(n_samples, dtype=float)
        for row_idx, class_idx in enumerate(latent_class):
            probs = profiles[class_idx].copy()
            probs[0] = max(0.01, probs[0] - tilt)
            probs[-1] = max(0.01, probs[-1] + tilt)
            probs = probs / probs.sum()
            code = rng.choice(LIKERT_LEVELS, p=probs)
            if item in REVERSE_SCORED_ITEMS:
                code = 6 - code
            item_values[row_idx] = code

        # Introduce a small amount of item-level missingness.
        missing = rng.random(n_samples) < 0.03
        item_values[missing] = np.nan
        responses[item] = item_values

    frame = pd.DataFrame(responses)
    frame["age"] = age
    frame["tenure_years"] = tenure
    frame["weekly_hours"] = weekly_hours
    frame["department"] = department
    frame["region"] = region
    frame["job_level"] = job_level
    frame["manager"] = manager
    frame["remote_worker"] = remote_worker
    frame["true_latent_class"] = latent_class
    return frame


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def choose_final_k(table: pd.DataFrame, fallback: int | None) -> int:
    """Choose K using convergence, stability, BIC, validation, and profiles."""

    usable = table[
        (table["fit_success"])
        & (table["converged"])
        & (~table["negligible_class"])
        & (~table["poorly_distinct_profiles"])
    ].copy()
    if usable.empty:
        if fallback is None:
            msg = "No class-count candidate fit successfully."
            raise RuntimeError(msg)
        return int(fallback)
    usable = usable.sort_values(
        ["selection_rank", "BIC", "validation_mean_log_likelihood"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    return int(usable.iloc[0]["K"])


if __name__ == "__main__":
    raise SystemExit(main())
