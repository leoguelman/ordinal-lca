#!/usr/bin/env python3
"""End-to-end ordinal LCA survey workflow.

Run with:

    python examples/fit_survey.py path/to/survey.csv --output-dir outputs/survey_lca

The CSV is expected to contain the ten Likert item columns and covariate
columns declared below. Update the column names/levels in this file to match
your survey instrument before running on real data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from ordinal_lca import OrdinalLCA, SurveyPreprocessor, fit_class_grid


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

LIKERT_LEVELS = [
    "Strongly disagree",
    "Disagree",
    "Neither agree nor disagree",
    "Agree",
    "Strongly agree",
]

ITEM_LEVELS = {item: LIKERT_LEVELS for item in ITEM_COLUMNS}

REVERSE_SCORED_ITEMS = {
    "q05_burnout",
    "q09_overload",
}

CONTINUOUS_COVARIATES = [
    "age",
    "tenure_years",
    "weekly_hours",
]

CATEGORICAL_COVARIATES = [
    "department",
    "region",
    "job_level",
]

BINARY_COVARIATES = [
    "manager",
    "remote_worker",
]


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    survey = pd.read_csv(args.csv_path)
    preprocessor = SurveyPreprocessor(
        item_columns=ITEM_COLUMNS,
        continuous_covariates=CONTINUOUS_COVARIATES,
        categorical_covariates=CATEGORICAL_COVARIATES,
        binary_covariates=BINARY_COVARIATES,
        item_levels=ITEM_LEVELS,
        reverse_scored_items=REVERSE_SCORED_ITEMS,
        dtype=args.dtype,
        drop_all_missing_items=True,
    )
    prepared = preprocessor.fit_transform(survey)
    if prepared.warnings:
        (output_dir / "preprocessing_warnings.txt").write_text(
            "\n".join(prepared.warnings) + "\n",
            encoding="utf-8",
        )

    base_model_kwargs = {
        "dtype": args.dtype,
        "maxiter": args.screening_maxiter,
        "tolerance": args.tolerance,
        "l2_membership": args.l2_membership,
        "l2_measurement": args.l2_measurement,
        "prediction_batch_size": args.prediction_batch_size,
    }
    grid = fit_class_grid(
        prepared.Y,
        prepared.X,
        range(1, 9),
        n_categories=preprocessor.n_categories_,
        validation_fraction=args.validation_fraction,
        random_seed=args.random_seed,
        screening_restarts=args.screening_restarts,
        n_finalists=args.n_finalists,
        finalist_restarts=args.finalist_restarts,
        model_kwargs=base_model_kwargs,
    )
    grid.table.to_csv(output_dir / "model_selection_table.csv", index=False)

    selected_k = select_final_k(grid.table, fallback=grid.recommended_k)
    selected_model = OrdinalLCA(
        n_classes=selected_k,
        n_categories=preprocessor.n_categories_,
        dtype=args.dtype,
        maxiter=args.final_maxiter,
        tolerance=args.tolerance,
        n_restarts=args.final_restarts,
        random_seed=args.random_seed,
        l2_membership=args.l2_membership,
        l2_measurement=args.l2_measurement,
        prediction_batch_size=args.prediction_batch_size,
    ).fit(prepared.Y, prepared.X)

    save_outputs(
        output_dir=output_dir,
        model=selected_model,
        preprocessor=preprocessor,
        prepared=prepared,
        reference_class=parse_reference_class(args.reference_class),
    )

    reloaded = OrdinalLCA.load(output_dir / "ordinal_lca_model.json")
    posterior_original = selected_model.predict_posterior_proba(
        prepared.Y,
        prepared.X,
        batch_size=args.prediction_batch_size,
    )
    posterior_reloaded = reloaded.predict_posterior_proba(
        prepared.Y,
        prepared.X,
        batch_size=args.prediction_batch_size,
    )
    np.testing.assert_allclose(posterior_original, posterior_reloaded, atol=1e-10)
    print(f"Selected K={selected_k}")
    print(f"Wrote artifacts to {output_dir}")
    print("Reloaded model reproduces posterior predictions.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="Input survey CSV.")
    parser.add_argument("--output-dir", default="outputs/survey_lca")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--random-seed", type=int, default=20260622)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--screening-restarts", type=int, default=2)
    parser.add_argument("--finalist-restarts", type=int, default=8)
    parser.add_argument("--final-restarts", type=int, default=12)
    parser.add_argument("--n-finalists", type=int, default=3)
    parser.add_argument("--screening-maxiter", type=int, default=150)
    parser.add_argument("--final-maxiter", type=int, default=600)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--l2-membership", type=float, default=1e-4)
    parser.add_argument("--l2-measurement", type=float, default=1e-4)
    parser.add_argument("--prediction-batch-size", type=int, default=4096)
    parser.add_argument(
        "--reference-class",
        default="class_0",
        help="Reference class label or integer index for coefficient export.",
    )
    return parser.parse_args()


def parse_reference_class(value: str) -> int | str:
    return int(value) if value.isdecimal() else value


def select_final_k(table: pd.DataFrame, fallback: int | None) -> int:
    """Select the final K using diagnostics a human should review.

    The automatic rule mirrors the package selection rule. In a substantive
    analysis, inspect `model_selection_table.csv` and class profiles before
    accepting this choice.
    """

    usable = table[
        (table["fit_success"])
        & (table["converged"])
        & (~table["negligible_class"])
        & (~table["poorly_distinct_profiles"])
    ].copy()
    if usable.empty:
        if fallback is None:
            msg = "No usable model was fit; inspect model_selection_table.csv"
            raise RuntimeError(msg)
        return int(fallback)
    usable = usable.sort_values(
        ["selection_rank", "BIC", "validation_mean_log_likelihood"],
        ascending=[True, True, False],
        kind="mergesort",
    )
    return int(usable.iloc[0]["K"])


def save_outputs(
    *,
    output_dir: Path,
    model: OrdinalLCA,
    preprocessor: SurveyPreprocessor,
    prepared,
    reference_class: int | str,
) -> None:
    model.save(output_dir / "ordinal_lca_model.json")
    with (output_dir / "survey_preprocessor.pkl").open("wb") as handle:
        pickle.dump(preprocessor, handle)

    diagnostics = model.diagnostics(
        prepared.Y,
        prepared.X,
        batch_size=model.config.prediction_batch_size,
    )
    posterior = model.predict_posterior_proba(
        prepared.Y,
        prepared.X,
        batch_size=model.config.prediction_batch_size,
    )
    modal_class = np.argmax(posterior, axis=1)
    modal_probability = np.max(posterior, axis=1)

    model.item_response_probabilities().to_dataframe().to_csv(
        output_dir / "class_item_response_probabilities.csv"
    )
    model.expected_item_scores().to_dataframe().to_csv(
        output_dir / "expected_class_item_scores.csv"
    )
    model.membership_coefficients(reference_class=reference_class).to_csv(
        output_dir / "covariate_coefficients_vs_reference.csv"
    )
    pd.DataFrame(
        posterior,
        index=pd.Index(prepared.row_ids, name="row_id"),
        columns=pd.Index(model.class_labels_, name="class"),
    ).to_csv(output_dir / "posterior_class_probabilities.csv")
    pd.DataFrame(
        {
            "row_id": prepared.row_ids,
            "modal_class": [model.class_labels_[idx] for idx in modal_class],
            "assignment_probability": modal_probability,
        }
    ).to_csv(output_dir / "modal_assignments.csv", index=False)
    diagnostics.restart_table.to_csv(
        output_dir / "restart_diagnostics.csv", index=False
    )
    pd.Series(
        {
            "converged": diagnostics.converged,
            "gradient_norm": diagnostics.gradient_norm,
            "raw_log_likelihood": diagnostics.raw_log_likelihood,
            "minimum_effective_class_size": diagnostics.minimum_effective_class_size,
            "average_maximum_posterior_probability": (
                diagnostics.average_maximum_posterior_probability
            ),
            "normalized_classification_entropy": (
                diagnostics.normalized_classification_entropy
            ),
            "warnings": " | ".join(diagnostics.warnings),
        }
    ).to_json(output_dir / "fit_diagnostics.json", indent=2)


if __name__ == "__main__":
    raise SystemExit(main())
