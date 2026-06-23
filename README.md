# ordinal-lca

`ordinal-lca` is a minimal, production-usable Python package for ordinal
latent class regression with concomitant covariates. It fits latent classes
using full-batch JAX/JAXopt optimization while analytically marginalizing the
respondent-level class with `logsumexp`.

The authoritative model specification is in
[docs/model_spec.md](docs/model_spec.md).

## Installation

Create an environment with the tested pins:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e .
```

For development:

```bash
python -m pip install -e ".[test]"
python -m pytest -m "not slow"
python -m pytest -m slow
```

## Minimal Example

This example creates a small synthetic 1-5 Likert survey, preprocesses it,
fits a 2-class model, and computes posterior class membership probabilities
for every observation.

```python
import numpy as np
import pandas as pd

from ordinal_lca import OrdinalLCA, SurveyPreprocessor

rng = np.random.default_rng(123)

item_columns = ["q1", "q2", "q3", "q4"]
likert_levels = [1, 2, 3, 4, 5]
n = 100

# Create raw survey-like data. These item responses are intentionally 1-5;
# SurveyPreprocessor will encode them to the model's required 0-4 scale.
df = pd.DataFrame(
    {
        item: rng.choice(likert_levels, size=n, p=[0.15, 0.20, 0.25, 0.25, 0.15])
        for item in item_columns
    }
)
df["age"] = rng.normal(40, 10, size=n)
df["department"] = rng.choice(["Sales", "Engineering", "Operations"], size=n)
df["remote_worker"] = rng.integers(0, 2, size=n)

# Declare the item scale, mixed covariates, and any reverse-scored items.
preprocessor = SurveyPreprocessor(
    item_columns=item_columns,
    continuous_covariates=["age"],
    categorical_covariates=["department"],
    binary_covariates=["remote_worker"],
    item_levels={item: likert_levels for item in item_columns},
    reverse_scored_items={"q4"},
    drop_all_missing_items=True,
)

prepared = preprocessor.fit_transform(df)

model = OrdinalLCA(
    n_classes=2,
    n_categories=5,
    n_restarts=2,
    maxiter=100,
    random_seed=123,
)
model.fit(prepared.Y, prepared.X)

# posterior has shape N x K. Each row sums to 1.
posterior = model.predict_posterior_proba(prepared.Y, prepared.X)

posterior_df = pd.DataFrame(
    posterior,
    index=prepared.row_ids,
    columns=model.class_labels_,
)
assignments = posterior_df.idxmax(axis=1)
assignment_probability = posterior_df.max(axis=1)

print(posterior_df.head())
print(assignments.head())
print(assignment_probability.head())
```

## Basic Workflow

1. Use `SurveyPreprocessor` to encode ordinal items and transform covariates.
2. Use `fit_class_grid` to screen candidate class counts.
3. Review convergence, restart stability, BIC, validation likelihood, class
   size, entropy, and item profiles.
4. Refit the selected `K` on all observations with more restarts.
5. Export posterior probabilities, modal assignments, item profiles,
   membership coefficients, diagnostics, and the JSON model state.

A complete script is available at
[examples/fit_survey.py](examples/fit_survey.py).

```bash
python examples/fit_survey.py survey.csv --output-dir outputs/survey_lca
```

For a fully self-contained demo that creates synthetic 1-5 Likert data first:

```bash
python examples/end_to_end_synthetic.py --output-dir outputs/synthetic_lca
```

## Model Summary

The MVP assumes:

- `Y` is an `N x J` ordinal response matrix with values `0, ..., C - 1`.
- Missing responses are encoded as `-1`.
- `X` is an `N x P` dense numeric covariate matrix with no intercept column.
- Covariates predict latent class membership only.
- Item responses follow an ordered-logistic measurement model within class.
- Item cutpoints are shared across classes.
- Class/item locations are represented with a zero-sum Helmert
  parameterization.
- The respondent-level latent class is marginalized analytically.

## Important Limitations

- Covariates enter class membership only.
- The MVP uses shared item cutpoints across classes.
- The MVP assumes a common response scale across items.
- Local independence is assumed within class.
- Weak classes and local optima require multiple starts.
- Modal class labels do not represent certainty; always inspect posterior
  probabilities.
- Information criteria from penalized estimates are approximate.
- This is a one-step concomitant-variable model, not a corrected three-step
  analysis.
- Direct item effects and differential item functioning are not included.

## Large Datasets

For data on the order of tens of thousands of respondents, see
[docs/large_dataset_workflow.md](docs/large_dataset_workflow.md). The benchmark
harness in [benchmarks/benchmark_target_scale.py](benchmarks/benchmark_target_scale.py)
measures data transfer, JIT compilation, objective/gradient evaluation, limited
LBFGS, batched prediction, and measurable memory at `N = 77_000`, `J = 10`,
`P = 50`, `C = 5`, and `K in {3, 5, 7}`.

## Outputs

The estimator can save and reload numerical state without relying only on
pickle:

```python
model.save("ordinal_lca_model.json")
reloaded = OrdinalLCA.load("ordinal_lca_model.json")
```

For fitted survey pipelines, the example saves the `SurveyPreprocessor` with
standard-library `pickle` because it contains a fitted scikit-learn
`ColumnTransformer`.
