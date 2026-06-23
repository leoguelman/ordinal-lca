# Ordinal LCA Model Specification

This document is the authoritative specification for the `ordinal_lca`
package.

## Scope

The MVP implements the data model, parameterization, validation surface,
preprocessing, initialization, full-batch numerical optimization, core
likelihood utilities, and public estimator for ordinal latent class regression.

## Dependencies

Runtime dependencies are limited to NumPy, pandas, SciPy, scikit-learn, JAX,
and JAXopt. Pytest is used for tests. The numerical likelihood core is
implemented with JAX and supports JAX gradients with respect to every
`ModelParams` parameter block. Full-batch fitting uses JAXopt LBFGS.

## Observed Data

- `Y` has shape `(N, J)`.
- `Y` contains integer ordinal responses `0, ..., C - 1`.
- Missing responses are encoded as `-1`.
- The MVP assumes every item has the same number of response categories `C`.
- `X` has shape `(N, P)`.
- `X` is numeric, dense, finite, and contains no intercept column.
- If `X is None`, the model uses `P = 0` and adds only the internal intercept.
- Covariates have no direct effects on individual response items in the MVP.

## Survey Preprocessing

`SurveyPreprocessor` prepares pandas DataFrames for the array-level model API.
It accepts item column names, continuous covariate names, nominal categorical
covariate names, binary covariate names, explicit ordered levels for each item,
and an optional collection of reverse-scored items.

Item processing:

- Responses are encoded as `0, ..., C - 1` using the declared ordered levels.
- Missing responses are encoded as `-1`.
- Values outside the declared item levels are rejected.
- Reverse-scored items are transformed after encoding as `C - 1 - code`, while
  missing values remain `-1`.
- All items must declare the same number of response categories in the MVP.
- Respondents with all response items missing are flagged in
  `PreparedData.all_items_missing` and recorded in `PreparedData.warnings`.
  `SurveyPreprocessor(drop_all_missing_items=True)` removes those rows.

Covariate processing uses a fitted scikit-learn `ColumnTransformer`:

- Continuous variables use median imputation followed by standardization.
- Binary variables use most-frequent imputation and are retained as dense
  numeric columns.
- Nominal variables use most-frequent imputation and one-hot encoding with one
  category dropped per variable.
- Unknown nominal categories are ignored during transform.
- The transformed matrix is dense and cast to the configured floating-point
  dtype.
- Constant transformed columns and exact duplicate transformed columns are
  removed with recorded warnings.

`PreparedData` retains `Y`, `X`, row identifiers, item names, transformed
feature names, the fitted covariate transformer, all-missing response flags,
recorded warnings, and removed transformed feature names.

## Synthetic Simulation

`simulate_ordinal_lca(...)` generates model-ready synthetic datasets for tests,
examples, and recovery checks.

Generated quantities:

- Correlated continuous covariates.
- Optional binary covariates.
- Optional nominal categorical covariates encoded as dense one-hot columns
  with one level dropped per variable.
- Zero-sum full multinomial membership coefficients and their Helmert
  parameterization.
- Ordered item cutpoints encoded as `cutpoint_base` and `cutpoint_gap_raw`.
- Zero-sum class/item effects and their Helmert parameterization.
- Latent classes drawn conditional on covariates.
- Ordinal item responses drawn conditional on latent class.
- Optional missing response values encoded as `-1`.
- True membership probabilities, item response probabilities, latent classes,
  model parameters, feature names, class/item effects, and cutpoints.

`SimulatedData` stores `Y`, `X`, `latent_classes`,
`membership_probabilities`, `item_response_probabilities`, `params`,
`full_membership_coefficients`, `eta`, `cutpoints`, `feature_names`,
raw/generated covariate blocks, the missingness mask, and
`min_cutpoint_gap`.

## Latent Classes

There are `K` latent classes. The respondent-level class is analytically
marginalized using `logsumexp`. Implementations must not instantiate discrete
respondent-level class variables and must not create an `(N, J, K, C)` tensor.

`K = 1` is supported. In that case, membership logits are zero, there are no
class contrasts, and class/item locations are zero.

## Helmert Parameterization

The model uses a `K x (K - 1)` orthonormal Helmert basis `H`.

Membership logits:

```text
X_aug = [1, X]
membership_logits = X_aug @ A @ H.T
```

Measurement locations:

```text
eta = H @ D
```

## Parameter Shapes

Let `X` have `P` columns, `Y` have `J` items, the model have `K` classes, and
each item have `C` categories.

- `A`: `(P + 1, K - 1)`
- `D`: `(K - 1, J)`
- `cutpoint_base`: `(J,)`
- `cutpoint_gap_raw`: `(J, C - 2)`

For `K = 1`, `A` has shape `(P + 1, 0)` and `D` has shape `(0, J)`.
For `C = 2`, `cutpoint_gap_raw` has shape `(J, 0)`.

## Cutpoints

Each item has `C - 1` ordered cutpoints. The first cutpoint is
`cutpoint_base[j]`. Later cutpoints are formed by adding positive gaps:

```text
gap[j, c] = softplus(cutpoint_gap_raw[j, c]) + min_cutpoint_gap
cutpoints[j, 0] = cutpoint_base[j]
cutpoints[j, m] = cutpoint_base[j] + sum(gap[j, 0:m])
```

`min_cutpoint_gap` must be positive.

## Ordered-Logistic Measurement Model

Given class `k`, item `j` follows an ordered-logistic model with shared
item-specific cutpoints and class/item location `eta[k, j]`.

For category `c`:

```text
Pr(Y_ij = 0 | z_i = k) = sigmoid(tau[j, 0] - eta[k, j])
Pr(Y_ij = c | z_i = k) =
    sigmoid(tau[j, c] - eta[k, j])
    - sigmoid(tau[j, c - 1] - eta[k, j])
Pr(Y_ij = C - 1 | z_i = k) = 1 - sigmoid(tau[j, C - 2] - eta[k, j])
```

Missing responses (`Y_ij = -1`) contribute zero item log likelihood.

## Objective

The fitting objective is mean negative log likelihood plus configurable L2
penalties:

```text
objective = -mean_i logsumexp_k(
    log Pr(z_i = k | X_i) + sum_observed_j log Pr(Y_ij | z_i = k)
) + l2_penalty
```

By default, the membership intercept row `A[0, :]` is not penalized. The MVP L2
penalty is:

```text
l2_membership * sum(A[1:, :] ** 2) + l2_measurement * sum(D ** 2)
```

Cutpoint parameters are not penalized in the MVP.

## Optimization

`fit_with_restarts(Y, X, config)` uses exact full-batch JAXopt LBFGS. It does
not run stochastic minibatch optimization.

- The objective is the mean penalized negative marginal log likelihood.
- The unpenalized total and mean log likelihood are recorded separately.
- The training arrays are transferred to the JAX device once per fit.
- One JIT-compiled objective/gradient closure is reused across all restarts
  with the same fit dimensions.
- Restarts run sequentially by default.
- The lowest finite penalized objective among converged restarts is selected.
- If no restart converges, the best finite restart is returned and the overall
  `FitResult.converged` flag is `False`.

Each restart records:

- `seed`
- `initialization_objective`
- `final_objective`
- `total_log_likelihood`
- `mean_log_likelihood`
- `converged`
- `optimizer_status`
- `iterations`
- `gradient_norm`
- `nan_or_inf_occurred`
- `effective_class_proportions`

Fit validation rejects mismatched row counts, incorrect response coding, NaNs
or infinities in `X`, invalid `K` or `C`, all-response-missing rows, and items
with fewer than two observed response categories.

## Class Canonicalization

After fitting, saved parameters are canonicalized so class labels are stable
across restarts and serializations.

- Expected category scores are calculated for every class and item from the
  decoded item response probabilities.
- By default, each class is ordered by its mean expected response over all
  items.
- `OrdinalLCA(..., class_ordering_items=..., class_ordering_item_weights=...)`
  can restrict or weight ordering items. `canonicalize_classes(...)` exposes
  the same operation after fitting.
- Reverse-coded items are assumed to have already been corrected during
  preprocessing.
- Classes are sorted from lowest to highest ordering score.
- Nearly tied ordering scores use the expected item profile and then the
  original class index as a stable secondary rule.
- The same permutation is applied to item effects, item response
  probabilities, priors/posteriors, and full membership coefficients.
- Permuted zero-sum item effects and membership coefficients are projected back
  into the Helmert parameterization so `ModelParams` remain internally
  consistent.

## Initialization

`make_initial_params(data, config, seed)` accepts `PreparedData` or a `(Y, X)`
tuple and returns a `ModelParams` object.

Empirical cutpoints:

- For each item, marginal category counts are computed over observed responses.
- Each category receives `0.5` pseudo-counts.
- Cumulative probabilities through category `C - 2` are converted to logits.
- The first cutpoint is stored as `cutpoint_base`.
- Cutpoint gaps are encoded as `cutpoint_gap_raw` so that
  `decode_cutpoints(cutpoint_base, cutpoint_gap_raw, min_cutpoint_gap)`
  reconstructs strictly increasing cutpoints.
- Cumulative probabilities are clipped only to avoid infinite logits, and gaps
  are widened only as needed to satisfy the configured minimum gap.

Initial classes for `K > 1`:

- Missing responses are median-imputed only for initialization.
- Each ordinal item is scaled by `C - 1`, giving values approximately in
  `[0, 1]`.
- `MiniBatchKMeans` is run on these scaled ordinal item columns without
  one-hot encoding responses.
- Empty or extremely small clusters trigger retries with new seeds. For small
  datasets the minimum acceptable cluster size is `1`; for larger datasets it
  is `max(2, ceil(0.01 * N))`.
- If repeated MiniBatchKMeans attempts cannot satisfy the threshold but all
  clusters are non-empty, the best attempt is used. If all attempts contain an
  empty cluster, a deterministic balanced score split is used as a fallback.

Initial item effects:

- Cluster mean responses are calculated item by item, ignoring missing values.
- If a cluster has no observed responses for an item, the marginal item mean is
  used for that cluster/item cell.
- Centered class/item mean differences are scaled by `C - 1`, multiplied by a
  conservative constant, clipped to moderate magnitudes, and centered over
  classes.
- The zero-sum `eta` matrix is projected into the Helmert parameterization with
  `D = H.T @ eta`.

Initial membership model:

- Initial class proportions use `0.5` pseudo-counts.
- Intercept logits are centered log class proportions.
- The centered intercept logits are projected into the Helmert contrast
  parameterization.
- All membership slopes are initialized at zero.

Multiple restarts:

- `make_restart_initializations(data, config)` returns `config.n_restarts`
  parameter structures.
- The first restart is the deterministic data-driven initialization.
- Later restarts add reproducible Gaussian jitter to membership slopes, item
  effects, and cutpoint parameters.
- Cutpoint jitter is applied to `cutpoint_base` and `cutpoint_gap_raw`, so
  decoded cutpoints remain ordered by construction.

For `K = 1`, initialization returns correctly shaped empty contrast arrays for
`A` and `D` and initializes only cutpoint parameters.

## Typed Structures

### `FitConfig`

Fields:

- `n_classes`
- `n_categories`
- `dtype`
- `maxiter`
- `tolerance`
- `n_restarts`
- `random_seed`
- `l2_membership`
- `l2_measurement`
- `min_cutpoint_gap`
- `prediction_batch_size`
- `lbfgs_history_size`
- `lbfgs_linesearch`
- `lbfgs_linesearch_init`
- `lbfgs_maxls`
- `lbfgs_min_stepsize`
- `lbfgs_max_stepsize`

Validation:

- `n_classes >= 1`
- `n_categories >= 2`
- `dtype in {"float32", "float64"}`
- `maxiter >= 1`
- `tolerance > 0`
- `n_restarts >= 1`
- `random_seed is None or random_seed >= 0`
- `l2_membership >= 0`
- `l2_measurement >= 0`
- `min_cutpoint_gap > 0`
- `prediction_batch_size >= 1`
- `lbfgs_history_size >= 1`
- `lbfgs_linesearch in {"backtracking", "zoom", "hager-zhang"}`
- `lbfgs_linesearch_init in {"increase", "max", "current"}`
- `lbfgs_maxls >= 1`
- `0 < lbfgs_min_stepsize <= lbfgs_max_stepsize`

### `ModelDimensions`

Fields:

- `n_samples`
- `n_items`
- `n_covariates`
- `n_classes`
- `n_categories`

Derived properties:

- `n_membership_features = n_covariates + 1`
- `n_class_contrasts = n_classes - 1`

### `ModelParams`

Fields:

- `A`
- `D`
- `cutpoint_base`
- `cutpoint_gap_raw`

`ModelParams.validate(dimensions)` checks all parameter shapes against the
shape contract above.

### `RestartResult`

Fields:

- `seed`
- `success`
- `objective_value`
- `params`
- `n_iter`
- `message`
- `initialization_objective`
- `final_objective`
- `total_log_likelihood`
- `mean_log_likelihood`
- `converged`
- `optimizer_status`
- `iterations`
- `gradient_norm`
- `nan_or_inf_occurred`
- `effective_class_proportions`

### `FitResult`

Fields:

- `params`
- `config`
- `dimensions`
- `objective_value`
- `converged`
- `n_iter`
- `restarts`
- `total_log_likelihood`
- `mean_log_likelihood`
- `message`

`FitResult` validates `params` against `dimensions` at construction time.

## Public Estimator API

### `OrdinalLCA(...)`

Constructor arguments mirror `FitConfig`:

```python
OrdinalLCA(
    n_classes,
    n_categories,
    *,
    dtype="float64",
    maxiter=500,
    tolerance=1e-6,
    n_restarts=1,
    random_seed=None,
    l2_membership=0.0,
    l2_measurement=0.0,
    min_cutpoint_gap=1e-3,
    prediction_batch_size=2048,
    lbfgs_history_size=10,
    lbfgs_linesearch="zoom",
    lbfgs_linesearch_init="increase",
    lbfgs_maxls=30,
    lbfgs_min_stepsize=1e-6,
    lbfgs_max_stepsize=1.0,
    class_ordering_items=None,
    class_ordering_item_weights=None,
)
```

### `fit(Y, X=None)`

Validates `Y` and `X`, runs full-batch LBFGS restarts, returns `self`, and
populates:

- `params_`
- `fit_result_`
- `n_features_in_`
- `n_items_`
- `n_categories_`
- `converged_`

### `predict_prior_proba(X, batch_size=None)`

Returns prior class probabilities `P(class | covariates)` with shape `(N, K)`.

### `predict_posterior_proba(Y, X=None, batch_size=None)`

Returns posterior class probabilities `P(class | responses, covariates)` with
shape `(N, K)`. Prediction is batched by `prediction_batch_size` unless an
explicit `batch_size` is supplied.

### `predict_class_proba(Y, X=None)`

Backward-compatible alias for `predict_posterior_proba`.

### `predict(Y, X=None)`

Requires a fitted `FitResult` and returns modal posterior class labels with
shape `(N,)`. The posterior probabilities used to form the modal assignments
are retained as `last_posterior_proba_`.

### `score_samples(Y, X=None, batch_size=None)`

Returns respondent-level marginal log likelihoods with shape `(N,)`.

### `score(Y, X=None)`

Returns the mean marginal log likelihood without L2 penalties.

### `item_response_probabilities()`

Returns a labelled `K x J x C` result.

### `expected_item_scores()`

Returns a labelled `K x J` result.

### `membership_coefficients(reference_class=0)`

Returns a pandas DataFrame of class membership coefficients for each class
versus the chosen reference class. The reference class column is zero.

### `class_proportions(Y, X=None)`

Returns mean posterior memberships with shape `(K,)`.

### `diagnostics(Y, X=None, batch_size=None)`

Returns a `DiagnosticsResult` containing class proportions, minimum effective
class size, average maximum posterior probability, normalized classification
entropy, item profiles, item response probabilities, restart table,
convergence information, selected gradient norm, raw log likelihood, and
warnings for very small or poorly separated classes.

### `save(path)`, `load(path)`, `to_dict()`, and `from_dict(state)`

Serialize and restore numerical parameters and model metadata as JSON-compatible
state. This avoids relying only on an opaque pickle for numerical model state.

### `get_params(deep=True)` and `set_params(**params)`

Provide a small scikit-learn-style parameter surface. `set_params` clears any
existing fitted state.

## Model Comparison

`fit_class_grid(Y, X, k_values, *, n_categories, validation_fraction=0.2,
random_seed=None, screening_restarts=2, finalist_k_values=None,
n_finalists=0, finalist_restarts=None, model_kwargs=None,
min_class_proportion=0.01, min_profile_distance=0.05,
restart_stability_tolerance=1e-3)` fits a grid of class counts sequentially.

Model comparison behavior:

- A single random train/validation split is created once and reused for every
  `K`.
- Screening fits use `screening_restarts`.
- Explicit `finalist_k_values` and/or the top `n_finalists` screening fits may
  be refit with `finalist_restarts`.
- Every attempted screening and finalist fit is recorded, including failures.
- Fits are sequential so multiple full datasets are not launched onto the
  accelerator simultaneously.

For the shared-cutpoint MVP, the free parameter count is:

```text
q = (K - 1) * (P + 1 + J) + J * (C - 1)
```

where `P` is the transformed covariate count used by the model.

`ClassGridResult` contains:

- `table`: a tidy pandas DataFrame.
- `fits`: machine-readable `GridSearchFit` records containing `K`, stage,
  model, fit result, success flag, and error message.
- `train_indices` and `validation_indices`.
- `recommended_k` and `recommended_stage`.
- `selection_rule`.
- `approximate_information_criteria`, indicating whether nonzero L2 penalties
  were used during fitting.

The result table reports:

- `K`
- `stage`
- `q`
- training total log likelihood
- validation mean log likelihood
- AIC and BIC
- convergence
- gradient norm
- minimum posterior class proportion
- mean maximum posterior probability
- normalized entropy
- number of successful restarts
- difference between the two best restart likelihoods
- profile distinctness and failure metadata

AIC and BIC are computed from the unpenalized training likelihood. If either
L2 penalty is nonzero, they are labelled as approximate penalized-fit
information criteria because the estimates came from a penalized objective.

The documented selection rule never selects by entropy alone. It ranks the
latest usable fit for each `K` by:

1. convergence and restart stability
2. BIC and validation mean log likelihood
3. absence of negligible classes
4. interpretable and distinct item profiles

Entropy is reported as a diagnostic for classification sharpness, not as the
primary model selection criterion.

## Public Utility API

- `PreparedData` stores preprocessed response arrays, covariate arrays, row
  identifiers, item names, transformed feature names, the fitted covariate
  transformer, all-missing response flags, warnings, and removed feature names.
- `LabelledArray` stores a numerical array with class, item, and optional
  category labels.
- `DiagnosticsResult` stores fitted-model diagnostic summaries.
- `SimulatedData` stores synthetic arrays and true generation quantities.
- `ClassGridResult` stores the tidy model-comparison table, attempted fits,
  shared split indices, and recommendation metadata.
- `GridSearchFit` stores one attempted class-count fit.
- `SurveyPreprocessor(...)` provides `fit`, `transform`, and `fit_transform`
  for pandas survey DataFrames.
- `simulate_ordinal_lca(...)` generates model-ready synthetic ordinal LCA
  datasets.
- `make_initial_params(data, config, seed)` returns one data-driven
  `ModelParams` initialization.
- `make_restart_initializations(data, config)` returns the deterministic first
  initialization plus jittered restart initializations.
- `validate_data(Y, X, config)` returns validated `(Y, X, ModelDimensions)`.
- `add_intercept(X)` prepends the internal intercept.
- `helmert_basis(K, dtype)` returns the `K x (K - 1)` orthonormal zero-sum
  basis.
- `initialize_params(dimensions, config, rng=None)` returns shape-valid
  `ModelParams`.
- `decode_cutpoints(base, gap_raw, min_gap)` returns `(J, C - 1)` strictly
  increasing cutpoints.
- `decode_item_effects(D, H)` returns `(K, J)` zero-sum class/item locations.
- `decode_membership_coefficients(A, H)` returns `(P + 1, K)` full zero-sum
  membership coefficients.
- `ordered_log_probabilities(eta, cutpoints)` returns `(K, J, C)` stable
  ordered-logistic log probabilities. Middle categories are computed using a
  stable `log1mexp` transform rather than subtracting two probabilities.
- `response_log_likelihood_by_class(params, Y, min_cutpoint_gap=1e-3)` returns
  `(N, K)` response log likelihoods. The two-argument call uses the default
  `FitConfig.min_cutpoint_gap`; config-aware objective wrappers pass the
  configured value.
- `membership_log_probabilities(params, X)` internally adds the intercept and
  returns `(N, K)` log-softmax probabilities.
- `marginal_log_likelihood_per_row(params, Y, X, min_cutpoint_gap=1e-3)`
  returns `(N,)` respondent-level marginalized log likelihoods.
- `posterior_responsibilities(params, Y, X, min_cutpoint_gap=1e-3)` returns
  `(N, K)` posterior class probabilities.
- `penalized_objective(params, Y, X, config)` returns the scalar mean negative
  marginal log likelihood plus configured L2 penalties.
- `total_log_likelihood(params, Y, X, config)` returns the unpenalized total
  marginal log likelihood.
- `objective_and_total_log_likelihood(params, Y, X, config)` returns both the
  penalized objective and unpenalized total log likelihood.
- `cutpoints_from_params(params, min_cutpoint_gap)` returns `(J, C - 1)`
  cutpoints.
- `membership_logits(X, params, n_classes, dtype)` returns `(N, K)` logits.
- `class_locations(params, n_classes, dtype)` returns `(K, J)` locations.
- `ordered_logistic_log_probs(eta, cutpoints)` returns `(K, J, C)` log
  probabilities.
- `respondent_log_likelihood(Y, X, params, config)` returns `(N,)`
  marginalized log likelihoods.
- `mean_negative_log_likelihood(Y, X, params, config)` returns the scalar
  objective.
- `posterior_class_probabilities(Y, X, params, config)` returns `(N, K)`.
- `fit_with_restarts(Y, X, config)` returns a `FitResult` from full-batch
  JAXopt LBFGS restarts.
- `count_free_parameters(dimensions)` returns the MVP free parameter count.
- `information_criteria(log_likelihood, n_parameters, n_samples)` returns AIC
  and BIC.
- `fit_class_grid(Y, X, k_values, n_categories=...)` returns a
  `ClassGridResult` for sequential class-count comparison.
- `normalized_entropy(class_probabilities)` returns posterior entropy scaled
  to `[0, 1]` for `K > 1` and `0` for `K = 1`.

## Implementation Notes and Decisions

- The core likelihood may allocate `(K, J, C)` class/item/category log
  probabilities, but it must not allocate `(N, J, K, C)`.
- Input validation rejects any column of `X` that is entirely equal to `1.0` as
  an explicit intercept column. This is a conservative MVP check; future
  versions may make intercept detection configurable if users need all-one
  substantive covariates.
- The MVP stores `dtype` as a normalized NumPy dtype. When `dtype="float64"`,
  JAX x64 support is enabled and verified so the package does not silently use
  float32 while claiming float64.
- No unresolved model-spec decisions are currently left open.
