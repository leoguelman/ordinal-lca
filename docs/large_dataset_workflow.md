# Large Dataset Workflow

This guide describes a practical workflow for fitting the MVP ordinal LCA model
on large survey data, such as `N = 77,000`, `J = 10`, `P = 50`, `C = 5`, and
`K` between 3 and 7.

## 1. Prepare Data Once

Use `SurveyPreprocessor` to convert survey data into contiguous arrays:

- `Y`: integer responses with missing items encoded as `-1`.
- `X`: dense numeric covariates in the requested dtype.
- transformed feature names, row identifiers, item names, and preprocessing
  warnings.

Rows with all response items missing should be removed or explicitly handled
before fitting. They provide no measurement likelihood and are rejected by the
model-fitting validation path.

## 2. Start With Exact Full-Batch Fits

The MVP optimizer is exact full-batch LBFGS. It is not a stochastic minibatch
model. For each candidate class count:

1. Transfer `Y` and `X` to the JAX device once per fit.
2. Compile the objective/gradient once for a fixed shape.
3. Run restarts sequentially.
4. Reuse the compiled functions across restarts with identical dimensions.

The numerical core is designed so that:

- There is no Python loop over respondents.
- There is no `N x J x K x C` temporary.
- Item response probabilities are computed once per parameter evaluation as a
  small `K x J x C` array.
- Response likelihood accumulates item by item into an `N x K` array.
- Membership logits use matrix multiplication.
- Prediction uses configurable row batches.

## 3. Benchmark the Hardware

Run:

```bash
python benchmarks/benchmark_target_scale.py --devices available
```

The benchmark writes:

- `benchmarks/results/target_scale_benchmark.json`
- `benchmarks/results/target_scale_benchmark.md`

It measures:

- data transfer
- first JIT compilation plus evaluation
- repeated steady-state objective evaluations
- repeated objective-and-gradient evaluations
- a limited-iteration LBFGS fit
- batched prior and posterior prediction
- peak process memory and device memory where JAX exposes it

It benchmarks CPU and any available accelerator without assuming an accelerator
is present.

## 4. Choose Candidate K Values

Use `fit_class_grid` for screening:

- Fit `K = 1, ..., 8` sequentially.
- Reuse one train/validation split for every `K`.
- Use a small number of restarts for screening.
- Refit the top two or three candidates with more restarts.
- Record failed and successful fits.

Do not select by entropy alone. Prioritize:

1. convergence and restart stability
2. BIC and validation mean log likelihood
3. absence of negligible classes
4. interpretable and distinct item profiles

Entropy and average maximum posterior probability are useful diagnostics for
classification sharpness, but they do not replace likelihood, stability, or
substantive profile review.

## 5. Refit the Final K

After selecting `K`, fit the final model on all prepared observations using
more restarts and enough LBFGS iterations for the analysis. Save:

- JSON model metadata and numerical parameters
- fitted preprocessor
- model-selection table
- class item-response probabilities
- expected class/item scores
- covariate coefficients versus a declared reference class
- posterior class probabilities
- modal assignments and assignment probabilities
- restart diagnostics

The example script at `examples/fit_survey.py` implements this workflow.

## 6. Interpret Carefully

Important limitations:

- Covariates enter class membership only.
- The MVP uses shared item cutpoints across classes.
- The MVP assumes a common response scale across items.
- Local independence is assumed within class.
- Weak classes and local optima require multiple starts.
- Modal class labels do not represent certainty.
- Information criteria from penalized estimates are approximate.
- This is a one-step concomitant-variable model, not a corrected three-step
  analysis.
- Direct item effects or differential item functioning are not included.

## 7. When to Consider Chunking

First benchmark exact full-batch fitting. Add an exact chunked objective only if
measured peak memory is problematic on the target hardware.

If chunking is introduced later, it must:

- accumulate the exact total log likelihood, not a stochastic estimate
- use fixed-size padded batches
- include a mask for padded rows
- use `jax.lax.scan`
- produce gradients that agree with the unchunked objective on a smaller
  dataset
- preserve full-batch LBFGS semantics

Do not replace LBFGS with stochastic minibatch Adam just to make a benchmark
look cheaper.
