# Ordinal LCA Target-Scale Benchmark

Started: `2026-06-22T16:14:45.183889+00:00`
Completed: `2026-06-22T16:15:19.940047+00:00`

## Configuration

```json
{
  "n_samples": 77000,
  "n_items": 10,
  "n_covariates": 50,
  "n_categories": 5,
  "k_values": [
    3,
    5,
    7
  ],
  "dtype": "float64",
  "objective_repeats": 5,
  "gradient_repeats": 3,
  "lbfgs_iterations": 5,
  "prediction_batch_size": 4096,
  "seed": 20260622,
  "missing_rate": 0.02
}
```

## Devices

- `cpu` id `0`: cpu

## Performance Audit

- **pass**: No Python loop over N in response likelihood. response_log_likelihood_by_class loops over item_idx only.
- **pass**: No N x J x K x C temporary. Core stores K x J x C log_probs and accumulates N x K row_ll.
- **pass**: Item probabilities calculated once per parameter evaluation. ordered_log_probabilities is called once before the item loop.
- **pass**: Response likelihood accumulated item by item into N x K. Each item gathers from K x C and adds to row_ll.
- **pass**: Membership logits use matrix multiplication. membership_log_probabilities uses X_aug @ coefficients.
- **pass**: Dataset arrays are transferred once per fit. fit_with_restarts device_puts Y/X before the restart loop.
- **pass**: JIT compilation is reused across identical-shape restarts. Compiled objective/grad closures are created before restarts.
- **pass**: Prediction uses configurable row batches. OrdinalLCA._batch_response_covariates yields row batches.

## Benchmark Results

### K=3 on cpu:0

- Data transfer: `0.006539s`
- First JIT compile + evaluation: `0.378408s`
- Steady objective mean: `0.001447s`
- Objective+gradient mean: `0.003282s`
- Limited LBFGS: `3.504714s`
- Batched prior prediction: `0.161777s`
- Batched posterior prediction: `1.218557s`
- Posterior row-sum max abs error: `1.998e-15`
- Peak process RSS after prediction: `1236.39 MB`

### K=5 on cpu:0

- Data transfer: `0.005246s`
- First JIT compile + evaluation: `0.356263s`
- Steady objective mean: `0.001711s`
- Objective+gradient mean: `0.004383s`
- Limited LBFGS: `3.683854s`
- Batched prior prediction: `0.167065s`
- Batched posterior prediction: `1.266789s`
- Posterior row-sum max abs error: `2.220e-15`
- Peak process RSS after prediction: `1362.91 MB`

### K=7 on cpu:0

- Data transfer: `0.005407s`
- First JIT compile + evaluation: `0.334027s`
- Steady objective mean: `0.001836s`
- Objective+gradient mean: `0.005313s`
- Limited LBFGS: `3.400914s`
- Batched prior prediction: `0.172941s`
- Batched posterior prediction: `1.213442s`
- Posterior row-sum max abs error: `2.220e-15`
- Peak process RSS after prediction: `1385.14 MB`

## Float32 Versus Float64

- Subset N: `5000`
- Mean log likelihood difference: `1.901380e-07`
- Max item-probability difference: `7.324597e-08`
- Max posterior-membership difference: `1.440165e-06`
- float64 nonfinite: `False`
- float32 nonfinite: `False`

## Chunked Objective

No chunked objective is implemented by this benchmark script. The package should add an exact padded `lax.scan` chunked objective only if these full-batch measurements show problematic peak memory.
