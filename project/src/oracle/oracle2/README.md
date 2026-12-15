# oracle2

Clean adaptation of the released Discovery Learning open-loop Oracle.

## Core behavior retained

- 28 SBI/physics features: 14 EFC50 values + 14 absolute EFC0→EFC50 changes.
- Operating coordinate: rounded `(temperature, charge C-rate, discharge C-rate)`.
- Per-condition ElasticNet base predictors.
- RBF-SVR meta-predictor from operating coordinate to the 29 ElasticNet parameters.
- Minimum 7 cells per training condition cluster.
- Released mutual-information feature-zeroing rule for underdetermined clusters.
- 5-fold random public-cell validation with the released hyperparameter search space.
- Cell-level and evaluation-group-level MAPE.

## Important distinction

`condition_cluster` is the 3-D coordinate used by the Oracle meta-predictor.
`evaluation_group` is the pouch-cell design/batch + condition grouping used only
for group-level metrics. These are intentionally separate.

## Normalization

`--normalization paper` reproduces the released code's transductive
normalization: feature mean/std are computed using both training and held-out
features. `--normalization train_only` is the leakage-free alternative.

## Typical run

From the project root:

```bash
python -m src.oracle.oracle2.run_oracle \
    models/inference_results/experimental_inference_mlp3_all.csv \
    --output-dir models/oracle2/mlp3
```

For a quick smoke test with fixed hyperparameters:

```bash
python -m src.oracle.oracle2.run_oracle \
    models/inference_results/experimental_inference_mlp3_all.csv \
    --output-dir models/oracle2/mlp3_smoke \
    --skip-tuning
```

If corrected ageing-condition columns are added later, select them explicitly:

```bash
python -m src.oracle.oracle2.run_oracle INPUT.csv \
    --output-dir OUT \
    --temperature-col oracle_temperature_C \
    --charge-rate-col oracle_charge_c_rate \
    --discharge-rate-col oracle_discharge_c_rate
```

If an exact evaluation-group column becomes available, pass `--group-col NAME`.
Otherwise groups are created from the most specific available cell identity
(`cell_type`, then `source_chemistry`, then `chemistry`) plus rounded operating
conditions.
