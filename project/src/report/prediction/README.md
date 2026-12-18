# Lifetime prediction benchmark

Install the files in `project/src/report/prediction/` (the supplied ZIP already
contains this path). Run commands from the repository root in the project virtual
environment. Requires NumPy, pandas, scikit-learn and joblib.

## 1. Prepare once

```bash
module load python3/3.13.11
source .venv/bin/activate
python3 project/src/report/prediction/prepare_prediction_data.py
```

Reads seven existing inference CSVs (see the paths in `FILES` in the preparation
script). The preparation fails on inconsistent identifiers or metadata, excludes
censored cells, lifetimes <=70 EFC and any cells with an unavailable finite
representation/operating conditions. It uses stage EFC0 and EFC50 values, with
signed differences, and standardizes columns across all **eligible** cells
(including outer test features). The five log-scale physical parameters are
already logged in the source files. Initial stoichiometries are omitted in favor
of the five derived features. Targets remain in EFC. No labels enter scaling.

Expected: 348 paired cells, 265 eligible, 9 chemistries, 15 feature sets.
The shared dataset (`benchmark.npz`) and scaling metadata (`benchmark.json`)
are saved in `project/models/report/prediction/`.

## 2. Optional smoke test

Test each search with one outer fold (within chemistry: one entire chemistry)
and the conditions and refined MLP feature sets. Use separate output folders
so that the test cannot overwrite full results.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for search in loocv loco within_chemistry; do
    python3 -u project/src/report/prediction/search_${search}.py \
        --workers 2 --limit 1 --features conditions mlp_v3 \
        --output-dir project/models/report/prediction/smoke_${search}
done
```

## 3. Submit full jobs

```bash
mkdir -p outputs
bsub < project/src/report/prediction/batch_loocv.sh
bsub < project/src/report/prediction/batch_loco.sh
bsub < project/src/report/prediction/batch_within_chemistry.sh
```

Each job uses 24 single-threaded workers on one host. The wall times are initial
requests (12h global, 4h LOCO, 24h within); adjust to queue policy and observed
runtime. Jobs write distinct output directories. `--workers`, `--features`,
`--models`, `--data` and `--output-dir` are optional CLI overrides.
A partial `--limit` run must not write to the full output directory.

## Protocol

* Global LOOCV: 265 outer cell folds; inner five-fold CV stratified by chemistry,
  minimize pooled inner OOF MAPE.
* Within chemistry: 265 outer cell folds, training and inner LOOCV restricted
  to the held-out cell's chemistry. Unordered pairs of held-out cells share
  the same training set, so both inner predictions are obtained with one fit.
  This is mathematically equivalent to ordinary nested LOOCV.
* LOCO: nine outer chemistry folds (PA, PBC and PD treated separately as agreed),
  eight inner chemistry folds each; minimize chemistry-macro MAPE.
* Regression families are compared separately; no outer-label-based model selection.
* Baselines: training-set mean in all experiments and same-chemistry mean
  in global LOOCV (equivalent to within-chemistry mean in that experiment).
  Conditions-only is tested with all eight model families.
* Predictions are direct, untransformed EFC. No clipping of negative lifetimes:
  they are counted and penalized by prediction metrics. GP internally centers and
  scales its training targets for numerical conditioning and returns EFC.
* All randomness uses seed 42. For untuned OLS, no unnecessary inner fit is made.
  For tied scores the first predefined candidate is used.

## Small predefined model grids

| Model | Candidates | Other settings |
|---|---|---|
| OLS | 1 | LinearRegression |
| Ridge | alpha = 0.1, 10, 100 | |
| Elastic Net | alpha = 1, 10, 100 | l1_ratio = 0.5 |
| PLS | components = 1, 3, 6 | restricted by p, smallest inner n-1 and centered training rank; no further scaling |
| RBF SVR | C = 100, 1000; gamma = 0.1/p, 1/p | epsilon = 10 EFC |
| GP | alpha = 0.01, 0.1; length scale = sqrt(p), 2 sqrt(p) | fixed RBF kernel, no extra kernel optimization |
| RF | max_depth = 3, unlimited | 32 trees, min_samples_leaf = 1 |
| GB | max_depth = 1, 2 | 50 trees, learning_rate = 0.1 |

PLS uses the training mean if centered training rank is zero or training lifetimes are constant. Selected components are requested upper bounds, capped on each fit. Here p is the number of input features. These are deliberately modest initial
grids, not exhaustive optimization. All feature representations share the same
rules. High-dimensional OLS can be ill-conditioned or extrapolate heavily;
it is an unregularized reference, not a preferred predictor.

## Results

Separate folders under `project/models/report/prediction/`:
`loocv/`, `loco/`, `within_chemistry/`.

Each contains:

* `cell_predictions.csv`: one out-of-fold prediction per eligible cell,
  feature set and model. Join on cell_id, feature, model to compare global
  and within-chemistry predictions.
* `hyperparameters.csv`: selected parameters and inner MAPE, fold and training
  size. Untuned/single-candidate methods have empty inner MAPE.
* `chemistry_metrics.csv`: MAPE (%), MAE, RMSE (EFC), R² and negative counts by chemistry.
* `summary.csv`: pooled metrics and chemistry-macro MAPE.
* `run_config.json`: arguments and representative grid (p=28), seed and target.

Plotting is intentionally deferred until the full benchmark results can be reviewed.
