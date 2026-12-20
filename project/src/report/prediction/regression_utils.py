"""Shared regression grids, evaluation, parallel execution and reporting."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.svm import SVR

SEED = 42
DATA = Path("project/models/report/prediction/benchmark.npz")
ROOT = DATA.parent
MODELS = ("OLS", "Ridge", "ElasticNet", "PLS", "SVR", "GP", "RF", "GB")


def grid(model, p, min_train):
    """Fixed grids; PLS candidates must fit every inner training split."""
    grids = {
        "OLS": [{}],
        "Ridge": [{"alpha": a} for a in (0.1, 10, 100)],
        "ElasticNet": [{"alpha": a, "l1_ratio": 0.5} for a in (1, 10, 100)],
        "PLS": [{"n_components": k} for k in (1, 3, 6)
                if k <= min(p, min_train - 1)],
        "SVR": [{"C": c, "gamma": g / p, "epsilon": eps}
                for c in (10, 100, 1000, 10000)
                for g in (0.01, 0.1, 1, 10)
                for eps in (0.1, 0.2, 1, 10, 50, 100, 200)],
        "GP": [{"alpha": a, "length_scale": np.sqrt(p) * g}
               for a in (0.01, 0.1) for g in (1, 2)],
        "RF": [{"max_depth": d, "n_estimators": 32, "min_samples_leaf": 1}
               for d in (3, None)],
        "GB": [{"max_depth": d, "n_estimators": 50, "learning_rate": 0.1}
               for d in (1, 2)],
    }
    return grids[model]


def estimator(model, params):
    if model == "OLS":
        return LinearRegression()
    if model == "Ridge":
        return Ridge(**params)
    if model == "ElasticNet":
        return ElasticNet(**params, max_iter=10000, tol=1e-3)
    if model == "PLS":
        return PLSRegression(**params, scale=False)
    if model == "SVR":
        return SVR(kernel="rbf", **params)
    if model == "GP":
        return GaussianProcessRegressor(
            kernel=RBF(params["length_scale"], length_scale_bounds="fixed"),
            alpha=params["alpha"], normalize_y=True, optimizer=None, random_state=SEED)
    if model == "RF":
        return RandomForestRegressor(**params, n_jobs=1, random_state=SEED)
    if model == "GB":
        return GradientBoostingRegressor(**params, random_state=SEED)
    raise ValueError(model)


def predict(model, params, x, y, train, test):
    if model == "PLS":
        # Centered training rank can be smaller than n-1 (constant conditions,
        # correlated features). Cap the requested number without test labels.
        rank = np.linalg.matrix_rank(x[train] - x[train[0]])
        if rank == 0 or np.ptp(y[train]) == 0:
            return np.full(len(test), y[train].mean())
        params = {"n_components": min(params["n_components"], int(rank))}
    pred = np.asarray(estimator(model, params).fit(x[train], y[train]).predict(x[test])).ravel()
    if not np.isfinite(pred).all():
        raise ValueError(f"{model} returned nonfinite predictions; params={params}")
    return pred  # retain raw direct predictions, including negative values


def mape(y, pred):
    return 100 * np.mean(np.abs((pred - y) / y))


def score(y, pred, chemistry=None):
    if chemistry is None:
        return mape(y, pred)
    return np.mean([mape(y[chemistry == c], pred[chemistry == c])
                    for c in np.unique(chemistry)])


def result(feature, model, fold, test, pred, params, inner_score, n_train, n_candidates):
    return ([(feature, model, str(fold), int(i), float(v)) for i, v in zip(test, pred)],
            (feature, model, str(fold), json.dumps(params), inner_score,
             n_train, len(test), n_candidates))


def evaluate_fold(feature, x, y, chemistry, fold, train, test, inner, models, macro=False):
    """Each inner split contains only indices from the outer training set."""
    results = []
    min_train = min(len(t) for t, _ in inner)
    for model in models:
        candidates = grid(model, x.shape[1], min_train)
        scores = []
        for params in candidates:
            if len(candidates) == 1:  # no hyperparameter choice to make
                scores.append(np.nan)
                continue
            idx = np.concatenate([v for _, v in inner])
            pred = np.concatenate([predict(model, params, x, y, t, v) for t, v in inner])
            scores.append(score(y[idx], pred, chemistry[idx] if macro else None))
        best = int(np.argmin(scores)) if len(candidates) > 1 else 0
        params = candidates[best]
        pred = predict(model, params, x, y, train, test)
        results.append(result(feature, model, fold, test, pred, params, scores[best],
                              len(train), len(candidates)))
    return results


def baselines(y, chemistry, fold, train, test, same_chemistry=False):
    results = [result("baseline", "mean_training", fold, test,
                      np.full(len(test), y[train].mean()), {}, np.nan, len(train), 1)]
    if same_chemistry:
        local = train[chemistry[train] == chemistry[test[0]]]
        values = np.full(len(test), y[local].mean())
        results.append(result("baseline", "mean_chemistry", fold, test, values,
                              {}, np.nan, len(local), 1))
    return results


def arguments(experiment):
    parser = argparse.ArgumentParser(description=f"Lifetime prediction: {experiment}")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--features", nargs="+", help="Default: all 15 feature sets")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--limit", type=int, help="Smoke test: limit outer folds (within: chemistries)")
    args = parser.parse_args()
    if args.limit is not None and args.output_dir is None:
        parser.error("--limit requires a separate --output-dir for the smoke test")
    args.output_dir = args.output_dir or ROOT / experiment
    return args


def load_data(args):
    with np.load(args.data, allow_pickle=False) as archive:
        data = dict(archive)
    y, chemistry, cells = data.pop("y"), data.pop("chemistry"), data.pop("cell_id")
    features = args.features or sorted(data)
    if set(features) - set(data):
        raise ValueError(f"Unknown features: {set(features) - set(data)}")
    if len(set(features)) != len(features) or len(set(args.models)) != len(args.models):
        raise ValueError("Duplicate features or models")
    if len(cells) != len(set(cells)) or not np.isfinite(y).all() or np.any(y <= 70):
        raise ValueError("Invalid benchmark metadata")
    if any(x.shape[0] != len(y) or not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Invalid benchmark features")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        raise ValueError("workers and limit must be positive")
    return y, chemistry, cells, {f: data[f] for f in features}


def parallel(tasks, workers):
    print(f"Running search with {workers} workers", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=workers, verbose=10)(tasks)


def metrics(df):
    y, p = df.y_true.to_numpy(), df.y_pred.to_numpy()
    return dict(n=len(y), mape=mape(y, p), mae=np.mean(np.abs(y - p)),
                rmse=np.sqrt(np.mean((y - p)**2)),
                r2=r2_score(y, p) if len(y) > 1 and np.ptp(y) > 0 else np.nan,
                n_negative=int(np.sum(p < 0)))


def save(args, batches, y, chemistry, cells, expected_indices):
    rows, selections = [], []
    for batch in batches:
        for predictions, selection in batch:
            rows.extend(predictions)
            selections.append(selection)
    df = pd.DataFrame(rows, columns=["feature", "model", "fold", "index", "y_pred"])
    i = df.pop("index").to_numpy(int)
    df["cell_id"], df["chemistry"], df["y_true"] = cells[i], chemistry[i], y[i]
    expected = set(cells[expected_indices])
    for key, group in df.groupby(["feature", "model"]):
        if len(group) != len(expected) or set(group.cell_id) != expected:
            raise ValueError(f"Incomplete or duplicated predictions: {key}")
    summaries, per_chemistry = [], []
    for (feature, model), group in df.groupby(["feature", "model"]):
        parts = []
        for c, sub in group.groupby("chemistry"):
            row = dict(feature=feature, model=model, chemistry=c, **metrics(sub))
            parts.append(row)
            per_chemistry.append(row)
        summaries.append(dict(feature=feature, model=model, **metrics(group),
                              macro_mape=np.mean([p["mape"] for p in parts])))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_dir / "cell_predictions.csv", index=False)
    pd.DataFrame(selections, columns=["feature", "model", "fold", "parameters",
                                      "inner_mape", "n_train", "n_test", "n_candidates"
                                      ]).to_csv(args.output_dir / "hyperparameters.csv", index=False)
    pd.DataFrame(per_chemistry).to_csv(args.output_dir / "chemistry_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output_dir / "summary.csv", index=False)
    (args.output_dir / "run_config.json").write_text(
        json.dumps({**vars(args), "seed": SEED, "target": "direct EFC",
                    "grid_reference_p28": {m: grid(m, 28, 265) for m in args.models}},
                   default=str, indent=2))
    print(f"Saved {len(df)} predictions to {args.output_dir}", flush=True)
