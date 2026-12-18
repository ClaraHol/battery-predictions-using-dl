"""Within-chemistry LOOCV with nested LOOCV for each regressor."""
from itertools import combinations

import numpy as np
from joblib import delayed

from regression_utils import (arguments, load_data, grid, predict, result,
                              baselines, parallel, save)


def evaluate_chemistry(feature, x, y, cells, idx, model):
    n = len(idx)
    candidates = grid(model, x.shape[1], n - 2)
    scores = np.full((len(candidates), n), np.nan)
    local = np.arange(n)
    if len(candidates) > 1:
        # Outer holdout i, inner holdout j and the reversed pair have exactly
        # the same training cells. Fit once and predict both to halve the work.
        for k, params in enumerate(candidates):
            absolute_percentage_errors = np.zeros(n)
            for i, j in combinations(local, 2):
                train = idx[(local != i) & (local != j)]
                test = idx[[i, j]]
                pred = predict(model, params, x, y, train, test)
                err_i, err_j = 100 * np.abs((pred - y[test]) / y[test])
                absolute_percentage_errors[i] += err_j  # outer i, inner j
                absolute_percentage_errors[j] += err_i  # outer j, inner i
            scores[k] = absolute_percentage_errors / (n - 1)

    results = []
    for i in local:
        train, test = idx[local != i], idx[[i]]
        best = int(np.argmin(scores[:, i])) if len(candidates) > 1 else 0
        params = candidates[best]
        pred = predict(model, params, x, y, train, test)
        results.append(result(feature, model, cells[test[0]], test, pred, params,
                              scores[best, i], len(train), len(candidates)))
    return results


def main():
    args = arguments("within_chemistry")
    y, chemistry, cells, features = load_data(args)
    groups = [np.flatnonzero(chemistry == c)
              for c in np.unique(chemistry)[:args.limit]]
    baseline_results = []
    for idx in groups:
        if len(idx) < 4:
            raise ValueError("Nested within-chemistry LOOCV requires at least four cells")
        for i in idx:
            baseline_results.append(baselines(y, chemistry, cells[i], idx[idx != i],
                                              np.array([i])))
    tasks = (delayed(evaluate_chemistry)(name, x, y, cells, idx, model)
             for idx in groups for name, x in features.items() for model in args.models)
    print(f"{sum(map(len, groups))} outer folds; {len(groups)} chemistries; "
          f"{len(features)} feature sets", flush=True)
    save(args, parallel(tasks, args.workers) + baseline_results, y, chemistry, cells,
         np.concatenate(groups))


if __name__ == "__main__":
    main()
