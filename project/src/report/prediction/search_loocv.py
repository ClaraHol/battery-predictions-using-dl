"""Global leave-one-cell-out prediction, nested stratified five-fold CV."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from joblib import delayed

from regression_utils import (SEED, arguments, load_data, evaluate_fold,
                              baselines, parallel, save)


def main():
    args = arguments("loocv")
    y, chemistry, cells, features = load_data(args)
    all_idx = np.arange(len(y))
    folds, baseline_results = [], []
    for i in all_idx[:args.limit]:
        train, test = all_idx[all_idx != i], np.array([i])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        inner = [(train[t], train[v]) for t, v in cv.split(train, chemistry[train])]
        folds.append((cells[i], train, test, inner))
        baseline_results.append(baselines(y, chemistry, cells[i], train, test,
                                          same_chemistry=True))
    tasks = (delayed(evaluate_fold)(name, x, y, chemistry, fold, train, test, inner,
                                    args.models)
             for fold, train, test, inner in folds for name, x in features.items())
    print(f"{len(folds)} outer folds; {len(features)} feature sets", flush=True)
    save(args, parallel(tasks, args.workers) + baseline_results, y, chemistry, cells,
         np.concatenate([test for _, _, test, _ in folds]))


if __name__ == "__main__":
    main()
