"""Leave-one-chemistry-out prediction, nested leave-one-chemistry-out CV."""
import numpy as np
from joblib import delayed

from regression_utils import (arguments, load_data, evaluate_fold,
                              baselines, parallel, save)


def main():
    args = arguments("loco")
    y, chemistry, cells, features = load_data(args)
    folds, baseline_results = [], []
    for c in np.unique(chemistry)[:args.limit]:
        train = np.flatnonzero(chemistry != c)
        test = np.flatnonzero(chemistry == c)
        inner = [(train[chemistry[train] != g], train[chemistry[train] == g])
                 for g in np.unique(chemistry[train])]
        folds.append((c, train, test, inner))
        baseline_results.append(baselines(y, chemistry, c, train, test))
    tasks = (delayed(evaluate_fold)(name, x, y, chemistry, fold, train, test, inner,
                                    args.models, macro=True)
             for fold, train, test, inner in folds for name, x in features.items())
    print(f"{len(folds)} outer folds; {len(features)} feature sets", flush=True)
    save(args, parallel(tasks, args.workers) + baseline_results, y, chemistry, cells,
         np.concatenate([test for _, _, test, _ in folds]))


if __name__ == "__main__":
    main()
