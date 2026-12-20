"""Nested benchmark SVR selection and outer-training-only permutation importance."""
import numpy as np
from sklearn.model_selection import KFold, LeaveOneGroupOut, LeaveOneOut
from sklearn.svm import SVR


def relevance(x, y, groups, repeats, seed, pooled=False):
    """The input matrix already has the prediction benchmark's global scaling."""
    n, p = x.shape
    if n < 3 or (groups is not None and len(np.unique(groups)) < 2):
        return np.full(p, np.nan), {}
    if groups is not None:
        folds = list(LeaveOneGroupOut().split(x, groups=groups))
    elif pooled:  # descriptive physical PCA only
        folds = list(KFold(min(5, n), shuffle=True, random_state=seed).split(x))
    else:
        folds = list(LeaveOneOut().split(x))

    grid = [dict(C=c, gamma=g / p, epsilon=10) for c in (100, 1000) for g in (0.1, 1)]
    sizes = [1 if groups is not None else len(val) for _, val in folds]
    scores = []
    for params in grid:
        errors = []
        for train, val in folds:
            model = SVR(**params).fit(x[train], y[train])
            errors.append(np.mean(np.abs((model.predict(x[val]) - y[val]) / y[val])))
        scores.append(100 * np.average(errors, weights=sizes))
    best = grid[np.argmin(scores)]

    # A singleton validation fold cannot be shuffled. Permute the predictor
    # across outer-training cells and score each row with its own inner model.
    # In LOCO, keep the donor in the same validation chemistry.
    rng = np.random.default_rng(seed)
    donor = np.array([rng.permutation(n) for _ in range(repeats)]) if groups is None else None
    losses = []
    for train, val in folds:
        model = SVR(**best).fit(x[train], y[train])
        idx = (donor[:, val] if groups is None else
               np.array([rng.permutation(val) for _ in range(repeats)]))
        batch = np.tile(x[val], (p, repeats, 1, 1))
        for j in range(p):
            batch[j, :, :, j] = x[idx, j]
        pred = model.predict(batch.reshape(-1, p)).reshape(p, repeats, len(val))
        losses.append(100 * np.abs((pred - y[val]) / y[val]).mean(axis=(1, 2)))
    importance = np.average(losses, axis=0, weights=sizes) - min(scores)
    importance[np.abs(importance) < 1e-10] = 0
    return importance, dict(**best, inner_mape=min(scores))


def weights(importance):
    positive = np.maximum(importance, 0)
    if not np.isfinite(positive).all() or positive.sum() == 0:
        return np.full_like(positive, np.nan)
    return positive / positive.sum()
