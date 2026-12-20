"""Replace only SVR rows after validating the staged run against the original."""
import json
from pathlib import Path
import sys

import pandas as pd

# Columns that must agree for each SVR row, including fold membership and labels.
KEYS = {
    "cell_predictions.csv": ["feature", "fold", "cell_id", "chemistry", "y_true"],
    "hyperparameters.csv": ["feature", "fold", "n_train", "n_test"],
    "chemistry_metrics.csv": ["feature", "chemistry", "n"],
    "summary.csv": ["feature", "n"],
}


def merge(stage):
    dest = stage.parent
    if not stage.name.startswith(".running."):
        raise ValueError("Expected a temporary directory within the regime directory")
    config = "run_config.json"
    old = json.loads((dest / config).read_text())
    new = json.loads((stage / config).read_text())
    grid = new["grid_reference_p28"]["SVR"]
    if new["models"] != ["SVR"] or len(grid) != 112 or new["limit"] is not None:
        raise ValueError("Expected the complete 112-candidate SVR run")
    if any(old[k] != new[k] for k in ("seed", "target")):
        raise ValueError("Seed or target changed")
    old["grid_reference_p28"]["SVR"] = grid
    (stage / config).write_text(json.dumps(old, indent=2))

    # Read as strings to preserve the saved precision of every other model.
    for name, keys in KEYS.items():
        previous, current = [pd.read_csv(folder / name, dtype=str, na_filter=False)
                             for folder in (dest, stage)]
        if not previous.columns.equals(current.columns):
            raise ValueError(f"Different columns in {name}")
        mask = previous.model == "SVR"
        before = previous.loc[mask].set_index(keys)
        after = current.loc[current.model == "SVR"].set_index(keys)
        if (before.empty or not before.index.is_unique or not after.index.is_unique
                or not before.index.sort_values().equals(after.index.sort_values())):
            raise ValueError(f"Missing, duplicate or mismatched SVR rows in {name}")
        if name == "hyperparameters.csv" and not after.n_candidates.eq("112").all():
            raise ValueError("Incomplete SVR sweep")
        previous.loc[mask, after.columns] = after.reindex(before.index).to_numpy()
        previous.to_csv(stage / name, index=False)

    # Each rename is atomic on the same filesystem. Only publish after all checks.
    for name in (*KEYS, config):
        (stage / name).replace(dest / name)
    print(f"Updated SVR in {dest}")


if __name__ == "__main__":
    merge(Path(sys.argv[1]))
