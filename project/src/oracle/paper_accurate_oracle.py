"""
Paper-style oracle with two intentional diagnostic choices preserved:

1) GLOBAL clustering across datasets by (temperature, charge C-rate, discharge C-rate).
   This follows the paper's stated 3-D operating-condition abstraction rather than
   the released preprocessing code's dataset-by-dataset cluster construction.

2) WITHIN-CLUSTER holdout: HOLDOUT_PER_GROUP cells are held out from each operating
   condition. This is an easier oracle sanity test, intentionally not the paper's
   public->pouch zero-shot evaluation.

Everything else below is written to match the supplied paper predictor code as
closely as practical, with switches for ambiguous/problematic released-code behavior.

Key reproduced behaviors:
- 28 SBI features = [EFC50 features 0:14, abs(EFC50 0:14 - EFC0 0:14)]
- SBI features normalized by mean and sample std (ddof=1)
- ElasticNet predicts RAW cycle life (no log target)
- Meta input = [temperature, charge C-rate, discharge C-rate]
- Meta target = [ElasticNet intercept, ElasticNet coefficients]
- StandardScaler on meta inputs and meta targets
- RBF SVR + MultiOutputRegressor
- Final lifetime prediction = abs(linear base-predictor output)
- Released-code MI feature-zeroing behavior available as default
"""

import ast
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


from data_loaders import load_metadata, load_feature_data
import scipy.stats as stats
from sklearn import linear_model
from sklearn.feature_selection import SelectKBest, mutual_info_regression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVR
import matplotlib.pyplot as plt


# =============================================================================
# Configuration
# =============================================================================

INTERPRETER = "paper"

DATA_ROOT = Path("/work3/claho/battery_datasets/DL_data")
METADATA_ROOT = Path("/work3/claho/battery_datasets/DL_data")
OUT_DIR = Path(f"/work3/claho/battery_models/oracle/{INTERPRETER.lower()}")

METADATA_ALL = "oracle_train84_plus_pouch123_metadata(1).csv"
METADATA_CLEANED = "public_cell_metadata_cleaned_released_exact.csv"
FEATURE_FILE = "experimental_inference_released_exact.csv"

BASE_FEATURE_COUNT = 14
FINAL_FEATURE_COUNT = 28

# Intentional oracle diagnostic choices.
HOLDOUT_PER_GROUP = 0
MIN_TRAIN_CELLS_PER_GROUP = 7

# Paper/released-model hyperparameters.
ALPHA_SBI = 0.8
C_SVR = 1.4
EPSILON_F_OPE = 0.2
L1_RATIO = 0.8

# "released_code" reproduces the supplied paper code's actual MI-zeroing rule:
#     feat_ex = argsort(-scores)[n_train - 1:]
#     X[:, feat_ex] = 0
# so approximately min(n_train - 1, n_features) top-ranked features remain.
#
# "top_k" uses the apparent SelectKBest intention (10/5/3/1 retained features).
FEATURE_SELECTION_MODE = "released_code"

# The released code computes SBI feature normalization from train + test features.
# This is transductive (test-distribution leakage, but no test labels).
# True = code-faithful; False = clean train-only normalization.
PAPER_TRANSDUCTIVE_SCALING = True

# The released code does not set random_state for mutual_info_regression.
# None is code-faithful. Set 0 for deterministic MI scores.
MI_RANDOM_STATE = None

RANDOM_STATE = 2


def scaled_knn_analysis(group1, group2, group1_features, group2_features, beta1, beta2):

    knn = NearestNeighbors(n_neighbors=3)
    knn.fit(beta1 * group1_features)
    distance_mat, neighbours_mat = knn.kneighbors(beta2 * group2_features)

    rows = []

    for i in range(len(group2)):
        j = neighbours_mat[i, 1]  # Skip self-neighbor

        life_i = group2.iloc[i]["cycle_life"]
        life_j = group1.iloc[j]["cycle_life"]

        rows.append({
            "cell_id": group2.iloc[i]["cell_id"],
            "cycle_life": life_i,
            "neighbor_id": group1.iloc[j]["cell_id"],
            "neighbor_life": life_j,
            "feature_distance": distance_mat[i, 1],
            "life_ratio": max(life_i, life_j) / min(life_i, life_j),
            "life_difference": abs(life_i - life_j),   
        })


    neighbor_analysis = pd.DataFrame(rows)

    print("Feature distance ")
    print(neighbor_analysis.sort_values("feature_distance").to_string(index=False))
    if "pouch" in group2["cell_id"].iloc[0]:
        plt.scatter(neighbor_analysis["feature_distance"], np.log(neighbor_analysis["life_ratio"]), label = "pouch cell")

    else:    
        plt.scatter(neighbor_analysis["feature_distance"], np.log(neighbor_analysis["life_ratio"]), label = group2["cell_id"].iloc[0].split("_")[1])
    
    plt.xlabel("Feature distance")
    plt.ylabel("Log Life ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"project/reports/figures/paper_oracle/feature_life_ratio.png", dpi = 300)

    spearman_correlation = stats.spearmanr(neighbor_analysis["feature_distance"], np.log(neighbor_analysis["life_ratio"]))
    print(f"\n {spearman_correlation=}")


    print(group2[["cell_id", "cycle_life", "prediction", "loss"]].sort_values("loss", ascending=False))
    return
# =============================================================================
# Paper-style SBI feature normalization
# =============================================================================

def fit_paper_feature_scaler(
    train_X: np.ndarray,
    test_X: np.ndarray | None = None,
    transductive: bool = PAPER_TRANSDUCTIVE_SCALING,
):
    """
    Reproduce released-code normalization:
        mean = np.mean(X, axis=0)
        std  = np.std(X, axis=0, ddof=1)
    """
    if transductive:
        if test_X is None:
            raise ValueError("test_X is required for transductive scaling.")
        scaler_data = np.vstack([train_X, test_X])
    else:
        scaler_data = train_X

    mean = np.mean(scaler_data, axis=0)
    std = np.std(scaler_data, axis=0, ddof=1)

    zero_std = np.isclose(std, 0)
    if np.any(zero_std):
        bad = np.where(zero_std)[0].tolist()
        raise ValueError(f"Zero-variance SBI feature(s): {bad}")

    return {"mean": mean, "std": std}


def apply_paper_feature_scaler(X: np.ndarray, scaler):
    return (X - scaler["mean"]) / scaler["std"]


# =============================================================================
# Feature selection
# =============================================================================

def _k_value(n_features: int):
    return (10 if n_features > 10 else 5 if n_features > 6 else 3 if n_features > 3 else 1)


def select_and_zero_features(
    X: np.ndarray,
    y: np.ndarray,
    mode: str = FEATURE_SELECTION_MODE,
):
    """Return X with excluded feature columns set to zero."""
    if X.shape[0] < 2:
        raise ValueError("At least 2 cells are required for MI feature selection.")

    k = _k_value(X.shape[1])

    selector = SelectKBest(
        score_func=lambda a, b: mutual_info_regression(a, b, random_state=MI_RANDOM_STATE),
        k=k,
    )
    selector.fit(X, y)

    X_selected = X.copy()

    if mode == "released_code":
        # Exact supplied-code logic:
        # feat_ex = np.argsort(-selector.scores_)[n_samples - 1:]
        # X[:, feat_ex] = 0

        # Ensure same ordering as paper
        #order = np.lexsort((
        #    np.arange(len(selector.scores_)),
        #    -selector.scores_
        #))

        #excluded = order[X.shape[0] - 1 :]
        #ranked = np.argsort(-selector.scores_, )
        ranked = argsort_numpy_1_23_5(-selector.scores_)
        excluded = ranked[X.shape[0] - 1 :]
        X_selected[:, excluded] = 0.0

    elif mode == "top_k":
        keep = selector.get_support()
        X_selected[:, ~keep] = 0.0

    else:
        raise ValueError(
            f"Unknown FEATURE_SELECTION_MODE={mode!r}. "
            "Use 'released_code' or 'top_k'."
        )

    return X_selected


# =============================================================================
# Metrics
# =============================================================================

def compute_mape(df_eval: pd.DataFrame, group_id = "group_id"):
    df_eval = df_eval.copy()

    df_eval["loss"] = (
        np.abs(df_eval["cycle_life"] - df_eval["prediction"])
        / df_eval["cycle_life"]
    )
    cell_mape = 100.0 * df_eval["loss"].mean()

    # Here group_id intentionally means global operating-condition group.
    df_group = (df_eval.groupby(group_id)[["cycle_life", "prediction"]].mean().copy())
    df_group["group_loss"] = (
        np.abs(df_group["cycle_life"] - df_group["prediction"])
        / df_group["cycle_life"]
    )
    print(df_group["group_loss"]*100)
    operational_group_mape = 100.0 * df_group["group_loss"].mean()

    return cell_mape, operational_group_mape, df_eval, df_group


# =============================================================================
# Two-stage oracle
# =============================================================================

def train_oracle(
    data_train: pd.DataFrame,
    test_data: pd.DataFrame,
    feature_columns: pd.DataFrame,
    alpha_sbi: float = ALPHA_SBI,
    C_svr: float = C_SVR,
    epsilon_f_ope: float = EPSILON_F_OPE,
    l1_ratio: float = L1_RATIO,
    save_outputs: bool = True,
    test_elasticnet: bool = False,
    group_name = "group_id",
    plot_name = "plot_name"
):
    """
    Stage 1: one ElasticNet per GLOBAL operating-condition group.
    Stage 2: RBF-SVR maps condition -> ElasticNet parameter vector.
    """

    if len(feature_columns) != FINAL_FEATURE_COUNT:
        raise ValueError(
            f"Expected {FINAL_FEATURE_COUNT} paper SBI features, "
            f"got {len(feature_columns)}."
        )
    
    train_X_all = data_train[feature_columns].to_numpy(dtype=float)
    test_X_all = test_data[feature_columns].to_numpy(dtype=float)

    feature_scaler = fit_paper_feature_scaler(
        train_X=train_X_all,
        test_X=test_X_all,
        transductive=PAPER_TRANSDUCTIVE_SCALING,
    )
    data_train = data_train.copy()
    test_data = test_data.copy()

    data_train.loc[:, feature_columns] = apply_paper_feature_scaler(train_X_all, feature_scaler)
    test_data.loc[:, feature_columns] = apply_paper_feature_scaler(test_X_all, feature_scaler)

    group_sizes = data_train.groupby("group_id").size()
    keep_groups = group_sizes[group_sizes >= MIN_TRAIN_CELLS_PER_GROUP].index

    data_train = data_train[data_train["group_id"].isin(keep_groups)].copy()

    print(
        f"After min-7 filtering: "
        f"{len(data_train)} memberships / "
        f"{data_train['group_id'].nunique()} groups"
    )
    # -------------------------------------------------------------------------
    # Stage 1: cluster-specific ElasticNets.
    # -------------------------------------------------------------------------
    model_parameters_train = []
    meta_inputs_train = []

    for group_id, group in data_train.groupby("group_id", sort=True):
        if len(group) < MIN_TRAIN_CELLS_PER_GROUP:
            raise ValueError(
                f"Group {group_id} has {len(group)} training cells; "
                f"paper threshold is >= {MIN_TRAIN_CELLS_PER_GROUP}."
            )

        meta_unique = group[["temp", "Chrg-rate", "Dchrg-rate"]].drop_duplicates()
        if len(meta_unique) != 1:
            raise ValueError(
                f"group_id={group_id} contains multiple operating conditions:\n"
                f"{meta_unique}"
            )

        X = group[feature_columns].to_numpy(dtype=float)
        y = group["cycle_life"].to_numpy(dtype=float)  # RAW lifetime, no log.

        X = select_and_zero_features(X, y, mode=FEATURE_SELECTION_MODE)

        model = linear_model.ElasticNet(
            alpha=alpha_sbi,
            l1_ratio=l1_ratio,
            random_state=0,
        )
        model.fit(X, y)

        parameters = np.insert(model.coef_, 0, model.intercept_)
        model_parameters_train.append(parameters)
        meta_inputs_train.append(meta_unique.iloc[0].to_numpy(dtype=float))

        if test_elasticnet == True:

            X_test = test_data.loc[test_data["group_id"]==group_id, feature_columns].to_numpy()
            y_test = test_data.loc[test_data["group_id"]==group_id, "cycle_life"].to_numpy()
            prediction = np.abs(np.sum(X_test * model.coef_, axis=1) + model.intercept_)
            absolute_error = np.abs(prediction - y_test)
            percentage_error = 100 * absolute_error / y_test

            print(f"\nElasticNet direct test [{group_id=}], number of training cells in group = {y.shape[0]}")
            print(f"True:       {y_test}")
            print(f"Prediction: {prediction}")
            print(f"Abs error:  {absolute_error}")
            print(f"APE (%):    {percentage_error}")
            print(f"MAPE:       {percentage_error.mean():.2f}%")

    train_target_svr = np.asarray(model_parameters_train, dtype=float)
    train_input = np.asarray(meta_inputs_train, dtype=float)

    if train_input.shape[0] < 2:
        raise ValueError("Need at least two operating-condition groups for meta-SVR.")

    # -------------------------------------------------------------------------
    # Stage 2: operating-condition -> ElasticNet parameter vector.
    # -------------------------------------------------------------------------
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()

    X_meta = scaler_X.fit_transform(train_input)
    Y_meta = scaler_Y.fit_transform(train_target_svr)

    svr = SVR(kernel="rbf", C=C_svr, epsilon=epsilon_f_ope)
    meta_predictor = MultiOutputRegressor(svr)
    meta_predictor.fit(X_meta, Y_meta)

    # -------------------------------------------------------------------------
    # Stage 3: held-out evaluation.
    # -------------------------------------------------------------------------
    meta_features = ["temp", "Chrg-rate", "Dchrg-rate"]

    X_test_meta = scaler_X.transform(test_data[meta_features].to_numpy(dtype=float))
    model_parameters_test = scaler_Y.inverse_transform(meta_predictor.predict(X_test_meta))

    X_test_features = test_data[feature_columns].to_numpy(dtype=float)
    intercepts = model_parameters_test[:, 0]
    coefficients = model_parameters_test[:, 1:]

    assert X_test_features.shape[1] == coefficients.shape[1]

    # Supplied paper predictor takes absolute value of raw linear output.
    prediction = np.abs(np.sum(X_test_features * coefficients, axis=1) + intercepts)
    if "paper" in group_name:
        df_eval = test_data[["cell_id", "group_id", "paper_group_id", "temp", "Chrg-rate", "Dchrg-rate", "cycle_life"]].copy()
    else:
        df_eval = test_data[["cell_id", "group_id", "temp", "Chrg-rate", "Dchrg-rate", "cycle_life"]].copy()

    df_eval["prediction"] = prediction

    cell_mape, group_mape, df_eval, df_group = compute_mape(df_eval, group_id=group_name)
    #scaled_knn_analysis(train_data, df_eval, )
    

    if save_outputs:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler_X, OUT_DIR / "scaler_X.pkl")
        joblib.dump(scaler_Y, OUT_DIR / "scaler_Y.pkl")
        joblib.dump(meta_predictor, OUT_DIR / "meta_predictor.pkl")
        df_eval.to_csv(OUT_DIR / "heldout_predictions.csv", index=False)
        df_group.to_csv(OUT_DIR / "heldout_group_metrics.csv")
        plot_mape(df_eval, cell_mape, plot_name)

    return cell_mape, group_mape, df_eval, df_group

def metadata_only_svr(
    data_train,
    data_test,
    C_svr=1.4,
    epsilon=0.2,
    group_name="group_id",
):
    """
    Predict cycle life using only:
        temperature
        charge C-rate
        discharge C-rate

    No SBI / physical features are used.
    """

    meta_features = ["temp", "Chrg-rate", "Dchrg-rate"]

    # ---------------------------------------------------------
    # Prepare train/test arrays
    # ---------------------------------------------------------
    X_train = data_train[meta_features].to_numpy(dtype=float)
    X_test = data_test[meta_features].to_numpy(dtype=float)

    y_train = data_train["cycle_life"].to_numpy(dtype=float)

    # ---------------------------------------------------------
    # Standardize metadata
    # ---------------------------------------------------------
    scaler_X = StandardScaler()

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # ---------------------------------------------------------
    # Standardize lifetime
    #
    # This is useful because raw lifetimes range from ~100
    # to several thousand EFC.
    # ---------------------------------------------------------
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    # ---------------------------------------------------------
    # Metadata -> lifetime
    # ---------------------------------------------------------
    model = SVR(kernel="rbf", C=C_svr, epsilon=epsilon,)

    model.fit(X_train_scaled, y_train_scaled,)
    pred_scaled = model.predict(X_test_scaled)
    prediction = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()

    # Lifetime cannot be negative
    prediction = np.abs(prediction)

    # ---------------------------------------------------------
    # Evaluation
    # ---------------------------------------------------------
    eval_columns = ["cell_id", "group_id", "temp", "Chrg-rate", "Dchrg-rate", "cycle_life"]

    if group_name not in eval_columns:
        eval_columns.append(group_name)

    df_eval = data_test[eval_columns].copy()
    df_eval["prediction"] = prediction

    cell_mape, group_mape, df_eval, df_group = compute_mape(df_eval, group_id=group_name,)

    return {
        "cell_mape": cell_mape,
        "group_mape": group_mape,
        "predictions": df_eval,
        "group_results": df_group,
        "model": model,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
    }

# =============================================================================
# Deployment helper
# =============================================================================

def run_oracle(meta_data: pd.DataFrame, features: pd.DataFrame):
    """
    Predict lifetime for already-constructed 28-D paper features.

    meta_data must contain: temp, Chrg-rate, Dchrg-rate
    features must contain the 28 columns returned by load_feature_data().
    """
    meta_predictor = joblib.load(OUT_DIR / "meta_predictor.pkl")
    scaler_X = joblib.load(OUT_DIR / "scaler_X.pkl")
    scaler_Y = joblib.load(OUT_DIR / "scaler_Y.pkl")
    feature_scaler = joblib.load(OUT_DIR / "feature_scaler.pkl")

    X_cell = features.to_numpy(dtype=float)
    if X_cell.shape[1] != FINAL_FEATURE_COUNT:
        raise ValueError(
            f"Expected {FINAL_FEATURE_COUNT} features, got {X_cell.shape[1]}."
        )

    X_cell = apply_paper_feature_scaler(X_cell, feature_scaler)
    X_meta = scaler_X.transform(meta_data[["temp", "Chrg-rate", "Dchrg-rate"]].to_numpy(dtype=float))

    parameter_scaled = meta_predictor.predict(X_meta)
    parameters = scaler_Y.inverse_transform(parameter_scaled)

    intercept = parameters[:, 0]
    coef = parameters[:, 1:]

    return np.abs(np.sum(X_cell * coef, axis=1) + intercept)

def plot_mape(df_eval, mape, out_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Cell-level error
    axes[0].plot(range(len(df_eval)), df_eval['loss'], color='blue', alpha=0.6)
    axes[0].scatter(range(len(df_eval)), df_eval['loss'], s=5, c='r')
    axes[0].set_title(f'Cell Loss (MAPE = {mape:.4f}%)')
    axes[0].set_ylabel('Absolute Relative Error')
    axes[0].set_xlabel('Sample Index')
    axes[0].set_ylim(bottom = 0, top=15)

    # Plot 2: Cell-level Scatter (Predicted vs True)
    ref = np.linspace(0, max(df_eval['cycle_life'].max(), df_eval['prediction'].max()), 100)
    axes[1].plot(ref, ref, 'k--')
    axes[1].scatter(df_eval['prediction'], df_eval['cycle_life'], c='r', alpha=0.5, s=10)
    axes[1].set_title('Observed vs Predicted EFC')
    axes[1].set_xlabel('Predicted EFC')
    axes[1].set_ylabel('Observed EFC')

    plt.tight_layout()

    # Ensure directory exists before saving
    save_path = Path(out_name)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    
    return
# =============================================================================
# Leave one out validation
# =============================================================================
def loo_validation(data_train, meta_columns, feature_columns):
    errors = []

    for fold, test_idx in enumerate(range(len(data_train))):
        test = data_train.iloc[[test_idx]].copy()
        train = data_train.drop(index=test_idx).copy()

        mape, _ , _, _= train_oracle(
            metadata_train=train[meta_columns].copy(),
            feature_data_train=train[["cell_id"] + feature_columns].copy(),
            metadata_test=test[meta_columns].copy(),
            feature_data_test=test[["cell_id"] + feature_columns].copy(),
            save_outputs=False,  # No plot/model overwrite on every fold.
        )

        errors.append({
            "cell_id": test["cell_id"].iloc[0],
            "group_id": test["group_id"].iloc[0],
            "absolute_percentage_error": mape,
        })
        #print(f"Fold {fold + 1}/{len(data_train)}: MAPE = {mape:.2f}%")

    results = pd.DataFrame(errors)
    avg_mape = results["absolute_percentage_error"].mean()
    std_mape = results["absolute_percentage_error"].std()
    # Average held-out cell percentage error separately for each operational group.
    group_results = (
        results.groupby("group_id", as_index=False)
        .agg(
            n_cells=("cell_id", "size"),
            mape_percent=("absolute_percentage_error", "mean"),
        )
        .sort_values("group_id")
    )
    group_mape = group_results["mape_percent"].mean()  # Equal weight per group.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT_DIR / f"loocv_errors.csv", index=False)
    group_results.to_csv(OUT_DIR / f"loocv_mape_by_group.csv", index=False)

    print(f"\nLOOCV MAPE by group_id:")
    print(group_results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nLOOCV average cell MAPE: {avg_mape:.2f}%")
    print(f"LOOCV std. dev. cell error: {std_mape:.2f} percentage points")
    print(f"LOOCV equal-weight group MAPE: {group_mape:.2f}%")
    print(f"Evaluated cells: {len(results)}")
    return


# =============================================================================
# Intentional within-cluster oracle split
# =============================================================================

def make_within_cluster_holdout(
    data_train: pd.DataFrame,
    n_test: int = HOLDOUT_PER_GROUP,
    min_train: int = MIN_TRAIN_CELLS_PER_GROUP,
    random_state: int = RANDOM_STATE,
):
    """
    Hold out n_test cells from every global operating-condition group.

    To preserve the paper's >=7-cell base-model rule AFTER the holdout,
    each eligible group must initially contain at least n_test + min_train cells.
    """
    counts = data_train.groupby("group_id").size()
    eligible_ids = counts[counts >= (n_test + min_train)].index
    dropped_ids = counts[counts < (n_test + min_train)].index

    if len(dropped_ids):
        print(
            "\nDropping groups that would leave fewer than "
            f"{min_train} training cells after holding out {n_test}:"
        )
        for gid in dropped_ids:
            print(f"  group_id={gid}: n={counts.loc[gid]}")

    data_train = data_train[data_train["group_id"].isin(eligible_ids)].copy()
    if data_train.empty:
        raise ValueError("No groups satisfy the minimum-size requirement.")

    test = (
        data_train.groupby("group_id", group_keys=False)
        .sample(n=n_test, random_state=random_state)
        .copy()
    )
    train = data_train.drop(test.index).copy()

    remaining = train.groupby("group_id").size()
    if (remaining < min_train).any():
        raise AssertionError("A training cluster fell below the minimum size.")

    return train, test


# =============================================================================
# Main
# =============================================================================

def main():
    print(f"Using hyperparameters {ALPHA_SBI=}, {C_SVR=}, {EPSILON_F_OPE=}, and {L1_RATIO=}")

    test_pouch = True
    if test_pouch:
        exclude_datasets = ["elt_mj1", "tongji_25r"]
        group_name = "paper_group_id" 
        plot_name = "project/reports/figures/paper_oracle/pouch_as_test_mape.png"
    
    else:
        exclude_datasets = ["pouch_test"]
        group_name = "group_id"
        plot_name = "project/reports/figures/paper_oracle/public_as_test_mape.png"

    #Load pouch cells as test data_train
    metadata_train, metadata_test = load_metadata(
        filename="oracle_train84_plus_pouch123_metadata(1).csv",
        filename2="public_cell_metadata_cleaned_released_exact.csv",
        exclude_datasets = exclude_datasets
    )

    feature_data = load_feature_data("experimental_inference_released_exact.csv")

    data_train = metadata_train.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)
    
    data_test = metadata_test.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    ).reset_index(drop=True)


    print(f"\nMatched cells: {len(data_train)}")
    print(f"Paper feature count: {FINAL_FEATURE_COUNT}")
    print(f"Feature selection mode: {FEATURE_SELECTION_MODE}")
    print(f"Transductive feature scaling: {PAPER_TRANSDUCTIVE_SCALING}")

    group_stats = (
        data_test.assign(op_cond=list(zip(data_test["temp"], data_test["Chrg-rate"], data_test["Dchrg-rate"])))
        .groupby("group_id")
        .agg(
            operation_conditions=("op_cond", "first"),
            n_cells=("cycle_life", "size"),
            mean_life=("cycle_life", "mean"),
            std_life=("cycle_life", "std"),
            min_life=("cycle_life", "min"),
            max_life=("cycle_life", "max"),
        )
    )
    group_stats["cv"] = group_stats["std_life"] / group_stats["mean_life"]

    print("\nGlobal operating-condition pouch groups:")
    print(group_stats.sort_values("cv", ascending=False).to_string())

    feature_columns = [c for c in feature_data.columns if c != "cell_id"]
    train_group_means = (
        data_train
        .groupby(["group_id", "temp", "Chrg-rate", "Dchrg-rate",], as_index=False)
        .agg(cycle_life=("cycle_life", "mean"), n_cells=("cycle_life", "size"))
    )

    metadata_result = metadata_only_svr(
        data_train=train_group_means,
        data_test=data_test,
        C_svr=C_SVR,
        epsilon=EPSILON_F_OPE,
        group_name="paper_group_id",
    )

    print(
        f"Metadata-only cell MAPE: "
        f"{metadata_result['cell_mape']:.2f}%"
    )

    print(
        f"Metadata-only group MAPE: "
        f"{metadata_result['group_mape']:.2f}%"
    )

    print("\n------------------ Using pouch data as validation data ----------------------------")
    cell_mape, group_mape, _, _ = train_oracle(
        data_train,
        data_test,
        feature_columns,
        group_name = group_name,
        plot_name = plot_name
    )
    
    print(f"\nHeld-out cell MAPE: {cell_mape:.2f}%")
    print(f"Equal-weight operating-condition MAPE: {group_mape:.2f}%")


    return 



def argsort_numpy_1_23_5(a):
    """
    Reproduce NumPy 1.23.5:
        np.argsort(a, kind="quicksort")

    for a 1-D real floating-point array.

    This reproduces the old unstable tie ordering.
    """
    v = np.asarray(a)

    if v.ndim != 1:
        raise ValueError("Expected a 1-D array")

    if v.dtype not in (np.float32, np.float64):
        raise TypeError(
            f"Expected float32 or float64, got {v.dtype}"
        )

    n = len(v)
    idx = np.arange(n, dtype=np.intp)

    if n <= 1:
        return idx

    SMALL_QUICKSORT = 15

    # NumPy 1.23.5 FLOAT_LT / DOUBLE_LT:
    #
    #     a < b || (b != b && a == a)
    #
    # i.e. ordinary ascending order with NaNs at the end.
    def less(a, b):
        return (a < b) or ((b != b) and (a == a))

    # ---------------------------------------------------------
    # Exact indirect heapsort used by the introsort fallback
    # ---------------------------------------------------------
    def aheapsort(lo, hi):
        size = hi - lo + 1

        # The NumPy C implementation treats the local heap
        # as 1-indexed. We emulate that with lo + i - 1.

        for l in range(size >> 1, 0, -1):

            tmp = idx[lo + l - 1]

            i = l
            j = l << 1

            while j <= size:

                if (
                    j < size
                    and less(
                        v[idx[lo + j - 1]],
                        v[idx[lo + j]]
                    )
                ):
                    j += 1

                if less(v[tmp], v[idx[lo + j - 1]]):
                    idx[lo + i - 1] = idx[lo + j - 1]
                    i = j
                    j += j
                else:
                    break

            idx[lo + i - 1] = tmp

        while size > 1:

            tmp = idx[lo + size - 1]

            idx[lo + size - 1] = idx[lo]

            size -= 1

            i = 1
            j = 2

            while j <= size:

                if (
                    j < size
                    and less(
                        v[idx[lo + j - 1]],
                        v[idx[lo + j]]
                    )
                ):
                    j += 1

                if less(v[tmp], v[idx[lo + j - 1]]):
                    idx[lo + i - 1] = idx[lo + j - 1]
                    i = j
                    j += j
                else:
                    break

            idx[lo + i - 1] = tmp

    # Equivalent to:
    #
    #     npy_get_msb(num) * 2
    #
    cdepth = (n.bit_length() - 1) * 2

    # NumPy maintains separate stacks for the partition
    # boundaries and depth. A tuple is equivalent here.
    stack = []

    pl = 0
    pr = n - 1

    while True:

        # IMPORTANT:
        # This test happens ONLY here in NumPy 1.23.5.
        if cdepth < 0:

            aheapsort(pl, pr)

        else:

            # -------------------------------------------------
            # Quicksort partitions
            # -------------------------------------------------
            while (pr - pl) > SMALL_QUICKSORT:

                # Median-of-three pivot selection
                pm = pl + ((pr - pl) >> 1)

                if less(v[idx[pm]], v[idx[pl]]):
                    idx[pm], idx[pl] = idx[pl], idx[pm]

                if less(v[idx[pr]], v[idx[pm]]):
                    idx[pr], idx[pm] = idx[pm], idx[pr]

                if less(v[idx[pm]], v[idx[pl]]):
                    idx[pm], idx[pl] = idx[pl], idx[pm]

                vp = v[idx[pm]]

                pi = pl
                pj = pr - 1

                idx[pm], idx[pj] = idx[pj], idx[pm]

                while True:

                    pi += 1
                    while less(v[idx[pi]], vp):
                        pi += 1

                    pj -= 1
                    while less(vp, v[idx[pj]]):
                        pj -= 1

                    if pi >= pj:
                        break

                    idx[pi], idx[pj] = idx[pj], idx[pi]

                pk = pr - 1
                idx[pi], idx[pk] = idx[pk], idx[pi]

                # NumPy pushes the larger partition and
                # continues immediately with the smaller one.
                if (pi - pl) < (pr - pi):

                    stack.append(
                        (
                            pi + 1,
                            pr,
                            cdepth - 1,
                        )
                    )

                    pr = pi - 1

                else:

                    stack.append(
                        (
                            pl,
                            pi - 1,
                            cdepth - 1,
                        )
                    )

                    pl = pi + 1

                # Equivalent to:
                #
                #     *psdepth++ = --cdepth;
                #
                cdepth -= 1

                # DO NOT check cdepth here.
                #
                # This was the bug in my previous version.

            # -------------------------------------------------
            # Insertion sort
            # -------------------------------------------------
            for pi in range(pl + 1, pr + 1):

                vi = idx[pi]
                vp = v[vi]

                pj = pi
                pk = pi - 1

                while pj > pl and less(vp, v[idx[pk]]):

                    idx[pj] = idx[pk]

                    pj -= 1
                    pk -= 1

                idx[pj] = vi

        # -----------------------------------------------------
        # Pop next partition
        # -----------------------------------------------------
        if not stack:
            break

        pl, pr, cdepth = stack.pop()

    return idx

if __name__ == "__main__":
    main_loo()
