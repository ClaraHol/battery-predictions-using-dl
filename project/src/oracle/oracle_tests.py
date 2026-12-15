import numpy as np
import pandas as pd

from pathlib import Path
from sklearn import linear_model
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.neighbors import NearestNeighbors
import scipy.stats as stats

from data_loaders import  load_public_lodo_with_pouch, load_leave_one_dataset_out
from paper_accurate_oracle import train_oracle
import matplotlib.pyplot as plt

from joblib import Parallel, delayed, parallel_config
import contextlib
import io
import optuna

from sklearn.model_selection import KFold


optuna.logging.set_verbosity(optuna.logging.ERROR)

# =============================================================================
# Configuration
# =============================================================================

INTERPRETER = "paper"

DATA_ROOT = Path("/work3/claho/battery_datasets/DL_data")
METADATA_ROOT = Path("/work3/claho/battery_datasets/DL_data")
# OUT_DIR = Path(f"/work3/claho/battery_models/oracle/{INTERPRETER.lower()}")
OUT_DIR = Path("project/models/Results_For_Email")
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

def knn_analysis(group1, group2, group1_features, group2_features):

    knn = NearestNeighbors(n_neighbors=3)
    knn.fit(group1_features)
    distance_mat, neighbours_mat = knn.kneighbors(group2_features)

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
    plt.ylabel("Life ratio")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"project/reports/figures/paper_oracle/feature_life_ratio.png", dpi = 300)

    spearman_correlation = stats.spearmanr(neighbor_analysis["feature_distance"], np.log(neighbor_analysis["life_ratio"]))
    print(f"\n {spearman_correlation=}")


    print(group2[["cell_id", "cycle_life", "prediction", "loss"]].sort_values("loss", ascending=False))
    return

def loo_elasticnet_validation(
    data_train,
    feature_columns,
    alpha_sbi=ALPHA_SBI,
    l1_ratio=L1_RATIO,
    transductive_scaling=PAPER_TRANSDUCTIVE_SCALING,
):
    """
    Leave-one-cell-out validation of ONLY the base ElasticNet.

    For each cell:
      1. Hold out that cell.
      2. Use the remaining cells from the SAME operational-condition group
         to train the ElasticNet.
      3. Apply the paper's feature scaling.
      4. Apply the paper/released-code feature-selection behavior.
      5. Predict the held-out cell directly with the ElasticNet.

    The SVR/meta-predictor is never used.

    Parameters
    ----------
    data_train : pd.DataFrame
        Must contain: cell_id, group_id, cycle_life, feature_columns

    feature_columns : list[str]
        The 28 paper SBI features.

    transductive_scaling : bool
        True: Reproduce the released paper behavior: the held-out feature vector contributes to feature normalization.
        False: Normalization is fitted using training cells only.

    Returns
    -------
    results : pd.DataFrame
        One row per held-out cell.

    group_results : pd.DataFrame
        Metrics for each operational-condition group.
    """

    rows = []

    # ------------------------------------------------------------------
    # For paper-faithful transductive scaling, every cell participates
    # in the normalization statistics.
    # ------------------------------------------------------------------
    if transductive_scaling:
        X_all = data_train[feature_columns].to_numpy(dtype=float)

        global_scaler = fit_paper_feature_scaler(
            train_X=X_all,
            test_X=X_all,
            transductive=True,
        )

        data_scaled = data_train.copy()
        data_scaled.loc[:, feature_columns] = apply_paper_feature_scaler(X_all, global_scaler)

    # ------------------------------------------------------------------
    # Leave one cell out
    # ------------------------------------------------------------------
    for test_idx in data_train.index:

        test_cell = data_train.loc[[test_idx]].copy()
        group_id = test_cell["group_id"].iloc[0]

        # Training cells ONLY from the same operating-condition group
        train_group = data_train[(data_train["group_id"] == group_id) & (data_train.index != test_idx)].copy()

        # Match the paper requirement: at least 7 cells to fit a base predictor
        if len(train_group) < MIN_TRAIN_CELLS_PER_GROUP:
            print(
                f"Skipping {test_cell['cell_id'].iloc[0]}: "
                f"group {group_id} has only {len(train_group)} "
                "remaining training cells."
            )
            continue

        # --------------------------------------------------------------
        # Scaling
        # --------------------------------------------------------------
        if transductive_scaling:
            # Already scaled using all features, including held-out cell
            train_group_scaled = data_scaled.loc[train_group.index]
            test_cell_scaled = data_scaled.loc[[test_idx]]

        else:
            # Clean LOO: held-out cell does NOT influence normalization.
            
            # Fit scaling on all non-held-out cells, consistent with the
            # global feature-normalization stage of the paper.
            scale_train = data_train.drop(index=test_idx)

            scaler = fit_paper_feature_scaler(
                train_X=scale_train[feature_columns].to_numpy(dtype=float),
                transductive=False,
            )

            train_group_scaled = train_group.copy()
            test_cell_scaled = test_cell.copy()

            train_group_scaled.loc[:, feature_columns] = (
                apply_paper_feature_scaler(
                    train_group[feature_columns].to_numpy(dtype=float),
                    scaler,
                )
            )

            test_cell_scaled.loc[:, feature_columns] = (
                apply_paper_feature_scaler(
                    test_cell[feature_columns].to_numpy(dtype=float),
                    scaler,
                )
            )

        # --------------------------------------------------------------
        # Base-predictor training
        # --------------------------------------------------------------
        X_train = train_group_scaled[feature_columns].to_numpy(dtype=float)
        y_train = train_group_scaled["cycle_life"].to_numpy(dtype=float)

        # Same feature-selection / zeroing used by paper-accurate oracle
        X_train = select_and_zero_features(X_train, y_train, mode=FEATURE_SELECTION_MODE)

        model = linear_model.ElasticNet(alpha=alpha_sbi, l1_ratio=l1_ratio, random_state=0)
        model.fit(X_train, y_train)

        # --------------------------------------------------------------
        # Direct held-out prediction
        # --------------------------------------------------------------
        X_test = test_cell_scaled[feature_columns].to_numpy(dtype=float)
        y_true = float(test_cell["cycle_life"].iloc[0])

        # Note: We do NOT separately zero test features.
        # Features excluded during training have coefficient = 0 anyway.
        y_pred = float(np.abs(X_test @ model.coef_+ model.intercept_)[0])

        absolute_error = abs(y_pred - y_true)
        ape = 100 * absolute_error / y_true

        rows.append(
            {
                "cell_id": test_cell["cell_id"].iloc[0],
                "group_id": group_id,
                "cycle_life": y_true,
                "prediction": y_pred,
                "absolute_error": absolute_error,
                "absolute_percentage_error": ape,
                "n_training_cells": len(train_group),
            }
        )

    # ==================================================================
    # Evaluation
    # ==================================================================
    results = pd.DataFrame(rows)

    group_rows = []

    for group_id, group in results.groupby("group_id"):

        y_true = group["cycle_life"].to_numpy()
        y_pred = group["prediction"].to_numpy()

        mape = group["absolute_percentage_error"].mean()
        median_ape = group["absolute_percentage_error"].median()

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))

        # R² needs at least two samples and non-zero target variance
        if len(group) > 1 and np.std(y_true) > 0:
            r2 = r2_score(y_true, y_pred)
        else:
            r2 = np.nan

        group_rows.append(
            {
                "group_id": group_id,
                "n_cells": len(group),
                "mape_percent": mape,
                "median_ape_percent": median_ape,
                "rmse": rmse,
                "r2": r2,
            }
        )

    group_results = (pd.DataFrame(group_rows).sort_values("group_id").reset_index(drop=True))

    # ------------------------------------------------------------------
    # Overall metrics
    # ------------------------------------------------------------------
    avg_mape = results["absolute_percentage_error"].mean()
    median_ape = results["absolute_percentage_error"].median()
    std_ape = results["absolute_percentage_error"].std()
    equal_weight_group_mape = group_results["mape_percent"].mean()

    print("\nDirect ElasticNet LOOCV MAPE by group:")
    print(group_results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print(f"\nLOOCV average cell MAPE: {avg_mape:.2f}%")
    print(f"LOOCV median cell APE: {median_ape:.2f}%")
    print(f"LOOCV std. dev. cell APE: {std_ape:.2f} percentage points")
    print(f"LOOCV equal-weight group MAPE: {equal_weight_group_mape:.2f}%")
    print(f"Evaluated cells: {len(results)}")

    return results, group_results

def leave_one_dataset_out():
    df_all = pd.read_csv(METADATA_ROOT / METADATA_ALL)
    df_cleaned = pd.read_csv(METADATA_ROOT / METADATA_CLEANED)

    public = df_all[df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()

    datasets = sorted(public["source_dataset"].dropna().unique())

    summary = []
    predictions = {}

    print("\nDatasets:")
    for dataset in datasets:
        print(f"  {dataset}")

    for dataset in datasets:

        print("\n" + "=" * 70)
        print(f"HELD OUT DATASET: {dataset}")
        print("=" * 70)

        data_train, data_test, feature_columns = (load_public_lodo_data(heldout_dataset=dataset))

        print(f"Training memberships before min-7 filter: {len(data_train)}")
        print(f"Test memberships: {len(data_test)}")
        print(f"Test groups: {data_test['group_id'].nunique()}")

        cell_mape, group_mape, df_eval, df_group = (
            train_oracle(
                data_train=data_train,
                test_data=data_test,
                feature_columns=feature_columns,
                group_name="group_id",
                save_outputs=False,
            )
        )

        summary.append({
            "heldout_dataset": dataset,
            "n_test_cells": len(data_test),
            "n_test_groups": data_test["group_id"].nunique(),
            "cell_mape_percent": cell_mape,
            "group_mape_percent": group_mape,
        })

        predictions[dataset] = df_eval.copy()

        print(
            f"\n{dataset}: "
            f"cell MAPE={cell_mape:.2f}%, "
            f"group MAPE={group_mape:.2f}%"
        )

    results = pd.DataFrame(summary)

    print("\n" + "=" * 70)
    print("LEAVE-ONE-DATASET-OUT RESULTS")
    print("=" * 70)

    print(results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    return results, predictions

def leave_one_dataset_out_with_pouch(exclude_datasets = None):

    df_all = pd.read_csv(METADATA_ROOT / METADATA_ALL)
    df_cleaned = pd.read_csv(METADATA_ROOT / METADATA_CLEANED)
    
    if exclude_datasets is not None:
        exclude_datasets = {x.lower() for x in exclude_datasets}
        df_all = df_all[~df_all["source_dataset"].str.lower().isin(exclude_datasets)].copy()

        # Not strictly necessary, but keeps cleaned metadata consistent
        df_cleaned = df_cleaned[~df_cleaned["source_dataset"].str.lower().isin(exclude_datasets)].copy()

    public = df_all[df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()

    datasets = sorted(public["source_dataset"].dropna().unique())

    summary = []
    predictions = {}

    for dataset in datasets:

        print("\n" + "=" * 72)
        print(f"HELD OUT PUBLIC DATASET: {dataset} (POUCH INCLUDED IN TRAINING)")
        print("=" * 72)

        data_train, data_test, feature_columns = load_public_lodo_with_pouch(heldout_dataset=dataset)
    

        print("\nTraining composition:")
        print(data_train["source_dataset"].value_counts().sort_index())

        print(f"\nTraining memberships before min-7 filter: {len(data_train)}")
        print(f"Test memberships: {len(data_test)}")
        print(f"Test groups: {data_test['group_id'].nunique()}")

        

        cell_mape, group_mape, df_eval, df_group = (
            train_oracle(
                data_train=data_train,
                test_data=data_test,
                feature_columns=feature_columns,
                group_name="group_id",
                save_outputs=False,
            )
        )
        knn_analysis(data_train, data_test, feature_columns)

        summary.append({
            "heldout_dataset": dataset,
            "pouch_in_training": True,
            "n_train_memberships_before_filter": len(data_train),
            "n_test_cells": len(data_test),
            "n_test_groups": data_test["group_id"].nunique(),
            "cell_mape_percent": cell_mape,
            "group_mape_percent": group_mape,
        })

        predictions[dataset] = df_eval.copy()

        print(
            f"\n{dataset}: "
            f"cell MAPE={cell_mape:.2f}%, "
            f"group MAPE={group_mape:.2f}%"
        )

    results = pd.DataFrame(summary)

    print("\n" + "=" * 72)
    print("LODO + POUCH TRAINING RESULTS")
    print("=" * 72)

    print(results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    return results, predictions

def matched_condition_mean_baseline(
    data_train,
    data_test,
    min_train_cells=7,
):
    """
    Baseline:
      1. Keep training groups with >= min_train_cells.
      2. Compute mean lifetime of each training group.
      3. Match test groups by (temp, charge rate, discharge rate).
      4. If several training groups share the condition, average their
         group means equally.
      5. Predict every test cell at that condition with this mean.

    Test groups with no exact operating-condition match are not predicted.
    """

    match_cols = ["temp", "Chrg-rate", "Dchrg-rate"]

    # ---------------------------------------------------------
    # Same >=7 group requirement as the oracle
    # ---------------------------------------------------------
    group_sizes = data_train.groupby("group_id").size()
    keep_groups = group_sizes[group_sizes >= min_train_cells].index
    train = data_train[data_train["group_id"].isin(keep_groups)].copy()

    print(
        f"After min-{min_train_cells} filtering: "
        f"{len(train)} memberships / "
        f"{train['group_id'].nunique()} groups"
    )

    # ---------------------------------------------------------
    # Mean lifetime for EACH released training group
    # ---------------------------------------------------------
    train_group_means = (
        train
        .groupby(["group_id"] + match_cols, as_index=False)
        .agg(train_group_mean=("cycle_life", "mean"), n_train_cells=("cycle_life", "size"))
    )

    # ---------------------------------------------------------
    # Several released groups can occupy the same operating
    # condition. Average their group means equally.
    # ---------------------------------------------------------
    condition_lookup = (
        train_group_means
        .groupby(match_cols, as_index=False)
        .agg(
            prediction=("train_group_mean", "mean"),
            n_matching_train_groups=("group_id", "nunique"),
            n_matching_train_cells=("n_train_cells", "sum"),
        )
    )

    # ---------------------------------------------------------
    # Match held-out cells to a training operating condition
    # ---------------------------------------------------------
    df_eval = data_test.merge(condition_lookup, on=match_cols, how="left")
    df_eval["matched"] = df_eval["prediction"].notna()

    matched = df_eval[df_eval["matched"]].copy()
    unmatched = df_eval[~df_eval["matched"]].copy()

    # ---------------------------------------------------------
    # Coverage
    # ---------------------------------------------------------
    n_cells_total = len(df_eval)
    n_cells_matched = len(matched)

    n_groups_total = df_eval["group_id"].nunique()
    n_groups_matched = matched["group_id"].nunique()

    cell_coverage = 100 * n_cells_matched / n_cells_total if n_cells_total else np.nan

    group_coverage = (
        100 * n_groups_matched / n_groups_total
        if n_groups_total
        else np.nan
    )

    # ---------------------------------------------------------
    # Nothing to evaluate if no condition overlaps
    # ---------------------------------------------------------
    if matched.empty:
        print("\nNo exact training/test operating-condition matches.")

        return {
            "cell_mape": np.nan,
            "group_mape": np.nan,
            "cell_coverage_percent": cell_coverage,
            "group_coverage_percent": group_coverage,
            "predictions": matched,
            "group_results": pd.DataFrame(),
            "unmatched": unmatched,
            "train_group_means": train_group_means,
        }

    # ---------------------------------------------------------
    # Cell-level error
    # ---------------------------------------------------------
    matched["ape_percent"] = 100 * np.abs(matched["cycle_life"] - matched["prediction"]) / matched["cycle_life"]
    

    cell_mape = matched["ape_percent"].mean()

    # ---------------------------------------------------------
    # Test-group error
    #
    # Same idea as paper group MAPE:
    # error between mean true lifetime and mean prediction
    # ---------------------------------------------------------
    group_results = (
        matched
        .groupby("group_id", as_index=False)
        .agg(
            n_test_cells=("cell_id", "size"),
            true_mean=("cycle_life", "mean"),
            predicted_mean=("prediction", "mean"),
            temp=("temp", "first"),
            charge_rate=("Chrg-rate", "first"),
            discharge_rate=("Dchrg-rate", "first"),
            n_matching_train_groups=("n_matching_train_groups", "first"),
            n_matching_train_cells=("n_matching_train_cells", "first"),
        )
    )

    group_results["group_ape_percent"] = 100 * np.abs(group_results["true_mean"] - group_results["predicted_mean"]) / group_results["true_mean"]
    group_mape = group_results["group_ape_percent"].mean()
    

    # ---------------------------------------------------------
    # Print useful summary
    # ---------------------------------------------------------
    print("\nMatched-condition mean baseline")
    print(f"Cell coverage: {n_cells_matched}/{n_cells_total} ({cell_coverage:.1f}%)")
    print(f"Group coverage: {n_groups_matched}/{n_groups_total} ({group_coverage:.1f}%)")

    print(f"Cell MAPE:  {cell_mape:.2f}%")
    print(f"Group MAPE: {group_mape:.2f}%")

    print("\nMatched test groups:")
    print(group_results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if len(unmatched):
        print("\nUnmatched operating conditions:")
        print(unmatched[match_cols].drop_duplicates().sort_values(match_cols).to_string(index=False))

    return {
        "cell_mape": cell_mape,
        "group_mape": group_mape,
        "cell_coverage_percent": cell_coverage,
        "group_coverage_percent": group_coverage,
        "predictions": matched,
        "group_results": group_results,
        "unmatched": unmatched,
        "train_group_means": train_group_means,
    }

def _leave_one_dataset_out_worker(dataset, optimize_hyperparameters, n_trials):
    """
    Run the complete nested LODO procedure for one held-out dataset.

    Returns everything needed by leave_one_dataset_out_all().
    """

    # Capture output so parallel workers don't interleave their print statements.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    log_buffer = io.StringIO()

    with contextlib.redirect_stdout(log_buffer):

        print("\n" + "=" * 80)
        print(f"HELD OUT DATASET: {dataset}")
        print("=" * 80)

        (
            data_train,
            data_test,
            feature_columns,
            evaluation_group,
        ) = load_leave_one_dataset_out(
            heldout_dataset=dataset
        )

        print("\nTraining composition:")
        print(data_train["source_dataset"].value_counts().sort_index())
        print(
            f"\nTraining memberships before min-7 filter: "
            f"{len(data_train)}"
        )
        print(f"Test memberships: {len(data_test)}")
        print(
            f"Test groups: "
            f"{data_test[evaluation_group].nunique()}"
        )

        # =====================================================
        # INNER 5-FOLD HYPERPARAMETER SEARCH
        # =====================================================
        if optimize_hyperparameters:

            print(
                "\nRunning paper-style 5-fold "
                "hyperparameter optimization..."
            )

            (
                best_params,
                best_cv_mape,
                study,
            ) = optimize_oracle_hyperparameters(
                data_train=data_train,
                feature_columns=feature_columns,
                heldout_dataset=dataset,
                n_trials=n_trials,
                random_state=0,
            )

            print("\nBest hyperparameters:")
            print(f"  alpha_sbi       = {best_params['alpha_sbi']}")
            print(f"  C_svr           = {best_params['C_svr']}")
            print(
                f"  epsilon_f_ope   = "
                f"{best_params['epsilon_f_ope']}"
            )
            print(f"  l1_ratio        = {best_params['l1_ratio']}")
            print(f"  5-fold cell MAPE = {best_cv_mape:.2f}%")

        else:

            best_params = {
                "alpha_sbi": ALPHA_SBI,
                "C_svr": C_SVR,
                "epsilon_f_ope": EPSILON_F_OPE,
                "l1_ratio": L1_RATIO,
            }

            best_cv_mape = np.nan
            study = None

        # =====================================================
        # OUTER HELD-OUT DATASET
        # =====================================================
        (
            cell_mape,
            group_mape,
            df_eval,
            df_group,
        ) = train_oracle(
            data_train=data_train,
            test_data=data_test,
            feature_columns=feature_columns,

            alpha_sbi=best_params["alpha_sbi"],
            C_svr=best_params["C_svr"],
            epsilon_f_ope=best_params["epsilon_f_ope"],
            l1_ratio=best_params["l1_ratio"],

            group_name=evaluation_group,
            save_outputs=False,
        )

        summary_row = {
            "heldout_dataset": dataset,
            "alpha_sbi": best_params["alpha_sbi"],
            "C_svr": best_params["C_svr"],
            "epsilon": best_params["epsilon_f_ope"],
            "l1_ratio": best_params["l1_ratio"],
            "cv_cell_mape_percent": best_cv_mape,
            "cell_mape_percent": cell_mape,
            "group_mape_percent": group_mape,
        }

        print(
            f"\n{dataset}: "
            f"cell MAPE={cell_mape:.2f}%, "
            f"group MAPE={group_mape:.2f}%"
        )

    return {
        "dataset": dataset,
        "summary": summary_row,
        "predictions": df_eval,
        "study": study,
        "log": log_buffer.getvalue(),
    }

<<<<<<< HEAD

def leave_one_dataset_out_all(
    optimize_hyperparameters=True,
    n_trials=192,
    n_jobs=6,
):
=======
def leave_one_dataset_out_all(optimize_hyperparameters=True, n_trials=192, n_jobs=6):
    if INTERPRETER == "paper":
        datasets = [
            "elt_mj1",
            "snl_hg2",
            "snl_m1a",
            "tongji_25r",
            "tum_vtc5a",
            "pouch_test",
        ]
    else:
        datasets = [
            "cmu",
            "snl_lfp",
            "snl_nmc",
            "tongji",
            "tum",
            "pouch_test",
        ]
>>>>>>> 8098df5dd26e6b5cb2dfec6f00d33a6f712e82bf

    datasets = [
        "elt_mj1",
        "snl_hg2",
        "snl_m1a",
        "tongji_25r",
        "tum_vtc5a",
        "pouch_test",
    ]

    with parallel_config(
        backend="loky",
        inner_max_num_threads=1,
    ):
        outputs = Parallel(
            n_jobs=n_jobs,
            verbose=10,
        )(
            delayed(_leave_one_dataset_out_worker)(
                dataset,
                optimize_hyperparameters,
                n_trials,
            )
            for dataset in datasets
        )

    # =========================================================
    # COLLECT RESULTS
    # =========================================================
    summary = []
    predictions = {}
    studies = {}

    # joblib preserves the order of the input iterable, so this
    # remains in the same dataset order as before.
    for output in outputs:

        dataset = output["dataset"]

        # Print each dataset's output as one block instead of allowing
        # the six workers to interleave their stdout.
        print(output["log"], end="")

        summary.append(output["summary"])
        predictions[dataset] = output["predictions"]

        if output["study"] is not None:
            studies[dataset] = output["study"]

    results = pd.DataFrame(summary)

    print("\n" + "=" * 80)
    print("NESTED LEAVE-ONE-DATASET-OUT RESULTS")
    print("=" * 80)

    print(
        results.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )
    results.to_csv(f"project/reports/oracle_results/{INTERPRETER}.csv")

    return results, predictions, studies
def leave_one_dataset_out_old(
    optimize_hyperparameters=True,
    n_trials=192,
):

    datasets = ["elt_mj1", "snl_hg2", "snl_m1a", "tongji_25r", "tum_vtc5a", "pouch_test"]

    summary = []
    predictions = {}
    studies = {}

    for dataset in datasets:

        print("\n" + "=" * 80)
        print(f"HELD OUT DATASET: {dataset}")
        print("=" * 80)

        (
            data_train,
            data_test,
            feature_columns,
            evaluation_group,
        ) = load_leave_one_dataset_out(
            heldout_dataset=dataset
        )

        print("\nTraining composition:")
        print(data_train["source_dataset"].value_counts().sort_index())
        print(f"\nTraining memberships before min-7 filter: {len(data_train)}")
        print(f"Test memberships: {len(data_test)}")
        print(f"Test groups: {data_test[evaluation_group].nunique()}")

        # =====================================================
        # INNER 5-FOLD HYPERPARAMETER SEARCH
        # =====================================================
        if optimize_hyperparameters:

            print("\nRunning paper-style 5-fold hyperparameter optimization...")

            (
                best_params,
                best_cv_mape,
                study,
            ) = optimize_oracle_hyperparameters(
                data_train=data_train,
                feature_columns=feature_columns,
                heldout_dataset=dataset,
                n_trials=n_trials,
                random_state=0,
            )

            studies[dataset] = study

            print("\nBest hyperparameters:")
            print(f"  alpha_sbi       = {best_params['alpha_sbi']}")
            print(f"  C_svr           = {best_params['C_svr']}")
            print(f"  epsilon_f_ope   = {best_params['epsilon_f_ope']}")
            print(f"  l1_ratio        = {best_params['l1_ratio']}")
            print(f"  5-fold cell MAPE = {best_cv_mape:.2f}%")
        
        else:

            best_params = {
                "alpha_sbi": ALPHA_SBI,
                "C_svr": C_SVR,
                "epsilon_f_ope": EPSILON_F_OPE,
                "l1_ratio": L1_RATIO,
            }

            best_cv_mape = np.nan

        # =====================================================
        # OUTER HELD-OUT DATASET
        # =====================================================
        (
            cell_mape,
            group_mape,
            df_eval,
            df_group,
        ) = train_oracle(
            data_train=data_train,
            test_data=data_test,
            feature_columns=feature_columns,

            alpha_sbi=best_params["alpha_sbi"],
            C_svr=best_params["C_svr"],
            epsilon_f_ope=best_params["epsilon_f_ope"],
            l1_ratio=best_params["l1_ratio"],

            group_name=evaluation_group,
            save_outputs=False,
        )

        predictions[dataset] = df_eval.copy()

        summary.append(
            {
                "heldout_dataset": dataset,
                "alpha_sbi": best_params["alpha_sbi"],
                "C_svr": best_params["C_svr"],
                "epsilon": best_params["epsilon_f_ope"],
                "l1_ratio": best_params["l1_ratio"],
                "cv_cell_mape_percent": best_cv_mape,
                "cell_mape_percent": cell_mape,
                "group_mape_percent": group_mape,
            }
        )

        print(
            f"\n{dataset}: "
            f"cell MAPE={cell_mape:.2f}%, "
            f"group MAPE={group_mape:.2f}%"
        )

    results = pd.DataFrame(summary)

    print("\n" + "=" * 80)
    print("NESTED LEAVE-ONE-DATASET-OUT RESULTS")
    print("=" * 80)

    print(results.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    return results, predictions, studies


# =============================================================================
# Paper-style nested 5-fold hyperparameter optimization
# =============================================================================

PAPER_SEARCH_SPACE = {
    "alpha_f_sbi": [0.8, 0.9, 1.0, 1.1],
    "C_f_ope": [0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
    "epsilon_f_ope": [0.1, 0.2],
    "l1_ratio": [0.4, 0.5, 0.6, 0.7, 0.8],
}


def make_inner_5fold_splits(
    data_train,
    n_splits=5,
    random_state=0,
):
    """
    Construct five inner CV folds from the OUTER training data.

    If underlying_cell_id is available, all memberships belonging to the
    same physical cell are kept in the same fold. This avoids leakage caused
    by the released preprocessing occasionally placing one physical cell in
    multiple model clusters.

    The outer held-out dataset is not present here.
    """

    if "underlying_cell_id" in data_train.columns:
        split_column = "underlying_cell_id"
    else:
        split_column = "cell_id"

    unique_cells = data_train[[split_column]].drop_duplicates().reset_index(drop=True)

    if len(unique_cells) < n_splits:
        raise ValueError(f"Only {len(unique_cells)} unique cells available; cannot perform {n_splits}-fold CV.")

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    folds = []

    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(unique_cells)
    ):
        train_ids = set(unique_cells.iloc[train_idx][split_column])
        val_ids = set(unique_cells.iloc[val_idx][split_column])
        
        inner_train = data_train[data_train[split_column].isin(train_ids)].copy()
        inner_val = data_train[data_train[split_column].isin(val_ids)].copy()
        
        folds.append((inner_train.reset_index(drop=True), inner_val.reset_index(drop=True)))            

    return folds
def paper_5fold_cv_score(
    data_train,
    feature_columns,
    alpha_sbi,
    C_svr,
    epsilon_f_ope,
    l1_ratio,
    folds=None,
    random_state=0,
):
    """
    Return mean CELL MAPE across the five validation folds.

    This mirrors objective_linear_k_fold() in the released code.

    train_oracle() should already:
      - construct transductive train+validation scaling
      - normalize using ddof=1
      - remove training groups with <7 memberships AFTER scaling
      - fit ElasticNets
      - fit the meta-SVR
    """

    if folds is None:
        folds = make_inner_5fold_splits(data_train, n_splits=5, random_state=random_state)

    fold_mapes = []

    for fold_number, (inner_train, inner_val) in enumerate(folds):

        # train_oracle currently prints quite a lot.
        # Suppress it during the grid search.
        with contextlib.redirect_stdout(io.StringIO()):

            try:
                cell_mape, _, _, _ = train_oracle(
                    data_train=inner_train,
                    test_data=inner_val,
                    feature_columns=feature_columns,

                    alpha_sbi=alpha_sbi,
                    C_svr=C_svr,
                    epsilon_f_ope=epsilon_f_ope,
                    l1_ratio=l1_ratio,

                    save_outputs=False,

                    # Paper hyperparameter objective is cell MAPE.
                    # The grouping choice therefore does not affect
                    # the objective itself.
                    group_name="group_id",
                )

            except ValueError:
                # For example, if an inner fold leaves too few surviving
                # model groups for the meta-SVR.
                return np.inf

        fold_mapes.append(cell_mape)

    return float(np.mean(fold_mapes))
def optimize_oracle_hyperparameters(
    data_train,
    feature_columns,
    heldout_dataset,
    n_trials=192,
    random_state=0,
):
    """
    Paper-style Optuna grid search performed ONLY on the outer training data.

    Returns
    -------
    best_params : dict
    best_cv_mape : float
    study : optuna.Study
    """

    # ---------------------------------------------------------
    # Make folds ONCE so every hyperparameter combination sees
    # exactly the same five splits.
    # ---------------------------------------------------------
    folds = make_inner_5fold_splits(
        data_train,
        n_splits=5,
        random_state=random_state,
    )

    sampler = optuna.samplers.GridSampler(
        PAPER_SEARCH_SPACE,
        seed=0,
    )

    study = optuna.create_study(
        study_name=f"lodo_{heldout_dataset}",
        direction="maximize",
        sampler=sampler,
    )

    def objective(trial):

        alpha_sbi = trial.suggest_categorical("alpha_f_sbi", PAPER_SEARCH_SPACE["alpha_f_sbi"])
        C_svr = trial.suggest_categorical("C_f_ope", PAPER_SEARCH_SPACE["C_f_ope"])
        epsilon_f_ope = trial.suggest_categorical("epsilon_f_ope", PAPER_SEARCH_SPACE["epsilon_f_ope"])
        l1_ratio = trial.suggest_categorical("l1_ratio", PAPER_SEARCH_SPACE["l1_ratio"])

        mean_cell_mape = paper_5fold_cv_score(
            data_train=data_train,
            feature_columns=feature_columns,

            alpha_sbi=alpha_sbi,
            C_svr=C_svr,
            epsilon_f_ope=epsilon_f_ope,
            l1_ratio=l1_ratio,

            folds=folds,
            random_state=random_state,
        )

        if not np.isfinite(mean_cell_mape):
            return -1e12

        # Released paper code:
        #     return -ave_mape
        #
        # because Optuna uses direction="maximize".
        return -mean_cell_mape

    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        show_progress_bar=False,
    )

    trial = study.best_trial

    best_params = {
        "alpha_sbi": trial.params["alpha_f_sbi"],
        "C_svr": trial.params["C_f_ope"],
        "epsilon_f_ope": trial.params["epsilon_f_ope"],
        "l1_ratio": trial.params["l1_ratio"],
    }

    best_cv_mape = -trial.value

    return best_params, best_cv_mape, study


<<<<<<< HEAD
=======

# =============================================================================
# Bootstrap feature selection
# =============================================================================
def _k_value(n_features: int):
    return (10 if n_features > 10 else 5 if n_features > 6 else 3 if n_features > 3 else 1)

def select_and_zero_features_with_mask(
    X,
    y,
    mode=config.FEATURE_SELECTION_MODE,
    mi_random_state=0,
):
    """
    Same feature-selection logic as select_and_zero_features(), but also
    returns which features were retained.

    For the bootstrap diagnostic I recommend mi_random_state=0 initially.
    This isolates instability caused by resampling the cells rather than
    adding stochasticity from mutual_info_regression itself.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.shape[0] < 2:
        raise ValueError("Need at least 2 samples.")

    k = _k_value(X.shape[1])

    selector = SelectKBest(score_func=lambda a, b: mutual_info_regression(a, b, random_state=mi_random_state), k=k)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selector.fit(X, y)

    scores = selector.scores_.copy()
    X_selected = X.copy()

    # ------------------------------------------------------------------
    # Released-code behaviour
    # ------------------------------------------------------------------
    if mode == "released_code":
        ranked = np.argsort(-scores)
        excluded = ranked[X.shape[0] - 1:]

        keep_mask = np.ones(X.shape[1], dtype=bool)
        keep_mask[excluded] = False

        X_selected[:, excluded] = 0.0

    # ------------------------------------------------------------------
    # Intended SelectKBest behaviour
    # ------------------------------------------------------------------
    elif mode == "top_k":
        keep_mask = selector.get_support()
        X_selected[:, ~keep_mask] = 0.0
    
    elif mode == "keep_all":
        keep_mask = np.ones(X.shape[1], dtype=bool)
        
        
    else:
        raise ValueError(
            f"Unknown mode: {mode}"
        )

    return X_selected, keep_mask, scores


# =============================================================================
# Fit one base ElasticNet
# =============================================================================
def fit_base_model_for_bootstrap(X, y, alpha_sbi, l1_ratio, feature_selection_mode=config.FEATURE_SELECTION_MODE, mi_random_state=0,):
    """
    Fit exactly one base predictor.
    Returns: intercept, coefficients, keep_mask, MI scores
    """

    X_selected, keep_mask, mi_scores = select_and_zero_features_with_mask(X, y, mode=feature_selection_mode, mi_random_state=mi_random_state)
   
    model = linear_model.ElasticNet(alpha=alpha_sbi, l1_ratio=l1_ratio, random_state=0)
    model.fit(X_selected, y)

    return float(model.intercept_), model.coef_.copy(), keep_mask.copy(), mi_scores.copy()


# =============================================================================
# Main bootstrap
# =============================================================================

def bootstrap_base_coefficients(
    data_train,
    feature_columns,
    alpha_sbi=config.ALPHA_SBI,
    l1_ratio=config.L1_RATIO,
    n_bootstrap=1000,
    random_state=42,
    mi_random_state=0,
    min_group_size=config.MIN_TRAIN_CELLS_PER_GROUP,
):
    """
    Bootstrap the paper's group-specific ElasticNet coefficients.

    IMPORTANT
    ---------
    `data_train` should contain the SAME feature values that are supplied
    to Stage 1 of train_oracle().

    In other words:
        - use the same outer-fold feature normalization
        - use the same >=7 group filtering
        - THEN call this function

    For every operational group:

        1. Fit a reference ElasticNet on all cells.
        2. Sample n cells WITH replacement.
        3. Re-run the paper's feature-selection step.
        4. Fit a new ElasticNet.
        5. Store its intercept and 28 coefficients.
        6. Measure coefficient stability.
        7. Measure prediction stability on the original group.

    Returns
    -------
    group_summary: One row per operational group.
    feature_summary: One row per group x SBI feature.
    bootstrap_results: One row per bootstrap iteration.
    """

    rng = np.random.default_rng(random_state)
    feature_columns = list(feature_columns)

    if len(feature_columns) != 28:
        raise ValueError(
            f"Expected 28 SBI features, "
            f"got {len(feature_columns)}."
        )

    group_summary_rows = []
    feature_summary_rows = []
    bootstrap_rows = []

    # ================================================================
    # Loop over base-predictor groups
    # ================================================================

    for group_id, group in data_train.groupby(
        "group_id",
        sort=True,
    ):

        group = group.reset_index(drop=True)

        n_cells = len(group)

        if n_cells < min_group_size:
            continue

        print(f"\nBootstrapping {group_id}: n={n_cells}")

        X_full = group[feature_columns].to_numpy(dtype=float)
        y_full = group["cycle_life"].to_numpy(dtype=float)

        # ------------------------------------------------------------
        # Operating condition
        # ------------------------------------------------------------

        meta = group[["temp", "Chrg-rate", "Dchrg-rate"]].drop_duplicates()
        

        if len(meta) != 1:
            raise ValueError(f"{group_id} has multiple operating conditions.")

        temp, charge, discharge = (meta.iloc[0].to_numpy(dtype=float))

        # ============================================================
        # Reference fit using every cell
        # ============================================================

        reference_intercept, reference_coef, reference_keep, reference_mi = fit_base_model_for_bootstrap(X_full, y_full, alpha_sbi=alpha_sbi, l1_ratio=l1_ratio, mi_random_state=mi_random_state,)

        reference_prediction = np.abs(X_full @ reference_coef + reference_intercept)
        reference_mape = 100 * np.mean(np.abs(reference_prediction - y_full) / y_full)
        

        # ============================================================
        # Storage
        # ============================================================

        boot_intercepts = np.zeros(n_bootstrap)
        boot_coefs = np.zeros((n_bootstrap, len(feature_columns)))
        boot_keep = np.zeros((n_bootstrap, len(feature_columns)), dtype=bool)
        boot_predictions = np.zeros((n_bootstrap, n_cells))
        boot_mape = np.zeros(n_bootstrap)
        boot_group_mean_prediction = np.zeros(n_bootstrap)
        # ============================================================
        # Bootstrap loop
        # ============================================================

        for b in range(n_bootstrap):

            sample_idx = rng.integers(low=0, high=n_cells, size=n_cells)
            X_boot = X_full[sample_idx]
            y_boot = y_full[sample_idx]

            try:
                intercept, coef, keep_mask, _ = fit_base_model_for_bootstrap(X_boot, y_boot, alpha_sbi=alpha_sbi, l1_ratio=l1_ratio, mi_random_state=mi_random_state)

            except Exception as exc:

                print(f"Bootstrap failed: {group_id}, b={b}: {exc}")

                boot_intercepts[b] = np.nan
                boot_coefs[b, :] = np.nan
                boot_keep[b, :] = False
                boot_predictions[b, :] = np.nan
                boot_mape[b] = np.nan
                boot_group_mean_prediction[b] = np.nan

                continue

            boot_intercepts[b] = intercept
            boot_coefs[b, :] = coef
            boot_keep[b, :] = keep_mask

            # --------------------------------------------------------
            # Evaluate every bootstrap model on the SAME original
            # group. This is for stability, not generalization.
            # --------------------------------------------------------

            prediction = np.abs(X_full @ coef + intercept)
            boot_predictions[b, :] = prediction
            boot_mape[b] = 100 * np.mean(np.abs(prediction - y_full) / y_full)
            boot_group_mean_prediction[b] = prediction.mean()

            # --------------------------------------------------------
            # Similarity to reference coefficient vector
            # --------------------------------------------------------

            ref_norm = np.linalg.norm(reference_coef)
            boot_norm = np.linalg.norm(coef)

            if ref_norm > 1e-12 and boot_norm > 1e-12:
                cosine_similarity = np.dot(reference_coef,coef) / (ref_norm * boot_norm)
                
            else:
                cosine_similarity = np.nan

            relative_l2 = np.linalg.norm(coef - reference_coef) / (ref_norm + 1e-12)

            row = {
                "group_id": group_id,
                "bootstrap": b,
                "n_cells": n_cells,
                "temp": temp,
                "charge_rate": charge,
                "discharge_rate": discharge,
                "intercept": intercept,
                "n_selected_features": int(keep_mask.sum()),
                "n_nonzero_coefficients": int(np.sum(np.abs(coef) > 1e-10)),
                "cosine_similarity_to_reference": cosine_similarity,
                "relative_coef_l2_to_reference": relative_l2,
                "group_train_mape": boot_mape[b],
                "group_mean_prediction": boot_group_mean_prediction[b],
            }

            for j, feature in enumerate(feature_columns):
                row[f"coef_{j:02d}"] = coef[j]
                row[f"selected_{j:02d}"] = int(keep_mask[j])

            bootstrap_rows.append(row)

        # ============================================================
        # Remove failed bootstrap iterations
        # ============================================================

        valid = np.isfinite(boot_intercepts)
        boot_intercepts_valid = (boot_intercepts[valid])
        boot_coefs_valid = (boot_coefs[valid])
        boot_keep_valid = (boot_keep[valid])
        boot_predictions_valid = (boot_predictions[valid])
        boot_mape_valid = (boot_mape[valid])
        boot_group_mean_valid = (boot_group_mean_prediction[valid])
        
        if len(boot_intercepts_valid) == 0:
            continue

        # ============================================================
        # Coefficient vector stability
        # ============================================================

        ref_norm = np.linalg.norm(reference_coef)
        cosine_values = []
        relative_l2_values = []

        for coef in boot_coefs_valid:
            coef_norm = np.linalg.norm(coef)

            if (coef_norm > 1e-12 and ref_norm > 1e-12):
                cosine_values.append(np.dot(reference_coef, coef) / ( ref_norm * coef_norm))

            relative_l2_values.append(np.linalg.norm(coef - reference_coef)/ (ref_norm + 1e-12))

        cosine_values = np.asarray(cosine_values)
        relative_l2_values = np.asarray(relative_l2_values)

        # ============================================================
        # Prediction stability
        # ============================================================

        prediction_mean = np.nanmean(boot_predictions_valid, axis=0)
        prediction_std = np.nanstd(boot_predictions_valid, axis=0, ddof=1)

        prediction_cv = prediction_std / (np.abs(prediction_mean) + 1e-12)
        group_mean_prediction_cv = np.nanstd(boot_group_mean_valid, ddof=1)/(np.abs(np.nanmean(boot_group_mean_valid)) + 1e-12)
        

        # ============================================================
        # Summary for this operational group
        # ============================================================

        group_summary_rows.append(
            {
                "group_id": group_id,
                "n_cells": n_cells,
                "temp": temp,
                "charge_rate": charge,              
                "discharge_rate": discharge,
                "n_bootstrap_valid": int(valid.sum()),
                "reference_train_mape": reference_mape,
                "reference_nonzero_coefs": int(np.sum(np.abs(reference_coef) > 1e-10)),
                "reference_selected_features": int(reference_keep.sum()),
                "median_cosine_similarity": np.nanmedian(cosine_values),
                "p05_cosine_similarity": np.nanpercentile(cosine_values, 5),
                "median_relative_coef_l2": np.nanmedian(relative_l2_values),
                "p95_relative_coef_l2": np.nanpercentile(relative_l2_values, 95),
                "intercept_mean": np.nanmean(boot_intercepts_valid),
                "intercept_std": np.nanstd(boot_intercepts_valid, ddof=1),
                "median_cell_prediction_cv": np.nanmedian(prediction_cv),
                "p95_cell_prediction_cv": np.nanpercentile(prediction_cv, 95),
                "group_mean_prediction_cv": group_mean_prediction_cv,
                "median_bootstrap_train_mape": np.nanmedian(boot_mape_valid),
                "p95_bootstrap_train_mape": np.nanpercentile(boot_mape_valid, 95),
            }
        )

        # ============================================================
        # Per-feature stability
        # ============================================================

        for j, feature in enumerate(feature_columns):

            coef_j = boot_coefs_valid[:, j]
            selected_j = (boot_keep_valid[    :, j])
            nonzero_j = (np.abs(coef_j)> 1e-10)
            ref_coef = (reference_coef[j])

            # --------------------------------------------------------
            # Sign agreement is only meaningful if reference
            # coefficient itself is non-zero.
            # --------------------------------------------------------

            if abs(ref_coef) > 1e-10:
                sign_agreement = np.mean(np.sign(coef_j) == np.sign(ref_coef))

            else:
                sign_agreement = np.nan

            feature_summary_rows.append(
                {
                    "group_id": group_id,
                    "feature": feature,
                    "reference_coefficient": ref_coef,
                    "reference_selected": bool(reference_keep[j]),
                    "reference_mi_score": reference_mi[j],
                    "selection_frequency": np.mean(selected_j),
                    "nonzero_frequency": np.mean(nonzero_j),
                    "sign_agreement": sign_agreement,
                    "coef_mean": np.nanmean(coef_j),
                    "coef_std": np.nanstd(coef_j, ddof=1),
                    "coef_q025": np.nanpercentile(coef_j, 2.5),
                    "coef_median": np.nanmedian(coef_j),
                    "coef_q975": np.nanpercentile(coef_j, 97.5),
                }
            )

    # =================================================================
    # Output dataframes
    # =================================================================

    group_summary = pd.DataFrame(group_summary_rows)
    feature_summary = pd.DataFrame(feature_summary_rows)
    bootstrap_results = pd.DataFrame(bootstrap_rows)

    if len(group_summary):
        group_summary = group_summary.sort_values("median_cosine_similarity").reset_index(drop=True)
        

    return group_summary, feature_summary, bootstrap_results
    
def run_bootstrap():
    data_train, data_test, feature_columns, evaluation_group = (load_leave_one_dataset_out(heldout_dataset="pouch_test"))

    # IMPORTANT:
    # Apply exactly the same feature normalization and >=7 filtering here
    # that your LODO/oracle pipeline applies before fitting the base models.
    #
    # Then:

    group_stability, feature_stability, bootstrap_raw = (
        bootstrap_base_coefficients(
            data_train=data_train,
            feature_columns=feature_columns,

            # Published paper parameters
            alpha_sbi=0.8,
            l1_ratio=0.8,

            n_bootstrap=1000,
            random_state=42,

            # Keep deterministic initially so bootstrap sampling is the
            # source of variability.
            mi_random_state=0,
        )
    )

    print("\nBASE MODEL COEFFICIENT STABILITY")
    print(group_stability.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    #results, predictions, studies = leave_one_dataset_out_all(optimize_hyperparameters=True, n_trials=256, n_jobs=6)      
    return     

>>>>>>> 8098df5dd26e6b5cb2dfec6f00d33a6f712e82bf
def main():
    results, predictions, studies = leave_one_dataset_out_all(
        optimize_hyperparameters=True,
        n_trials=256,
        n_jobs=6,
    )      
    
    return results, predictions




if __name__ == "__main__":
    main()
