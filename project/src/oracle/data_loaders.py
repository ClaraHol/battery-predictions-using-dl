import ast
from pathlib import Path

import numpy as np
import pandas as pd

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

# =============================================================================
# Data loading
# =============================================================================

def _canonical_condition(value):
    """Parse a serialized operating-condition tuple into canonical floats."""
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if len(value) != 3:
        raise ValueError(
            f"Expected (temp, charge_rate, discharge_rate), got {value}"
        )
    return tuple(float(x) for x in value)


def load_metadata(
    filename="public_cell_metadata_all_groups.csv",
    filename2="public_cell_metadata_cleaned.csv",
    exclude_datasets=None,
):
    df_all = pd.read_csv(METADATA_ROOT / filename)
    df_cleaned = pd.read_csv(METADATA_ROOT / filename2)

    # -------------------------------------------------------
    # Remove selected public datasets
    # -------------------------------------------------------
    add_paper_id = True
    if exclude_datasets is not None:
        exclude_datasets = {x.lower() for x in exclude_datasets}
        df_all = df_all[~df_all["source_dataset"].str.lower().isin(exclude_datasets)].copy()

        # Not strictly necessary, but keeps cleaned metadata consistent
        df_cleaned = df_cleaned[~df_cleaned["source_dataset"].str.lower().isin(exclude_datasets)].copy()
    
        if "pouch_test" in exclude_datasets: 
            add_paper_id = False
    
    print("Datasets included:")
    print(df_all["source_dataset"].value_counts().sort_index())

    # Keep consisting naming
    df_all["group_id"] = df_all["model_group_id"]

    train_df = df_all[df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()
    test_df = df_all[~df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()

    def prepare_metadata(df, add_paper_id = False):
        conditions = df["operational_cluster"].apply(ast.literal_eval)
     

        out = df[["cell_id", "group_id", "cycle_life"]].copy()
        out[["temp", "Chrg-rate", "Dchrg-rate"]] = pd.DataFrame(conditions.tolist(), index=df.index)
        if add_paper_id:
            out["paper_group_id"] = df["paper_group_id"].astype(int)

        return out.reset_index(drop=True)

    return prepare_metadata(train_df), prepare_metadata(test_df, add_paper_id=add_paper_id)


def _physical_columns(df: pd.DataFrame):
    """Physical-feature columns in file order."""
    return [c for c in df.columns if "physical" in c]


def load_feature_data(filename: str = FEATURE_FILE):
    """
    Build the paper's 28-dimensional SBI vector:

        [EFC50 physical features 0:14,
         abs(EFC50 physical features 0:14 - EFC0 physical features 0:14)]
    """
    df = pd.read_csv(DATA_ROOT / filename)

    required = {"cell_id", "curve_type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{filename} missing columns: {sorted(missing)}")

    efc0 = df[df["curve_type"] == "efc0"].set_index("cell_id")
    efc50 = df[df["curve_type"] == "efc50"].set_index("cell_id")

    assert efc0.index.is_unique, "Duplicate cell IDs at EFC 0"
    assert efc50.index.is_unique, "Duplicate cell IDs at EFC 50"

    physical0 = _physical_columns(efc0)
    physical50 = _physical_columns(efc50)

    if physical0 != physical50:
        raise ValueError(
            "EFC0 and EFC50 physical-feature columns differ or are ordered differently."
        )

    if len(physical0) < BASE_FEATURE_COUNT:
        raise ValueError(
            f"Need at least {BASE_FEATURE_COUNT} physical features per curve; "
            f"found {len(physical0)}."
        )

    base_cols = physical0[:BASE_FEATURE_COUNT]

    non_numeric_0 = [c for c in base_cols if not pd.api.types.is_numeric_dtype(efc0[c])]
    non_numeric_50 = [c for c in base_cols if not pd.api.types.is_numeric_dtype(efc50[c])]
    if non_numeric_0 or non_numeric_50:
        raise TypeError(
            f"Non-numeric physical features. "
            f"EFC0={non_numeric_0}, EFC50={non_numeric_50}"
        )

    common_ids = efc0.index.intersection(efc50.index)

    # Normalize features as in paper (Including data leeking >:( )

    x0 = efc0.loc[common_ids, base_cols].to_numpy(dtype=float)
    x50 = efc50.loc[common_ids, base_cols].to_numpy(dtype=float)

    X = np.hstack([x50, np.abs(x50 - x0)])

    out_cols = (
        [f"physical_efc50_{i:02d}" for i in range(BASE_FEATURE_COUNT)]
        + [f"physical_absdiff_{i:02d}" for i in range(BASE_FEATURE_COUNT)]
    )

    out = pd.DataFrame(X, index=common_ids, columns=out_cols)
    out.index.name = "cell_id"
    out = out.reset_index()

    assert len(out_cols) == FINAL_FEATURE_COUNT
    assert out["cell_id"].is_unique

    return out

def load_public_lodo_data(
    heldout_dataset,
    metadata_all=METADATA_ALL,
    metadata_cleaned=METADATA_CLEANED,
    feature_file=FEATURE_FILE,
):
    """
    Leave-one-dataset-out split using only the released public training data.

    Training:
        every public dataset except heldout_dataset

    Testing:
        every public membership belonging to heldout_dataset

    No <7 cluster filtering is done here.
    train_oracle() must:
        1. construct train+test feature scaling
        2. normalize
        3. remove training groups with <7 cells
        4. fit ElasticNets/meta-SVR
    """

    df_all = pd.read_csv(METADATA_ROOT / metadata_all)
    df_cleaned = pd.read_csv(METADATA_ROOT / metadata_cleaned)

    # ---------------------------------------------------------
    # Keep ONLY the public training memberships.
    # This excludes the pouch cells.
    # ---------------------------------------------------------
    public = df_all[df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()

    # Released-code cluster identity.
    public["group_id"] = public["model_group_id"]

    # Operating-condition coordinates.
    conditions = public["operational_cluster"].apply(_canonical_condition)

    public[["temp", "Chrg-rate", "Dchrg-rate"]] = pd.DataFrame(conditions.tolist(), index=public.index)

    heldout_dataset = heldout_dataset.lower()
    dataset_names = public["source_dataset"].str.lower()

    metadata_train = public[dataset_names != heldout_dataset].copy()
    metadata_test = public[dataset_names == heldout_dataset].copy()

    if metadata_test.empty:
        raise ValueError(
            f"No public cells found for dataset {heldout_dataset!r}. "
            f"Available datasets: "
            f"{sorted(public['source_dataset'].unique())}"
        )

    metadata_columns = [
        "cell_id",
        "source_dataset",
        "group_id",
        "temp",
        "Chrg-rate",
        "Dchrg-rate",
        "cycle_life",
    ]

    metadata_train = (metadata_train[metadata_columns].reset_index(drop=True))
    metadata_test = (metadata_test[metadata_columns].reset_index(drop=True))

    # ---------------------------------------------------------
    # Paper 28-D SBI representation.
    # Keep this unscaled here.
    # train_oracle handles normalization using train + test.
    # ---------------------------------------------------------
    feature_data = load_feature_data(feature_file)

    data_train = metadata_train.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )

    data_test = metadata_test.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )

    feature_columns = [c for c in feature_data.columns if c != "cell_id"]

    return data_train, data_test, feature_columns

def load_public_lodo_with_pouch(
    heldout_dataset,
    metadata_all=METADATA_ALL,
    metadata_cleaned=METADATA_CLEANED,
    feature_file=FEATURE_FILE,
):
    """
    Leave-one-public-dataset-out with ALL pouch cells added to training.

    Training:
        - all public datasets except heldout_dataset
        - all 123 pouch cells

    Test:
        - heldout public dataset only

    The held-out public dataset participates in the paper's transductive
    feature scaling, exactly as the pouch test set does in the original paper.
    """

    df_all = pd.read_csv(METADATA_ROOT / metadata_all)
    df_cleaned = pd.read_csv(METADATA_ROOT / metadata_cleaned)

    cleaned_ids = set(df_cleaned["cell_id"])


    # ---------------------------------------------------------
    # Distinguish public memberships from pouch cells
    # ---------------------------------------------------------
    is_public = df_all["cell_id"].isin(cleaned_ids)

    public = df_all[is_public].copy()
    pouch = df_all[~is_public].copy()

    # Use released-code cluster identity
    public["group_id"] = public["model_group_id"]
    pouch["group_id"] = pouch["model_group_id"]

    # ---------------------------------------------------------
    # Recover operating conditions
    # ---------------------------------------------------------
    for df in (public, pouch):
        conditions = df["operational_cluster"].apply(_canonical_condition)
        df[["temp", "Chrg-rate", "Dchrg-rate"]] = pd.DataFrame(conditions.tolist(), index=df.index)

    # ---------------------------------------------------------
    # Hold one PUBLIC dataset out
    # ---------------------------------------------------------
    heldout_dataset = heldout_dataset.lower()
    public_source = public["source_dataset"].str.lower()
    
    heldout_public = public[public_source == heldout_dataset].copy()
    remaining_public = public[public_source != heldout_dataset].copy()

    if heldout_public.empty:
        raise ValueError(
            f"No rows found for {heldout_dataset!r}. "
            f"Available public datasets: "
            f"{sorted(public['source_dataset'].unique())}"
        )

    # ---------------------------------------------------------
    # Pouch cells are now TRAINING data
    # ---------------------------------------------------------
    pouch = pouch.copy()
    pouch["source_dataset"] = "pouch"

    train = pd.concat([remaining_public, pouch],ignore_index=True,)
    test = heldout_public.copy()

    metadata_columns = [
        "cell_id",
        "source_dataset",
        "group_id",
        "temp",
        "Chrg-rate",
        "Dchrg-rate",
        "cycle_life",
    ]

    train = train[metadata_columns].reset_index(drop=True)
    test = test[metadata_columns].reset_index(drop=True)

    # ---------------------------------------------------------
    # SBI features
    # ---------------------------------------------------------
    feature_data = load_feature_data(feature_file)

    data_train = train.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )

    data_test = test.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )

    feature_columns = [c for c in feature_data.columns if c != "cell_id"]

    return data_train, data_test, feature_columns

def load_leave_one_dataset_out(
    heldout_dataset,
    metadata_all=METADATA_ALL,
    metadata_cleaned=METADATA_CLEANED,
    feature_file=FEATURE_FILE,
):
    """
    General leave-one-dataset-out split.

    Possible held-out datasets:
        elt_mj1
        snl_hg2
        snl_m1a
        tongji_25r
        tum_vtc5a
        pouch_test

    If a public dataset is held out:
        train = all remaining public + pouch
        test  = held-out public dataset

    If pouch_test is held out:
        train = all public datasets
        test  = pouch cells
    """

    df_all = pd.read_csv(METADATA_ROOT / metadata_all)
    df_cleaned = pd.read_csv(METADATA_ROOT / metadata_cleaned)

    public_ids = set(df_cleaned["cell_id"])

    # ---------------------------------------------------------
    # Public versus pouch
    # ---------------------------------------------------------
    public = df_all[df_all["cell_id"].isin(public_ids)].copy()
    pouch = df_all[~df_all["cell_id"].isin(public_ids)].copy()

    # Make the source label explicit
    pouch["source_dataset"] = "pouch_test"

    # Released model-group identity
    public["group_id"] = public["model_group_id"]
    pouch["group_id"] = pouch["model_group_id"]

    # ---------------------------------------------------------
    # Operating conditions
    # ---------------------------------------------------------
    for df in (public, pouch):

        conditions = df["operational_cluster"].apply(_canonical_condition)
        df[["temp", "Chrg-rate", "Dchrg-rate"]] = pd.DataFrame(conditions.tolist(), index=df.index,)

    heldout_dataset = heldout_dataset.lower()

    # ---------------------------------------------------------
    # Create split
    # ---------------------------------------------------------
    if heldout_dataset == "pouch_test":

        # Original paper experiment
        train = public.copy()
        test = pouch.copy()

        evaluation_group = "paper_group_id"

    else:

        public_source = (public["source_dataset"].str.lower())
        test = public[public_source == heldout_dataset].copy()
        remaining_public = public[public_source != heldout_dataset].copy()

        if test.empty:
            raise ValueError(
                f"No dataset named {heldout_dataset!r}. "
                f"Available: "
                f"{sorted(public['source_dataset'].unique())}"
            )

        # Pouch becomes training data
        train = pd.concat([remaining_public, pouch], ignore_index=True)
        evaluation_group = "group_id"

    # ---------------------------------------------------------
    # Keep metadata columns
    # ---------------------------------------------------------
    metadata_columns = [
        "cell_id",
        "underlying_cell_id",
        "source_dataset",
        "group_id",
        "paper_group_id",
        "temp",
        "Chrg-rate",
        "Dchrg-rate",
        "cycle_life",
    ]


    train = (train[metadata_columns].reset_index(drop=True))
    test = (test[metadata_columns].reset_index(drop=True))

    # ---------------------------------------------------------
    # SBI features
    # ---------------------------------------------------------
    feature_data = load_feature_data(feature_file)

    data_train = train.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )

    data_test = test.merge(
        feature_data,
        on="cell_id",
        how="inner",
        validate="one_to_one",
    )

    feature_columns = [c for c in feature_data.columns if c != "cell_id"]

    return data_train, data_test, feature_columns, evaluation_group
    