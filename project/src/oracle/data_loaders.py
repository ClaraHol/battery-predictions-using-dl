import ast
import numpy as np
import pandas as pd
import config

# =============================================================================
# Configuration
# =============================================================================
INTERPRETER = "pca"
OUT_DIR, METADATA_ALL, METADATA_CLEANED, FEATURE_FILE = config.get_paths(INTERPRETER)

# =============================================================================
# Data loading
# =============================================================================

def load_metadata(
    filename="public_cell_metadata_all_groups.csv",
    filename2="public_cell_metadata_cleaned.csv",
    exclude_datasets=None,
):
    df_all = pd.read_csv(config.METADATA_ROOT / filename, converters={"operational_cluster": ast.literal_eval})
    df_cleaned = pd.read_csv(config.METADATA_ROOT / filename2, converters={"operational_cluster": ast.literal_eval})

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
    print("Training datasets:")
    print(df_cleaned["source_dataset"].value_counts().sort_index())

    # Keep consisting naming
    df_all["group_id"] = df_all["model_group_id"]

    train_df = df_all[df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()
    test_df = df_all[~df_all["cell_id"].isin(df_cleaned["cell_id"])].copy()

    def prepare_metadata(df, add_paper_id = False):
        conditions = df["operational_cluster"]
     

        out = df[["cell_id", "group_id", "cycle_life"]].copy()
        out[["temp", "Chrg-rate", "Dchrg-rate"]] = pd.DataFrame(conditions.tolist(), index=df.index)
        if add_paper_id:
            out["paper_group_id"] = df["paper_group_id"].astype(int)

        return out.reset_index(drop=True)

    return prepare_metadata(train_df), prepare_metadata(test_df, add_paper_id=add_paper_id)


def _physical_columns(df: pd.DataFrame):
    """Physical-feature columns in file order."""
    if INTERPRETER == "paper":
        return [c for c in df.columns if "physical" in c]
    elif INTERPRETER == "pca":
        return [c for c in df.columns if "PC" in c]
    else:
        return [c for c in df.columns if "feature" in c]

def load_feature_data(filename: str = FEATURE_FILE, interpreter: str = INTERPRETER):
    """
    Build the paper's 28-dimensional SBI vector:

        [EFC50 physical features 0:14,
         abs(EFC50 physical features 0:14 - EFC0 physical features 0:14)]
    """
    if interpreter == "paper":
        df = pd.read_csv(config.DATA_ROOT_DL / filename, converters={"operational_cluster": ast.literal_eval})
    else:
        df = pd.read_csv(config.DATA_ROOT_CLARA / filename, converters={"operational_cluster": ast.literal_eval})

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

    if len(physical0) < config.BASE_FEATURE_COUNT:
        raise ValueError(
            f"Need at least {config.BASE_FEATURE_COUNT} physical features per curve; "
            f"found {len(physical0)}."
        )

    base_cols = physical0[:config.BASE_FEATURE_COUNT]

    non_numeric_0 = [c for c in base_cols if not pd.api.types.is_numeric_dtype(efc0[c])]
    non_numeric_50 = [c for c in base_cols if not pd.api.types.is_numeric_dtype(efc50[c])]
    if non_numeric_0 or non_numeric_50:
        raise TypeError(f"Non-numeric physical features. EFC0={non_numeric_0}, EFC50={non_numeric_50}")

    common_ids = efc0.index.intersection(efc50.index)

    # Normalize features as in paper (Including data leeking >:( )
    x0 = efc0.loc[common_ids, base_cols].to_numpy(dtype=float)
    x50 = efc50.loc[common_ids, base_cols].to_numpy(dtype=float)

    X = np.hstack([x50, np.abs(x50 - x0)])

    out_cols = (
        [f"physical_efc50_{i:02d}" for i in range(config.BASE_FEATURE_COUNT)]
        + [f"physical_absdiff_{i:02d}" for i in range(config.BASE_FEATURE_COUNT)]
    )

    out = pd.DataFrame(X, index=common_ids, columns=out_cols)
    out.index.name = "cell_id"
    out = out.reset_index()
    #['HG2', 'MJ1', 'M1A', '25R', 'VTC5A', 'VTC6', 'PA', 'PBC', 'PD']


    assert len(out_cols) == config.FINAL_FEATURE_COUNT
    assert out["cell_id"].is_unique

    return out

def load_leave_one_dataset_out(heldout_dataset, metadata_all=METADATA_ALL, metadata_cleaned=METADATA_CLEANED, feature_file=FEATURE_FILE):
    """
    General leave-one-dataset-out split.

    If a public dataset is held out:
        train = all remaining public + pouch
        test  = held-out public dataset

    If pouch_test is held out:
        train = all public datasets
        test  = pouch cells
    """

    df_all = pd.read_csv(config.METADATA_ROOT / metadata_all, converters={"operational_cluster": ast.literal_eval})
    df_cleaned = pd.read_csv(config.METADATA_ROOT / metadata_cleaned, converters={"operational_cluster": ast.literal_eval})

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
    # Keep metadata columns
    # ---------------------------------------------------------
   
    metadata_columns = [
        "cell_id",
        "source_dataset",
        "group_id",
        "paper_group_id",
        "temp",
        "Chrg-rate",
        "Dchrg-rate",
        "cycle_life",
    ]

    
    # ---------------------------------------------------------
    # Operating conditions
    # ---------------------------------------------------------
    for df in (public, pouch):
        conditions = df["operational_cluster"]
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
        if INTERPRETER != "paper":
            train["group_id"]=train.groupby(["operational_cluster"]).ngroup()
            test["group_id"]=test.groupby(["operational_cluster"]).ngroup()
            train["model_group_id"]=train["group_id"]
            test["model_group_id"]=test["group_id"]




    train = (train[metadata_columns].reset_index(drop=True))
    test = (test[metadata_columns].reset_index(drop=True))

    # ---------------------------------------------------------
    # SBI features
    # ---------------------------------------------------------
    feature_data = load_feature_data(feature_file)

    data_train = train.merge(feature_data, on="cell_id", how="inner", validate="one_to_one")
    data_test = test.merge(feature_data, on="cell_id", how="inner", validate="one_to_one")

    feature_columns = [c for c in feature_data.columns if c != "cell_id"]

    return data_train, data_test, feature_columns, evaluation_group
    