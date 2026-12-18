from pathlib import Path



DATA_ROOT_DL = Path("/work3/claho/battery_datasets/processed/DL_data")
DATA_ROOT_CLARA = Path("/zhome/07/c/168354/courses/battery-predictions-using-dl/project/src/inferencer/inference_results/")
METADATA_ROOT = Path("/work3/claho/battery_datasets/processed")

BASE_FEATURE_COUNT = 14
FINAL_FEATURE_COUNT = 28

HOLDOUT_PER_GROUP = 0
MIN_TRAIN_CELLS_PER_GROUP = 7

ALPHA_SBI = 0.8
C_SVR = 1.4
EPSILON_F_OPE = 0.2
L1_RATIO = 0.8

FEATURE_SELECTION_MODE = "released_code"
PAPER_TRANSDUCTIVE_SCALING = True
MI_RANDOM_STATE = None
RANDOM_STATE = 2



def get_paths(interpreter):
    out_dir = Path(f"/work3/claho/battery_models/oracle/{interpreter.lower()}")

    if interpreter == "paper":
        metadata_all = "DL_data/oracle_train84_plus_pouch123_metadata(1).csv"
        metadata_cleaned = "DL_data/public_cell_metadata_cleaned_released_exact.csv"
        feature_file = "experimental_inference_released_exact.csv"

    else:
        metadata_all = "metadata_combined.csv"
        metadata_cleaned = "metadata_cleaned.csv"
        feature_file = f"experimental_inference_other_{interpreter}_production.csv"


    return out_dir, metadata_all, metadata_cleaned, feature_file