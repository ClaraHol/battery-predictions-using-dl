
from pathlib import Path
import pandas as pd



ROOT = Path("/work3/claho/battery_datasets/processed")

df_pouch_0 = pd.read_csv(ROOT / "pouch_cells/pouch_cells_early_curves.csv")
df_pouch_50 = pd.read_csv(ROOT / "pouch_cells/pouch_cells_efc50_curves.csv")

df_public_0 = pd.read_csv(ROOT / "public_charging_curve_early_all.csv")
df_public_50 = pd.read_csv(ROOT / "public_charging_curve_late_all.csv")

df_all_0 = pd.concat([df_public_0, df_pouch_0], ignore_index=True)
df_all_50 = pd.concat([df_public_50, df_pouch_50], ignore_index=True)

df_all_0.to_csv(ROOT / "all_efc0_curves.csv")
df_all_50.to_csv(ROOT / "all_efc50_curves.csv")