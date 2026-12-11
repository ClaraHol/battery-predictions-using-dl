import ast
from pathlib import Path
import pandas as pd
import numpy as np


ROOT = Path("/work3/claho/battery_datasets/processed")
MIN_CLUSTER_SIZE = 7

df_pouch = pd.read_csv(ROOT / "pouch_cells/pouch_cells_metadata.csv")
df_pouch["model_group_id"] = df_pouch.groupby(["operational_cluster"]).ngroup()
n_groups_pouch = df_pouch["model_group_id"].max() + 1
df_pouch = df_pouch.dropna(axis=0)




df_public = pd.read_csv(ROOT / "public_cell_metadata_all_groups.csv", converters={"operational_cluster": ast.literal_eval})
df_public["model_group_id"] = df_public.groupby(["operational_cluster"]).ngroup() + n_groups_pouch 

# # Original data remains untouched
# extra_rows = []

# # TUM: duplicate 35 °C rows into 30 °C clusters
# mask_35 = df_public["source_dataset"].str.startswith("tum") & df_public["operational_cluster"].apply(lambda x: x[0] == 35.0)

# copy_35 = df_public.loc[mask_35].copy()
# copy_35["operational_cluster"] = copy_35["operational_cluster"].apply(lambda x: (30.0, x[1], x[2]))
# extra_rows.append(copy_35)


# # TUM: duplicate 45 °C rows into 40 °C clusters
# mask_45 = df_public["source_dataset"].str.startswith("tum") & df_public["operational_cluster"].apply(lambda x: x[0] == 45.0)

# copy_45 = df_public.loc[mask_45].copy()
# copy_45["operational_cluster"] = copy_45["operational_cluster"].apply(lambda x: (40.0, x[1], x[2]))
# extra_rows.append(copy_45)

# # Add duplicated rows to original dataframe
# df_public_expanded = pd.concat([df_public] + extra_rows, ignore_index=True)


# Combine pouch and public cells into one csv file
metadata_cols = ["cell_id", "source_dataset", "operational_cluster", "cycle_life", "model_group_id"]
metadata_cols_pouch = ["cell_id", "source_dataset", "paper_group_id", "operational_cluster", "cycle_life", "model_group_id"]

df_all = pd.concat([df_public[metadata_cols], df_pouch[metadata_cols_pouch]], ignore_index=True)

#df_all["model_group_id"] = df_all.groupby(["operational_cluster"]).ngroup()
df_all.to_csv(ROOT / "metadata_combined.csv")
# Save as cleaned data
df_all=df_all[df_all["source_dataset"]!="pouch_test"]
df_all.to_csv(ROOT / "metadata_cleaned.csv")


# Remove all clusters in public that have less than MIN_CLUSTER_SIZE cells 
#df_public["model_group_id"] = df_public.groupby(["operational_cluster"]).ngroup()
#df_public = df_public[df_public.groupby("model_group_id")["cell_id"].transform("size") >= MIN_CLUSTER_SIZE].copy() 

# Compare number of surviving cells
df_paper = pd.read_csv(ROOT /"DL_data/oracle_train84_plus_pouch123_metadata(1).csv")
print(len(df_paper[df_paper["survives_min7"]==True]))
print(len(df_public))

print(df_public["operational_cluster"].unique())
print(df_paper[df_paper["survives_min7"]==True]["operational_cluster"].unique())

