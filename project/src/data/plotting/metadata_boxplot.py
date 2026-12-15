from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import ast
import numpy as np

DATA_ROOT = Path("/work3/claho/battery_datasets/processed/")
OUTPUT_DIR = Path("project/reports/figures/all_cells")
metadata_path = "metadata_combined.csv"
metadata = pd.read_csv(DATA_ROOT/ metadata_path, converters={"operational_cluster": ast.literal_eval})
#metadata = metadata[metadata["cycle_life_censored"] == False]
print("Number of unique cells: ", metadata["cell_id"].nunique())
print("Number of cells in dataframe: ",metadata.shape[0])


cycle_lives = {}
chrg_rates = {}
dchrg_rates = {}
temps = {}
for source, group in metadata.groupby("source_dataset"):
    cycle_lives[source]=  group["cycle_life"]
    print(f"{source} median cycle life: {cycle_lives[source].median()}")
    clusters = np.array(group["operational_cluster"].tolist())

    temps[source] = clusters[:, 0]
    chrg_rates[source] = clusters[:, 1]
    dchrg_rates[source] = clusters[:, 2]

fig, ax = plt.subplots(2, 2, figsize=(12, 8))
ax[0,0].boxplot(cycle_lives.values(), tick_labels = cycle_lives.keys())
ax[0,0].set_title("Cycle life")
ax[0,1].boxplot(temps.values(), tick_labels = temps.keys())
ax[0,1].set_title("Temperature")
ax[1,0].boxplot(chrg_rates.values(), tick_labels = chrg_rates.keys())
ax[1,0].set_title("Charge C-Rate")
ax[1,1].boxplot(dchrg_rates.values(), tick_labels = dchrg_rates.keys())
ax[1,1].set_title("Discharge C-Rate")
plt.tight_layout()

OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_DIR/"metadata_boxplot")

