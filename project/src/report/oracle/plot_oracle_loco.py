"""Generate Oracle LOCO figures A and B and a booktabs table from the full run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator
import numpy as np
import pandas as pd

ROOT = Path("project/models/report/oracle_loco/full")
POPS = ["25R", "HG2", "M1A", "MJ1", "VTC5A", "VTC6", "POUCH"]
MODELS = ["Paper", "RNR Original", "RNR Revised", "NSF Original", "NSF Revised", "PCA embedding"]
PANELS = ["Paper", "RNR Revised", "NSF Revised"]
KEY = ["features", "population"]
INK = "#172f46"


def read(path):
    frame = pd.read_csv(path, dtype={"cell_id": str})
    frame["features"] = frame.features.str.replace("Refined", "Revised", regex=False)
    return frame


def metrics(root):
    m = read(root / "metrics.csv").set_index(KEY, verify_integrity=True)
    index = pd.MultiIndex.from_product([MODELS, POPS], names=KEY)
    if set(m.index) != set(index) or not m.n_trials.eq(192).all():
        raise ValueError("Expected the full 42-fold run with 192 trials each.")
    m = m.loc[index]
    if not np.isfinite(m.cell_mape_pct).all() or (m.cell_mape_pct <= 0).any():
        raise ValueError("Log colour scale requires finite, positive MAPEs.")
    counts = ["n_train", "n_train_used", "n_clusters_used", "n_test"]
    for name in MODELS[2:]:
        pd.testing.assert_frame_equal(m.loc[name, counts], m.loc[MODELS[1], counts])
    return m


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.12, facecolor="white")
    plt.close(fig)


def heatmap(m, out):
    table = m.cell_mape_pct.unstack().loc[MODELS, POPS]
    table["Macro"] = table.mean(axis=1)
    values = table.to_numpy()
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    norm = LogNorm(min(8, values.min()), max(650, values.max()))
    image = ax.imshow(values, cmap="YlOrRd", norm=norm, aspect="auto")
    ax.set_xticks(range(8), table.columns)
    ax.set_yticks(range(6), MODELS)
    ax.tick_params(length=0, pad=7, colors=INK)
    ax.get_xticklabels()[-1].set_weight("bold")
    for spine in ax.spines.values():
        spine.set_visible(False)
    for x in np.arange(.5, 7, 1):
        ax.axvline(x, color=INK if x == 6.5 else "white", lw=1.2)
    for y in np.arange(.5, 5, 1):
        ax.axhline(y, color=INK if y == .5 else "white", lw=1.2)
    for (i, j), val in np.ndenumerate(values):
        rgb = image.cmap(norm(val))[:3]
        color = "white" if np.dot(rgb, [.213, .715, .072]) < .51 else "#222222"
        ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=color,
                weight="bold" if j == 7 or (i, j) == (0, 6) else "normal")
    ax.add_patch(Rectangle((5.52, -.48), .96, .96, fill=False, lw=2, ec="black", zorder=4))
    bar = fig.colorbar(image, ax=ax, pad=.025, fraction=.045)
    ticks = [10, 20, 50, 100, 200, 500]
    bar.set_ticks(ticks, labels=[str(t) for t in ticks])
    bar.ax.minorticks_off()
    bar.set_label("Cell MAPE (%)", labelpad=8)
    ax.set_title("Oracle prediction error by held-out population", loc="left",
                 fontsize=14, color=INK, weight="bold", pad=14)
    ax.text(0, -.17, "The outline marks the paper’s pouch result. The macro average weights each population equally.",
            transform=ax.transAxes, fontsize=9, color=INK)
    save(fig, out / "oracle_A_mape.png")


def scatter(m, root, out):
    p = read(root / "predictions.csv")
    if p.duplicated(["features", "cell_id"]).any() or p[KEY + ["cell_id"]].isna().any().any():
        raise ValueError("Missing or repeated cell identifiers.")
    ref = m
    counts = p.groupby(KEY).size()
    if not counts.sort_index().equals(ref.n_test.sort_index()):
        raise ValueError("Prediction counts disagree with metrics.csv.")
    p["error"] = 100 * (p.prediction - p.lifetime).abs() / p.lifetime
    np.testing.assert_allclose(p.groupby(KEY).error.mean().loc[ref.index],
                               ref.cell_mape_pct, rtol=1e-6, atol=1e-5)
    p = p[p.features.isin(PANELS)].copy()
    matched = [p[p.features == name].set_index("cell_id").sort_index()[["population", "lifetime"]]
               for name in PANELS[1:]]
    pd.testing.assert_frame_equal(*matched)
    values = p[["lifetime", "prediction"]].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Nonpositive or missing lifetime on log axes. Inspect predictions.csv.")
    xlim = (p.lifetime.min() / 1.2, p.lifetime.max() * 1.2)
    ylim = (values.min() / 1.3, values.max() * 1.3)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.245, top=.88, wspace=.10)
    for ax, name in zip(axes, PANELS):
        df = p[p.features == name]
        ax.set(xscale="log", yscale="log", xlim=xlim, ylim=ylim)
        ax.set_axisbelow(True)
        ax.grid(color="#dce4ec", lw=.65)
        ax.plot(xlim, xlim, "--", color="#45515f", lw=1.2, zorder=1)
        for pop, color, marker in zip(POPS, plt.get_cmap("tab10").colors, "os^DPXv"):
            cells = df[df.population == pop]
            ax.scatter(cells.lifetime, cells.prediction, label=pop, color=color, s=25,
                       marker=marker, edgecolor="white", linewidth=.35, alpha=.77)
        ax.set_title(f"{name}  (n = {len(df)})", fontsize=12, color=INK, weight="bold", pad=10)
        for axis, limits in [(ax.xaxis, xlim), (ax.yaxis, ylim)]:
            axis.set_major_locator(LogLocator(base=10, subs=(1, 3) if limits[1]/limits[0]<400 else (1,)))
            axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            axis.set_minor_formatter(plt.NullFormatter())
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Predicted lifetime (EFC)", labelpad=7)
    fig.text(.53, .135, "Measured lifetime (EFC)", ha="center", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=7,
               frameon=False, handletextpad=.25, columnspacing=1.6)
    save(fig, out / "oracle_B_lifetimes.png")


def utilization(m, out):
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\caption{Training data retained for the final Oracle fits. Each fraction gives the number of unique cells used in at least one retained cluster over the number of eligible training cells. The five project representations share the same counts.}",
             r"\label{tab:oracle-training}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"& \multicolumn{3}{c}{Paper} & \multicolumn{3}{c}{Project} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Held out & Cells & Used (\%) & Clusters & Cells & Used (\%) & Clusters \\", r"\midrule"]
    for pop in POPS:
        row = [pop]
        for name in MODELS[:2]:
            r = m.loc[(name, pop)]
            row += [f"{r.n_train_used}/{r.n_train}", f"{100*r.n_train_used/r.n_train:.1f}",
                    str(r.n_clusters_used)]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out / "oracle_training.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.input_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    results = metrics(args.input_dir)
    heatmap(results, output)
    utilization(results, output)
    scatter(results, args.input_dir, output)
    print(f"Saved both figures and the LaTeX table in {output}")
