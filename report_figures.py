"""
Step 6 of the pipeline: the 4-class light-curve figure used in the report (Figure 1).

Shows one training star from each of four classes (EW, HADS, L, M): the raw V and g light
curves over time (left) and the folded, binned curves the models actually receive (right).
Reuses the reading and folding code of cnn.py, so the figure shows exactly the model input.

Output: pictures/report_lightcurves.png.  Run with `python report_figures.py` (under a minute).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cnn  # same read_curve / fold / load_split as the experiment

SHOW = ("EW", "HADS", "L", "M")  # eclipsing binary, pulsator, irregular, Mira


def main():
    classes = sorted(set(pd.read_csv(cnn.DATA / "val.csv").v_class) & set(pd.read_csv(cnn.DATA / "test.csv").v_class))
    split, _ = cnn.load_split("train", classes)
    fig, axes = plt.subplots(len(SHOW), 2, figsize=(10, 2.1 * len(SHOW)))
    colors = {"v": "tab:green", "g": "tab:blue"}
    for row, label in enumerate(SHOW):
        i = int(np.flatnonzero(split["y"] == classes.index(label))[0])  # first training star of the class
        star = split["rows"].iloc[i]
        for band in cnn.BANDS:
            t, m = cnn.read_curve(cnn.DATA / star[f"{band}band_files"], band)
            axes[row, 0].scatter(t - 2450000, m, s=2, color=colors[band], label=f"{band.upper()} band")
            axes[row, 1].plot(np.arange(cnn.BINS) / cnn.BINS, split[band][0][i], color=colors[band])
        period = 10 ** split["v"][1][i][0] if split["v"][1][i][1] else None
        axes[row, 0].set_ylabel(f"{label}\nmag", fontsize=10)
        axes[row, 1].set_ylabel("delta mag", fontsize=9)
        for ax in axes[row]:
            ax.invert_yaxis()  # astronomers plot brighter (smaller magnitude) upward
        axes[row, 1].text(0.99, 0.05, f"P = {period:.3g} d" if period else "no period: binned over time",
                          transform=axes[row, 1].transAxes, ha="right", va="bottom", fontsize=8,
                          bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    axes[0, 0].set_title("Raw observations", fontsize=10)
    axes[0, 1].set_title("Model input: folded, 128 bins, median subtracted", fontsize=10)
    axes[0, 0].legend(markerscale=4, fontsize=8, loc="lower left")
    axes[-1, 0].set_xlabel("HJD - 2450000 (days)")
    axes[-1, 1].set_xlabel("phase")
    fig.tight_layout()
    fig.savefig(cnn.PICTURES / "report_lightcurves.png", dpi=200)
    plt.close(fig)
    print("Report figure completed: pictures/report_lightcurves.png")


if __name__ == "__main__":
    main()
