"""
Step 3 of the pipeline: exploratory analysis of the catalog features (correlation + PCA).

Input:  data/manifest.csv, data/vband_catalog.csv, data/gband_catalog.csv
Output: data/pca_scores.csv          first 8 principal-component scores of every star
        pictures/pca.png             stars plotted on PC1-PC8 (pairs), colored by class
        pictures/correlations.png    correlation matrix of the 11 catalog features

This step is exploratory: it shows how much the V and g catalog features agree and how well
simple catalog features already separate the classes. The final models in cnn.py use the
folded light curves, not these PCA scores (a neural network can learn its own weighting of
the inputs, so it does not need PCA to reduce them first).

Run on its own with `python pca.py`, or through `python run_all.py`. Takes under a minute.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
(root / "pictures").mkdir(exist_ok=True)
manifest = pd.read_csv(root / "data" / "manifest.csv")
v = pd.read_csv(root / "data" / "vband_catalog.csv").set_index("asassn_name")
g = pd.read_csv(root / "data" / "gband_catalog.csv").set_index("ID")

# The light-curve file names and the catalog names are written slightly differently
# ("ASASSN-VJ..." vs "ASASSN-V J..."), so rebuild the catalog name from the file name.
v_names = manifest.vband_files.str.rsplit("/", n=1).str[-1].str.removesuffix(".dat").str.replace("ASASSN-VJ", "ASASSN-V J", regex=False)
g_names = manifest.gband_files.str.rsplit("/", n=1).str[-1].str.removesuffix(".dat").str.replace("ASASSN-V_", "ASASSN-V ", regex=False)
v = v.loc[v_names].reset_index(drop=True)
g = g.loc[g_names].reset_index(drop=True)

# 11 catalog features: brightness, amplitude, log period and LKSL statistic in each band,
# plus three color indices (Gaia BP-RP, 2MASS J-K, WISE W1-W2).
features = pd.DataFrame({
    "v_mag": v.mean_vmag,
    "g_mag": g.Mean_gmag,
    "v_amplitude": v.amplitude,
    "g_amplitude": g.Amplitude,
    "v_log_period": np.log10(v.period.where(v.period > 0)),
    "g_log_period": np.log10(g.Period.where(g.Period > 0)),
    "v_lksl": v.lksl_statistic,
    "g_lksl": g.LKSL_statistic,
    "bp_rp": v.bp_rp,
    "j_k": v.j_k,
    "w1_w2": v.w1_w2,
})

# Missing values (e.g. stars without a period) are filled with the feature median, then every
# feature is standardized to mean 0 and std 1 so that no unit dominates the PCA.
X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(features))
correlations = pd.DataFrame(X, columns=features.columns).corr()
print(correlations.round(2))

# Keep 8 of the 11 components: together they explain about 99% of the variance
# (printed below), so the last 3 add almost nothing.
pca = PCA(n_components=8)
coords = pca.fit_transform(X)

result = manifest[["star", "v_class", "g_class"]].copy()
for i in range(8):
    result[f"PC{i + 1}"] = coords[:, i]
result.to_csv(root / "data" / "pca_scores.csv", index=False)

# Plot the 10 most common classes, everything else as OTHER
classes = manifest.v_class.where(
    manifest.v_class.isin(manifest.v_class.value_counts().head(10).index),
    "OTHER"
)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, i in zip(axes.flat, range(0, 8, 2)):
    for name in classes.unique():
        mask = classes == name
        ax.scatter(coords[mask, i], coords[mask, i + 1],
                   s=8, alpha=0.7, label=name)
    ax.set_xlabel(f"PC{i + 1} ({pca.explained_variance_ratio_[i]:.1%})")
    ax.set_ylabel(f"PC{i + 2} ({pca.explained_variance_ratio_[i + 1]:.1%})")

handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=9)
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig(root / "pictures" / "pca.png", dpi=400)
plt.close()

print("Variance explained:", pca.explained_variance_ratio_.round(3))
print("Cumulative variance explained by 8 components:", round(pca.explained_variance_ratio_.sum(), 3))
print(pd.DataFrame(
    pca.components_.T,
    index=features.columns,
    columns=[f"PC{i + 1}" for i in range(8)]
).round(3))

# Correlation heatmap of the 11 features
plt.figure(figsize=(10, 8))
plt.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(11), features.columns, rotation=90)
plt.yticks(range(11), features.columns)
plt.colorbar()
plt.tight_layout()
plt.savefig(root / "pictures" / "correlations.png", dpi=400)
plt.close()
print("PCA completed: data/pca_scores.csv, pictures/pca.png, pictures/correlations.png")
