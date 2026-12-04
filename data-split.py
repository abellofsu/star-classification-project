"""
Step 2 of the pipeline: split the sampled stars into train / validation / test sets.

Input:  data/manifest.csv (written by sample_asassn.py): one row per star with its V-band
        class, its g-band class, and the paths of its V and g light-curve files.
Output: data/train.csv, data/val.csv, data/test.csv (about 70 / 15 / 15, stratified by class)
        data/competing_classifications.csv (stars whose V and g catalogs disagree on the class)

Run on its own with `python data-split.py`, or through `python run_all.py`. Takes a few seconds.
"""
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
data = root / "data"
manifest = pd.read_csv(data / "manifest.csv")

# The V and g catalogs disagree on the class of about 1 in 5 stars (mostly L in V vs SR in g).
# We cannot tell which label is right, so these stars are set aside instead of trained on.
competing = manifest[manifest.v_class != manifest.g_class].copy()
competing["classification_status"] = "competing classification by ASAS-SN"
competing.to_csv(data / "competing_classifications.csv", index=False)

# Stars where both catalogs agree: start everyone in train, then move 15% of each class to
# val and 15% to test (stratified, so every split keeps the class proportions).
agreed = manifest[manifest.v_class == manifest.g_class].copy()
agreed["split"] = "train"
rng = np.random.default_rng(42)  # fixed seed: the split is identical on every run

for _, group in agreed.groupby("v_class"):
    indices = rng.permutation(group.index.to_numpy())
    if len(indices) < 7:
        # 15% of fewer than 7 stars rounds to 0 or 1, too few to score; keep them in train only
        continue
    n = round(len(indices) * 0.15)
    agreed.loc[indices[:n], "split"] = "val"
    agreed.loc[indices[n:2 * n], "split"] = "test"

for name in ("train", "val", "test"):
    agreed[agreed.split == name].to_csv(data / f"{name}.csv", index=False)

print("Competing classifications (set aside):", len(competing))
print(agreed.split.value_counts())
print(pd.crosstab(agreed.v_class, agreed.split))
print("Split completed: data/train.csv, data/val.csv, data/test.csv")
