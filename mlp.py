"""
Step 4 of the pipeline: first MLP baselines (written before the folded-curve models in cnn.py).

Two simple feed-forward networks, each trained on one band (V or g) and tested on both bands:
  1. light-curve MLP: the raw light curve in time order, resampled to 128 points
     (NOT phase-folded), median subtracted.  128 -> 64 -> 32 -> classes
  2. catalog MLP: three catalog features per star (amplitude, mean magnitude, log10 period),
     standardized with the training statistics.  3 -> 32 -> 16 -> classes

Both train for 100 full-batch epochs with Adam and plain cross-entropy. They are the starting
point that motivated the folded inputs, class weighting and early stopping used in cnn.py.

Input:  data/train.csv, data/test.csv, the .dat light curves, data/{v,g}band_catalog.csv
Output: models/mlp_{v,g}.pt, models/catalog_mlp_{v,g}.pt, results/mlp_baselines.csv
Run on its own with `python mlp.py`, or through `python run_all.py`. Takes under a minute on a CPU.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn

root = Path(__file__).resolve().parent
data = root / "data"
(root / "models").mkdir(exist_ok=True)
(root / "results").mkdir(exist_ok=True)

torch.manual_seed(42)  # fixed seed so the weights start the same on every run
train = pd.read_csv(data / "train.csv")
test = pd.read_csv(data / "test.csv")
classes = sorted(train.v_class.unique())
class_ids = {label: i for i, label in enumerate(classes)}
results = []  # (model, train band, test band, accuracy, macro-F1), saved at the end


def curve(filename, band):
    """Read one .dat light curve and resample it to 128 points in time order.

    Some .dat files contain only a header and no observations; those return None and the
    star is skipped. Magnitudes that are missing or not physical (<= 0 or >= 30) are removed.
    """
    df = pd.read_csv(data / filename, sep=r"\s+", skiprows=1 if band == "v" else 0)
    col = "MAG" if band == "v" else "mag"
    mag = pd.to_numeric(df.sort_values("HJD")[col], errors="coerce").to_numpy()
    mag = mag[np.isfinite(mag) & (mag > 0) & (mag < 30)]
    if not len(mag):
        print("Empty light curve:", filename)
        return None
    # linear interpolation onto 128 evenly spaced positions along the sorted observations
    mag = np.interp(np.linspace(0, len(mag) - 1, 128), np.arange(len(mag)), mag)
    return (mag - np.median(mag)).astype("float32")


def load_curves(rows):
    """Resampled V and g curves for every star that has a usable curve in BOTH bands."""
    g, v, labels, keep = [], [], [], []
    for i, star in enumerate(rows.itertuples()):
        gc = curve(star.gband_files, "g")
        vc = curve(star.vband_files, "v")
        if gc is None or vc is None:
            continue
        g.append(gc)
        v.append(vc)
        labels.append(class_ids[star.v_class])
        keep.append(i)
    return {"g": np.stack(g), "v": np.stack(v)}, torch.tensor(labels), rows.iloc[keep]


print("Reading light curves (stars with an empty V or g file are skipped)...")
light_train, y_train, train_rows = load_curves(train)
light_test, y_test, test_rows = load_curves(test)
print(f"Light curves loaded: {len(y_train)} train stars, {len(y_test)} test stars")

v = pd.read_csv(data / "vband_catalog.csv").set_index("asassn_name")
g = pd.read_csv(data / "gband_catalog.csv").set_index("ID")


def catalog(rows, band):
    """Amplitude, mean magnitude and log10(period) from the catalog of one band.

    File names and catalog names differ slightly ("ASASSN-VJ..." vs "ASASSN-V J..."),
    so the catalog name is rebuilt from the file name. Missing periods become NaN.
    """
    names = rows[f"{band}band_files"].str.rsplit("/", n=1).str[-1].str.removesuffix(".dat")
    if band == "v":
        names = names.str.replace("ASASSN-VJ", "ASASSN-V J", regex=False)
        x = v.loc[names, ["amplitude", "mean_vmag", "period"]].to_numpy(dtype="float32")
    else:
        names = names.str.replace("ASASSN-V_", "ASASSN-V ", regex=False)
        x = g.loc[names, ["Amplitude", "Mean_gmag", "Period"]].to_numpy(dtype="float32")
    x[:, 2] = np.log10(np.where(x[:, 2] > 0, x[:, 2], np.nan))
    x[~np.isfinite(x)] = np.nan
    return x


catalog_train = {band: catalog(train_rows, band) for band in ("g", "v")}
catalog_test = {band: catalog(test_rows, band) for band in ("g", "v")}


def score(model_name, band, test_band, predictions):
    accuracy = (predictions == y_test).float().mean().item()
    # macro-F1 over the classes present in the test set (same definition as cnn.py)
    f1 = f1_score(y_test.numpy(), predictions.numpy(), labels=np.unique(y_test.numpy()),
                  average="macro", zero_division=0)
    results.append((model_name, band, test_band, round(accuracy, 3), round(f1, 3)))
    print(f"{model_name} {band} -> {test_band}: accuracy {accuracy:.3f}, macro-F1 {f1:.3f}")


# ---- 1. light-curve MLP: input = the 128 resampled magnitudes (time order, not folded)
for band in ("g", "v"):
    x = torch.tensor(light_train[band], dtype=torch.float32)

    lightcurve_model = nn.Sequential(
        nn.Linear(128, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, len(classes)),
    )

    optimizer = torch.optim.Adam(lightcurve_model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 101):  # full-batch gradient descent, 100 epochs
        optimizer.zero_grad()
        loss = criterion(lightcurve_model(x), y_train)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            print(f"light-curve MLP {band} | epoch {epoch}/100 | loss {loss.item():.4f}")
    print(f"Training completed: light-curve MLP on {band.upper()}")

    torch.save(
        {"weights": lightcurve_model.state_dict(), "classes": classes},
        root / "models" / f"mlp_{band}.pt"
    )

    lightcurve_model.eval()
    with torch.no_grad():
        for test_band in ("g", "v"):
            x_test = torch.tensor(light_test[test_band], dtype=torch.float32)
            score("light-curve MLP", band, test_band, lightcurve_model(x_test).argmax(dim=1))


# ---- 2. catalog MLP: input = amplitude, mean magnitude, log10(period) from the catalog
for band in ("g", "v"):
    x = catalog_train[band].copy()

    # fill missing values with the training median, then standardize with training mean/std
    median = np.nan_to_num(np.nanmedian(x, axis=0))
    x = np.where(np.isnan(x), median, x)

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std == 0] = 1
    x = (x - mean) / std

    x = torch.tensor(x, dtype=torch.float32)

    catalog_model = nn.Sequential(
        nn.Linear(3, 32), nn.ReLU(),
        nn.Linear(32, 16), nn.ReLU(),
        nn.Linear(16, len(classes)),
    )

    optimizer = torch.optim.Adam(catalog_model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 101):
        optimizer.zero_grad()
        loss = criterion(catalog_model(x), y_train)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            print(f"catalog MLP {band} | epoch {epoch}/100 | loss {loss.item():.4f}")
    print(f"Training completed: catalog MLP on {band.upper()}")

    torch.save(
        {
            "weights": catalog_model.state_dict(),
            "classes": classes,
            "median": median,
            "mean": mean,
            "std": std
        },
        root / "models" / f"catalog_mlp_{band}.pt"
    )

    catalog_model.eval()
    with torch.no_grad():
        for test_band in ("g", "v"):
            # the test band is transformed with the TRAINING band's median, mean and std
            x_test = catalog_test[test_band]
            x_test = np.where(np.isnan(x_test), median, x_test)
            x_test = (x_test - mean) / std

            x_test = torch.tensor(x_test, dtype=torch.float32)
            score("catalog MLP", band, test_band, catalog_model(x_test).argmax(dim=1))

pd.DataFrame(results, columns=["model", "train", "test", "accuracy", "macro_f1"]).to_csv(
    root / "results" / "mlp_baselines.csv", index=False)
print("MLP baselines completed: results/mlp_baselines.csv")
