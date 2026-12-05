# Cross-Band Variable Star Classification with ASAS-SN Light Curves

FSU CIS 4930 Data Mining, Fall 2026. Mohammad Jeneidi, Daniel Smith, Aiden Bello, Seán May.

Does a variable-star classifier trained on ASAS-SN **V-band** light curves still work on **g-band**
light curves of the same stars (and the reverse)? And how robust is it to random Gaussian noise and
to FGSM adversarial perturbations? We compare an MLP, a 1D CNN, and the same CNN with FGSM
adversarial training. The full write-up is `project.pdf` (LaTeX source in `project.zip`).

## Quick start (one trigger)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

`run_all.py` runs every step in order and stops at the first error. Every step prints its own
progress, for example `Training completed 7/30: CNN on V, seed 1 ... | ETA 12.3 min`.

**Estimated time:** about 7 minutes with one GPU (measured: a complete run on an NVIDIA RTX 4500 Ada took
6.2 minutes; the original `cnn.py` run took 5 min 52 s on an RTX A4500), an estimated two hours on a laptop
CPU (extrapolated from a partial run).
The script uses a CUDA GPU automatically when PyTorch can see one.

**Libraries:** PyTorch, NumPy, pandas, scikit-learn, Matplotlib (versions in `requirements.txt`).
Everything else is the Python standard library.

## What `run_all.py` runs

| Step | Script | What it does | Time |
|---|---|---|---|
| 0 | `sample_asassn.py` | Only if `data/` is missing and the raw ASAS-SN downloads are present: cross-match the V and g catalogs, copy a 30% stratified sample into `data/`. Skipped normally, because the sample is included. | minutes |
| 1 | `data-split.py` | Set aside the 998 stars whose V and g labels disagree; stratified 70/15/15 train/val/test split (fixed seed). | seconds |
| 2 | `pca.py` | Correlations and PCA of 11 catalog features (exploratory). | < 1 min |
| 3 | `mlp.py` | First MLP baselines: unfolded light curve and 3 catalog features. | < 1 min |
| 4 | `cnn.py` | Main experiment: fold the light curves, train MLP vs CNN vs CNN+FGSM on each band with 5 seeds, test on both bands clean, with Gaussian noise, and under FGSM attack. | ~4 to 6 min GPU, ~2 h CPU |
| 5 | `report_figures.py` | Figure 1 of the report. | < 1 min |

Each script can also be run on its own (`python cnn.py`, etc.), in the order above.

## Outputs

- `results/cnn_summary.csv`: accuracy and macro-F1 (mean and std over 5 seeds) for every model and train -> test band
- `results/cnn_all_runs.csv`: every seed, every Gaussian-noise and FGSM level
- `results/cnn_per_class.csv`, `results/cnn_training.csv`, `results/cnn_dropped_stars.csv`, `results/mlp_baselines.csv`
- `pictures/cnn_fgsm_robustness.png`, `pictures/cnn_noise_robustness.png`, `pictures/cnn_cross_band_f1.png`, `pictures/cnn_confusion_cross_band.png`
- `pictures/report_lightcurves.png`, `pictures/cnn_lightcurve_examples.png`, `pictures/cnn_class_median_curves.png`, `pictures/pca.png`, `pictures/correlations.png`
- `data/pca_scores.csv`, `data/{train,val,test}.csv`, `data/competing_classifications.csv`
- `results_second_run/*.csv`: the same tables from the second GPU run (not written by `run_all.py`)
- `models/*.pt`: trained weights (seed 0 of each CNN-experiment model, plus the `mlp.py` baselines)

The numbers in the report come from the original GPU run (RTX A4500). A second full run of the
final code on an RTX 4500 Ada (tables in `results_second_run/`) gave mean macro-F1 within 0.027 (clean),
0.036 (FGSM) and 0.038 (noise). The FGSM ordering was the same; on clean data the MLP was ahead in the
second run, so treat the clean ranking as not settled. The `mlp.py` baselines moved by at most 0.008.

## Data

`data/` holds the 30% sample used everywhere (5,124 stars): `manifest.csv` (star, V class, g class,
light-curve paths), the matching rows of both catalogs (`vband_catalog.csv`, `gband_catalog.csv`),
and the light-curve files (`vband/`, `gband/`). The sample came from the public ASAS-SN Catalog of
Variable Stars (V band, https://asas-sn.osu.edu/variables) and the g-band Catalog X
(Christy et al. 2023, MNRAS 519, 5271).

To rebuild the sample from scratch, put the raw downloads next to the scripts with these names and
delete `data/`: `asassn_catalog_full.csv` (V catalog), `asassn_variables_x.csv` (g catalog),
`asassnvarlc_vband_complete/` (V light curves), `g_band_lcs/` (g light curves). Then run
`python run_all.py` (or `python sample_asassn.py` first).

## Method in brief

- **Input.** Each `.dat` light curve is cleaned (upper limits like `>17.4`, missing magnitudes and
  `mag_err = 99.99` points removed; at least 20 good points in BOTH bands), phase-folded on the
  catalog period, median-binned into 128 bins, and centred on the star's median magnitude, plus
  log10(period) and a has-period flag (130 inputs). Irregular `L` stars have no period, so their
  curve is binned over time. Dropped stars and reasons: `results/cnn_dropped_stars.csv`.
- **Classes.** The 12 types that appear in val and test (DCEP, DSCT, EA, EB, EW, HADS, L, M, ROT,
  RRAB, RRC, SR). Types with fewer than 7 stars stay in train only.
- **Models** (same input for all three):
  - MLP: 130 -> 128 -> 64 -> 32 -> 12, ReLU, dropout 0.2 (27,500 parameters)
  - CNN (Aiden's design): Conv1d(32, k=9) -> MaxPool(2) -> Conv1d(64, k=9) -> global average pool
    -> dense 64 (+ period inputs) -> 12 (23,884 parameters). Circular padding, because a folded
    curve wraps around.
  - CNN+FGSM: same CNN, loss = 0.5 x clean + 0.5 x adversarial, with
    `x_adv = x + eps * sign(grad_x L)` and eps = 0.05 mag (Goodfellow et al. 2015)
- **Training.** Adam (lr 1e-3, weight decay 1e-4), class-balanced cross-entropy, batch 128, up to
  500 epochs with early stopping (patience 40) on validation macro-F1 in the training band only.

## Results (test set, 595 stars, mean over 5 seeds, macro-F1 / accuracy)

| model | V -> V | V -> G | G -> G | G -> V |
|---|---|---|---|---|
| MLP | 0.908 / 0.929 | 0.834 / 0.914 | 0.860 / 0.916 | 0.863 / 0.906 |
| CNN | 0.906 / 0.941 | 0.824 / 0.928 | 0.848 / 0.910 | 0.809 / 0.877 |
| CNN+FGSM | 0.893 / 0.906 | 0.853 / 0.901 | 0.857 / 0.885 | 0.814 / 0.871 |

- On clean curves, within a band, the three models are within about one standard deviation. Going to the other band
  costs at most about 0.10 macro-F1.
- Under an FGSM attack of 0.05 mag (V -> V macro-F1): CNN+FGSM 0.70, CNN 0.48, MLP 0.32. The same
  ordering holds in all four band pairs.
- Gaussian noise: CNN+FGSM beats the plain CNN in every band pair. Against the MLP the ranking depends
  on the band (MLP ahead for V-trained models, CNN+FGSM ahead for g-trained models), and at 0.10 mag
  the gaps are within one standard deviation.
- Main cross-band error: irregular `L` stars trained on V are called `SR` in g. In the V catalog 0 of
  31 training L stars have a period; in the g catalog 24 of 31 do, so in g they are folded like
  semi-regulars. That is a catalog difference, not just noise.

## Earlier exploration (Daniel)

Catalog feature correlations (`pictures/correlations.png`): V and g magnitudes 0.98, V and g
amplitudes 0.93, BP-RP and J-K 0.91, g-band log-period and J-K 0.82.

PCA loadings of the 11 catalog features (8 components explain 98.6% of the variance):

| Feature | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v_mag | -0.189 | 0.319 | 0.514 | 0.094 | -0.211 | 0.140 | 0.066 | 0.070 |
| g_mag | -0.103 | 0.331 | 0.541 | 0.132 | -0.278 | 0.117 | 0.025 | 0.030 |
| v_amplitude | 0.119 | 0.548 | -0.133 | -0.313 | 0.153 | -0.192 | 0.070 | 0.041 |
| g_amplitude | 0.119 | 0.549 | -0.090 | -0.341 | 0.212 | -0.142 | 0.031 | -0.056 |
| v_log_period | 0.409 | -0.028 | 0.025 | -0.213 | 0.053 | 0.761 | 0.276 | -0.354 |
| g_log_period | 0.454 | -0.052 | -0.050 | -0.077 | -0.235 | 0.074 | 0.181 | 0.823 |
| v_lksl | 0.171 | -0.180 | 0.483 | -0.201 | 0.585 | 0.064 | -0.530 | 0.184 |
| g_lksl | 0.265 | -0.250 | 0.399 | -0.000 | 0.197 | -0.490 | 0.631 | -0.178 |
| bp_rp | 0.455 | 0.077 | -0.007 | 0.109 | -0.276 | -0.195 | -0.321 | -0.298 |
| j_k | 0.455 | 0.011 | 0.070 | 0.128 | -0.310 | -0.177 | -0.303 | -0.165 |
| w1_w2 | 0.197 | 0.287 | -0.127 | 0.800 | 0.446 | 0.109 | 0.079 | 0.078 |

## Borrowed code and citations

No code was copied from forums or other repositories. FGSM and adversarial training follow the
method of Goodfellow, Shlens and Szegedy, "Explaining and Harnessing Adversarial Examples", ICLR 2015
(implemented in `cnn.py`). Folding with the period as an extra input follows
Akhmetali et al. 2025 (arXiv:2508.11964) and Szklenár, Bódi and Szabó 2026 (A&A 706, A346).
All other references are in the report.
