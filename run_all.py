"""
ONE TRIGGER for the whole project:  python run_all.py

Runs every step in order and stops at the first error:
  1. sample_asassn.py  only if data/ is missing AND the raw ASAS-SN downloads are present
                       (data/ ships with the submission, so this step is normally skipped)
  2. data-split.py     train / val / test split                         (seconds)
  3. pca.py            catalog-feature correlations and PCA figures     (< 1 min)
  4. mlp.py            first MLP baselines (unfolded curves, catalog)   (< 1 min)
  5. cnn.py            main experiment: MLP vs CNN vs CNN+FGSM, V <-> g,
                       clean / Gaussian noise / FGSM attack, 5 seeds    (~4-6 min GPU, ~2 h CPU)
  6. report_figures.py the 4-class light-curve figure used in the report (< 1 min)

Estimated total time: about 7 minutes on a GPU, roughly 2 hours on a laptop CPU.
Each step prints its own progress ("Training completed 7/30 ... ETA 12.3 min", etc.).
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ("asassn_catalog_full.csv", "asassn_variables_x.csv", "asassnvarlc_vband_complete", "g_band_lcs")
STEPS = [
    ("data-split.py", "train / val / test split", 0.1),
    ("pca.py", "catalog features: correlations + PCA", 0.5),
    ("mlp.py", "MLP baselines (unfolded curves, catalog features)", 0.5),
    ("cnn.py", "MLP vs CNN vs CNN+FGSM, cross-band and robustness", 110),
    ("report_figures.py", "light-curve figure for the report", 0.5),
]


def run(script, what):
    print(f"\n{'=' * 70}\n>>> {script}: {what}\n{'=' * 70}", flush=True)
    start = time.time()
    # same Python interpreter as this script; output streams live to the console
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\n!!! {script} failed (exit code {result.returncode}); stopping.")
    print(f">>> {script} completed in {time.time() - start:.0f} s", flush=True)


def main():
    start = time.time()
    if not (ROOT / "data" / "manifest.csv").exists():
        if all((ROOT / name).exists() for name in RAW):
            run("sample_asassn.py", "pair V and g catalogs, copy a 30% stratified sample into data/")
        else:
            sys.exit("data/ is missing and the raw ASAS-SN downloads are not here. See README.md, section 'Data'.")
    else:
        print("data/ found: skipping sample_asassn.py (the 30% sample is already included).")

    print("Estimated time: about 7 min on a GPU, roughly 2 h on a laptop CPU.", flush=True)
    for k, (script, what, _) in enumerate(STEPS, 1):
        run(script, f"step {k}/{len(STEPS)}, {what}")
    print(f"\nAll steps completed in {(time.time() - start) / 60:.1f} min.")
    print("Tables: results/*.csv   Figures: pictures/*.png   Models: models/*.pt")


if __name__ == "__main__":
    main()
