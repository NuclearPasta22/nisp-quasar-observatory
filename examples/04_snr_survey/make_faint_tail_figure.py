"""Inspect the faintest detected continua from the SNR survey separately.

Builds faint_tail_inspection.png: a zoom of the 10^-2 S/N decade of the
sensitivity ladder, plus the raw (boxcar-smoothed) spectra of every object
in that decade, with the expected defining line marked.

Run after the survey (which downloads the spectra into
euclid_q1_snr_survey/ and writes the two CSVs):

    python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
    python examples/04_snr_survey/make_faint_tail_figure.py snr_run
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nisp_quasar_workbench import read_euclid_spectrum  # noqa: E402

SHORT_LAM = {"H\u03b1": 0.6563, "H\u03b2": 0.4861, "Mg II": 0.2799, "[O III]": 0.5007,
             "[O II]": 0.3727, "C III]": 0.1909, "C IV": 0.1549, "[Ne V]": 0.3426,
             "Ly\u03b1": 0.1216}

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
spec_dir = run_dir / "euclid_q1_snr_survey"
rows = list(csv.DictReader(open(run_dir / "snr_survey_objects.csv")))
fin = [r for r in rows if r["pipeline_median_bin_snr"] not in ("", "nan")
       and np.isfinite(float(r["pipeline_median_bin_snr"]))]
sel = sorted([r for r in fin if 1e-3 <= float(r["pipeline_median_bin_snr"]) < 0.1],
             key=lambda r: float(r["pipeline_median_bin_snr"]))
if not sel:
    sys.exit("no objects in the 10^-2 S/N decade; run a larger survey")

fig = plt.figure(figsize=(13.0, 13.5))
gs = fig.add_gridspec(len(sel) + 1, 1, height_ratios=[1.4] + [1.0] * len(sel))
axz = fig.add_subplot(gs[0])
axz.scatter([float(r["h_e_ab"]) for r in fin],
            [float(r["pipeline_median_bin_snr"]) for r in fin],
            s=22, color="#c8c8c8", edgecolors="k", linewidths=0.3, alpha=0.6,
            label="other detections")
axz.set_yscale("log")
axz.set_xlim(21.0, 23.2)
axz.set_ylim(3e-3, 3)
axz.axhspan(1e-3, 0.1, color="#d9772a", alpha=0.12)
grid = np.linspace(21, 23.2, 50)
axz.plot(grid, 3.5 * 10 ** (-0.4 * (grid - 19.5)), color="#b0563c", lw=1.4,
         label="Wide 3.5\u03c3 disk-galaxy limit (Gabarra+ 2023)")
axz.set_xlabel("H_E (AB)")
axz.set_ylabel("workbench continuum S/N per bin")
axz.set_title("The 10$^{-2}$-decade population of panel C (H\u224822) \u2014 "
              "the faintest detected continua", fontsize=11, fontweight="bold")
axz.grid(alpha=0.2)
axz.legend(fontsize=8, loc="lower left")

for i, r in enumerate(sel):
    oid = int(r["object_id"])
    z = float(r["z"])
    snr = float(r["pipeline_median_bin_snr"])
    ax = fig.add_subplot(gs[i + 1])
    spec = read_euclid_spectrum(str(spec_dir / f"{oid}_SPECTRA_RGS.fits"), oid, None, 1.0)
    g = spec.good
    x = spec.wavelength[g] / 1e4
    y = spec.flux[g] / 1e-16
    e = spec.error[g] / 1e-16
    ax.fill_between(x, y - e, y + e, alpha=0.25, linewidth=0, color="#9db8d9",
                    label="1\u03c3 error band")
    ax.plot(x, y, lw=0.7, color="#123a6b", label="binned flux")
    k = 20
    ys = np.convolve(y, np.ones(k) / k, mode="same")
    es = np.convolve(e, np.ones(k) / k, mode="same")
    ax.plot(x, ys, lw=1.7, color="#d9772a", label=f"{k}-bin boxcar")
    snr_s = float(np.median(np.abs(ys)) / np.median(es))
    lam = SHORT_LAM.get(r["primary_line"])
    tag = "no defining line in RGS"
    if lam:
        obs = lam * (1 + z)
        if 1.19 <= obs <= 1.91:
            ax.axvline(obs, color="#2e8b57", ls="--", lw=1.3)
            ax.text(obs, 0.92, r["primary_line"], fontsize=8, color="#1f5c3d",
                    ha="right", rotation=90, va="top",
                    transform=ax.get_xaxis_transform())
            tag = f"{r['primary_line']} at {obs:.2f} \u03bcm"
        else:
            tag = f"{r['primary_line']} falls outside the RGS window"
    ax.set_ylabel(r"$f_\lambda$ [$10^{-16}$]")
    ax.set_xlim(1.19, 1.91)
    ax.text(0.015, 0.93,
            f"z={z:.2f}  H={float(r['h_e_ab']):.2f}  wb S/N={snr:.3f}  "
            f"ESA={float(r['spe_cont_snr']):.1f}  bins={r['n_good_bins']}  "
            f"boxcar20 S/N={snr_s:.2f}",
            transform=ax.transAxes, fontsize=7.5, va="top",
            bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
    ax.set_title(tag, fontsize=8, loc="right", color="#555555")
    if i == 0:
        ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.2)

fig.suptitle("Euclid Q1 faint tail: what is actually inside the lowest-S/N "
             "'detected' spectra?", fontsize=12, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(run_dir / "faint_tail_inspection.png", dpi=150)
print(f"written: {run_dir / 'faint_tail_inspection.png'}")
