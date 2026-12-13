"""Cosmology from the SNR survey: the demographic history of the quasar
population in the Q1 SPE catalogue.

What this does:
  1. counts EVERY rank-1 QSO candidate with an extracted spectrum in the
     archive (not a 50k-capped sample) in 0.5-wide redshift bins;
  2. converts the counts to comoving number density with the Planck18
     cosmology (the shape is area-independent; the absolute density assumes
     the full 63 deg2 Q1 footprint);
  3. renders quasar_cosmology.png: dN/dz + comoving density, the same
     history on a lookback-time axis, and the flux-limit funnel
     (H_E vs z against constant-luminosity lines from Planck18).

This is observed demography - selection-incomplete (especially z > 3), not a
luminosity function. Run:

    python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
    python examples/04_snr_survey/make_cosmology_demo.py snr_run
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astropy.cosmology import Planck18  # noqa: E402
from nisp_quasar_workbench import _tap_sync_csv  # noqa: E402

RELEASE = "q1"
AREA_DEG2 = 63.0
BIN = 0.5

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")

edges = np.arange(0.0, 9.5 + BIN, BIN)
counts = []
for lo in edges[:-1]:
    rows = _tap_sync_csv(
        f"SELECT COUNT(*) AS n FROM {RELEASE}.spectro_zcatalog_spe_qso_candidates "
        f"WHERE spe_rank=1 AND spe_z>={lo:.1f} AND spe_z<{lo + BIN:.1f}", timeout=300)
    counts.append(int(rows[0]["n"]))
counts = np.array(counts, dtype=float)
mids = 0.5 * (edges[:-1] + edges[1:])

d_vol = np.array([Planck18.comoving_volume(hi).to_value("Gpc**3")
                  - Planck18.comoving_volume(lo).to_value("Gpc**3")
                  for lo, hi in zip(edges[:-1], edges[1:])])
full_sky_deg2 = 4.0 * np.pi * (180.0 / np.pi) ** 2
d_vol_per_deg2 = d_vol / full_sky_deg2 * AREA_DEG2
rho = (counts / AREA_DEG2) / d_vol_per_deg2
lookback = np.array([Planck18.lookback_time(m).to_value("Gyr") for m in mids])

with open(run_dir / "quasar_cosmology_counts.csv", "w", newline="") as fh:
    wcsv = csv.writer(fh)
    wcsv.writerow(["z_mid", "n_candidates", "dN/dz_per_deg2", "rho_per_Gpc3_deg2",
                   "lookback_Gyr"])
    for m, n, dn, r, lb in zip(mids, counts, counts / AREA_DEG2 / BIN,
                               rho, lookback):
        wcsv.writerow([f"{m:.2f}", int(n), f"{dn:.2f}", f"{r:.4g}", f"{lb:.3f}"])

total = int(counts.sum())
nz6 = int(counts[mids >= 6.0].sum())
nz7 = int(counts[mids >= 7.0].sum())
rel = mids <= 2.5
peak = mids[rel][np.argmax(rho[rel])]
print(f"total rank-1 QSO candidates (0<z<9.5): {total}")
print(f"z>6: {nz6}   z>7: {nz7}  (these raw high-z counts are dominated by "
      "spurious single-feature redshifts: the known number of z>6 quasars in "
      "Q1 is a handful)")
print(f"comoving density in the reliable range (z<2.5) peaks at z = {peak:.2f} "
      f"(lookback {Planck18.lookback_time(peak).to_value('Gyr'):.1f} Gyr)")

fig = plt.figure(figsize=(13.5, 15.0))
gs = fig.add_gridspec(3, 1, height_ratios=[1.2, 1.0, 1.0], hspace=0.35)

axA = fig.add_subplot(gs[0])
axA.bar(mids, counts, width=0.46, color="#4878b0", alpha=0.75,
        label="rank-1 QSO candidates with extracted spectra (full catalogue)")
axA.set_ylabel("N per 0.5 z bin")
axA.set_xlabel("redshift z")
axA2 = axA.twinx()
axA2.plot(mids, rho, color="#d9772a", lw=2.2, marker="o", ms=4,
          label="comoving number density (Planck18)")
axA2.set_yscale("log")
axA2.set_ylabel(r"$\rho(z)$ [deg$^{-2}$ Gpc$^{-3}$]", color="#8a4a1e")
axA.set_xlim(0, 9.5)
axA.axvspan(2.5, 9.5, color="#b0563c", alpha=0.07)
axA.text(6.0, axA.get_ylim()[1] * 0.72,
         "single-feature alias regime:\nmost z>2.5 counts are spurious\n"
         "(the SPE paper's own warning;\nthe real z>6 quasar count in Q1\n"
         "is a handful, not 545k)",
         ha="center", fontsize=8, color="#7a3a26")
axA.set_title(f"Euclid Q1: {total:,} quasar candidates \u2014 when did the "
              "universe light up its black holes?", fontsize=12,
              fontweight="bold")
h1, l1 = axA.get_legend_handles_labels()
h2, l2 = axA2.get_legend_handles_labels()
axA.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
axA.grid(alpha=0.2)
axA.text(0.02, 0.96,
         "selection-weighted demography, not a luminosity function:\n"
         "H_E<22.5 extraction cut + template classification;\n"
         "z>3 completeness falls steeply; the H\u03b1 window (0.9<z<1.8)\n"
         "is the SPE 'target redshift range for cosmology'\n"
         "(arXiv 2503.15308)",
         transform=axA.transAxes, fontsize=7.5, va="top",
         bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

axB = fig.add_subplot(gs[1])
axB.plot(lookback, rho, color="#d9772a", lw=2.2, marker="o", ms=4)
axB.axvspan(Planck18.lookback_time(2.5).to_value("Gyr"), lookback.max(),
            color="#b0563c", alpha=0.07)
axB.fill_between([Planck18.lookback_time(6.0).to_value("Gyr"),
                  lookback.max()], 1e-3, 1e9, color="#7a5fb5", alpha=0.10)
axB.text(Planck18.lookback_time(6.0).to_value("Gyr") + 0.35, axB.get_ylim()[1] * 0.6,
         "epoch of reionization\n(z>6; Euclid sees its bright tip)",
         fontsize=8, color="#4a3380")
axB.set_xscale("linear")
axB.set_yscale("log")
axB.set_xlim(lookback.max() + 0.2, 0)
axB.set_xlabel("lookback time [Gyr] (Planck18) \u2014 reading right to left: "
               "cosmic time forward")
axB.set_ylabel(r"$\rho(z)$ [deg$^{-2}$ Gpc$^{-3}$]")
axB.set_title("The lit-up SMBH history: comoving quasar-candidate density "
              "against cosmic time", fontsize=11)
axB.grid(alpha=0.2)

axC = fig.add_subplot(gs[2])
pts_h, pts_z, pts_s = [], [], []
for name, fname in [("subsample", "snr_survey_objects.csv"),
                    ("extremes", "bright_faint_extremes.csv")]:
    p = run_dir / fname
    if not p.exists():
        continue
    for r in csv.DictReader(open(p)):
        try:
            h = float(r["h_e_ab"])
        except (ValueError, TypeError):
            continue
        if np.isfinite(h) and h != "":
            z = float(r["spe_z"]) if "spe_z" in r else float(r["z"])
            pts_h.append(h)
            pts_z.append(z)
            pts_s.append(name)
for name, color, marker in [("subsample", "#4878b0", "o"), ("extremes", "#d9772a", "D")]:
    xs = [z for z, s in zip(pts_z, pts_s) if s == name]
    ys = [h for h, s in zip(pts_h, pts_s) if s == name]
    axC.scatter(xs, ys, s=26 if name == "subsample" else 40, color=color,
                marker=marker, alpha=0.8, edgecolors="k", linewidths=0.3,
                label=f"re-measured objects: {name}")
zz = np.linspace(0.05, 9.5, 100)
for MH, color, ls in [(-26.5, "#2e8b57", "--"), (-28.5, "#7a5fb5", ":")]:
    dm = Planck18.distmod(zz).value
    h_ab = MH + dm
    axC.plot(zz, h_ab, color=color, ls=ls, lw=1.6,
             label=f"constant luminosity M_H = {MH} (Planck18)")
axC.set_ylim(25, 9.5)
axC.set_xlim(0, 9.5)
axC.set_xlabel("redshift z")
axC.set_ylabel("H_E (AB)")
axC.set_title("Why quasar candles need standardization: the flux-limit funnel "
              "(H_E<22.5 cut at all z)", fontsize=11)
axC.legend(fontsize=7.5, loc="lower left")
axC.grid(alpha=0.2)
axC.text(0.985, 0.05,
         "quasars become standard candles only via the non-linear\n"
         "X-ray\u2013UV relation (Risaliti & Lusso 2019) or Mg II (Bisogni+ 2018);\n"
         "the reported >1.5-z Hubble-diagram tension is what DR2-scale\n"
         "quasar samples will test (see arXiv 2504.02040 for the caveats)",
         transform=axC.transAxes, fontsize=7.5, ha="right", va="bottom",
         bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

fig.suptitle("Cosmology with the Q1 quasar candidate catalogue "
             "(absolute densities assume the full 63 deg2 Q1 footprint)",
             fontsize=12.5, fontweight="bold", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(run_dir / "quasar_cosmology.png", dpi=150)
print(f"written: {run_dir / 'quasar_cosmology.png'}")
