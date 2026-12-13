"""Compare the confirmed brightest and faintest quasars in the SPE sample.

For every redshift bin this script:
  1. pools the highest-catalogue-S/N quasars, bulk-fetches their MER H_E
     photometry, and keeps the 3 photometrically brightest per bin;
  2. keeps the 3 lowest-S/N (positive, non-placeholder) quasars per bin;
  3. downloads and re-measures all of their spectra with the workbench;
  4. renders bright_faint_comparison.png: the two tails against H_E and z,
     plus raw spectra of both tails at low/mid/high redshift.

Run (network access to eas.esac.esa.int required):

    python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
    python examples/04_snr_survey/make_bright_faint_comparison.py snr_run
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nisp_quasar_workbench import (  # noqa: E402
    SNR_SURVEY_Z_BINS,
    _snr_survey_measure,
    _tap_sync_csv,
    fetch_dr1_spectra,
)

RELEASE = "q1"
SHORT_LAM = {"H\u03b1": 0.6563, "H\u03b2": 0.4861, "Mg II": 0.2799, "[O III]": 0.5007,
             "[O II]": 0.3727, "C III]": 0.1909, "C IV": 0.1549, "[Ne V]": 0.3426,
             "Ly\u03b1": 0.1216}


def h_mags_bulk(obj_ids: list[int]) -> dict[int, float]:
    out: dict[int, float] = {}
    chunk = 80
    for i in range(0, len(obj_ids), chunk):
        ids = ",".join(str(int(v)) for v in obj_ids[i:i + chunk])
        rows = _tap_sync_csv(
            f"SELECT object_id, flux_h_templfit FROM {RELEASE}.mer_catalogue "
            f"WHERE object_id IN ({ids}) AND flux_h_templfit > 0")
        for r in rows:
            try:
                f = float(r["flux_h_templfit"])
            except (ValueError, TypeError):
                continue
            if f > 0:
                out[int(r["object_id"])] = 23.9 - 2.5 * math.log10(f)
    return out


run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
spec_dir = run_dir / "euclid_q1_snr_survey_extremes"

bright, faint = [], []
for lo, hi in SNR_SURVEY_Z_BINS:
    pool = _tap_sync_csv(
        f"SELECT TOP 400 q.object_id, q.spe_z, q.spe_cont_snr "
        f"FROM {RELEASE}.spectro_zcatalog_spe_qso_candidates AS q "
        f"INNER JOIN {RELEASE}.spectra_source AS s ON q.object_id = s.source_id "
        f"WHERE q.spe_rank=1 AND q.spe_z>={lo} AND q.spe_z<{hi} "
        f"AND q.spe_cont_snr IS NOT NULL ORDER BY q.spe_cont_snr DESC", timeout=300)
    mags = h_mags_bulk([int(r["object_id"]) for r in pool])
    cand = sorted([r for r in pool if int(r["object_id"]) in mags],
                  key=lambda r: mags[int(r["object_id"])])
    for r in cand[:3]:
        r["h_e_ab"] = mags[int(r["object_id"])]
        r["tail"] = "bright"
    bright.extend(cand[:3])
    low = _tap_sync_csv(
        f"SELECT TOP 3 q.object_id, q.spe_z, q.spe_cont_snr "
        f"FROM {RELEASE}.spectro_zcatalog_spe_qso_candidates AS q "
        f"INNER JOIN {RELEASE}.spectra_source AS s ON q.object_id = s.source_id "
        f"WHERE q.spe_rank=1 AND q.spe_z>={lo} AND q.spe_z<{hi} "
        f"AND q.spe_cont_snr>0.05 ORDER BY q.spe_cont_snr ASC", timeout=300)
    for r in low:
        r["tail"] = "faint"
    faint.extend(low)
    print(f"  bin {lo}-{hi}: bright H_AB="
          f"{[round(mags[int(r['object_id'])], 2) for r in cand[:3]]} "
          f"(ESA S/N {[round(float(r['spe_cont_snr']), 1) for r in cand[:3]]}), "
          f"faint ESA S/N {[round(float(r['spe_cont_snr']), 2) for r in low]}")

extremes = bright + faint
mags_extra = h_mags_bulk([int(r["object_id"]) for r in extremes if "h_e_ab" not in r])
for r in extremes:
    if "h_e_ab" not in r and int(r["object_id"]) in mags_extra:
        r["h_e_ab"] = mags_extra[int(r["object_id"])]
ids = [int(r["object_id"]) for r in extremes]
print(f"downloading {len(ids)} extreme-tail spectra...")
paths = fetch_dr1_spectra(ids, spec_dir, release=RELEASE)
measured = {m["object_id"]: m for m in _snr_survey_measure(paths)}
rows = []
for r in extremes:
    oid = int(r["object_id"])
    m = measured.get(oid, {})
    from nisp_quasar_workbench import _primary_spe_line
    rows.append({"tail": r["tail"], "object_id": oid, "spe_z": float(r["spe_z"]),
                 "primary_line": _primary_spe_line(float(r["spe_z"])),
                 "spe_cont_snr": float(r["spe_cont_snr"]),
                 "h_e_ab": r.get("h_e_ab", ""),
                 "grism": m.get("grism", ""), "n_good_bins": m.get("n_good_bins", ""),
                 "pipeline_median_bin_snr": m.get("pipeline_median_bin_snr", ""),
                 "continuum_detected": m.get("continuum_detected", "")})
with open(run_dir / "bright_faint_extremes.csv", "w", newline="") as fh:
    wcsv = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    wcsv.writeheader()
    wcsv.writerows(rows)

fig = plt.figure(figsize=(13.5, 16.5))
gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 1.0, 1.15, 1.15, 1.15],
                      hspace=0.45, wspace=0.22)
axA = fig.add_subplot(gs[0, 0])
axB = fig.add_subplot(gs[0, 1])
def wb(r):
    v = r["pipeline_median_bin_snr"]
    return float(v) if v not in ("", "nan") and np.isfinite(float(v)) else float("nan")


for tail, color, marker, label in [("bright", "#1f5c8b", "^", "brightest per bin (MER H_E)"),
                                   ("faint", "#b03030", "v", "faintest per bin (ESA S/N)")]:
    t = [r for r in rows if r["tail"] == tail]
    ptsA = [(float(r["h_e_ab"]), wb(r)) for r in t
            if r["h_e_ab"] != "" and np.isfinite(wb(r))]
    axA.scatter([p[0] for p in ptsA], [p[1] for p in ptsA], marker=marker, s=55,
                color=color, edgecolors="k", linewidths=0.4, zorder=5, label=label)
    axB.scatter([r["spe_z"] for r in t], [float(r["spe_cont_snr"]) for r in t],
                marker=marker, s=55, color=color, edgecolors="k",
                linewidths=0.4, zorder=5, label=label)
    axB.set_ylabel("ESA SPE continuum S/N")
pop_csv = run_dir / "snr_survey_objects.csv"
if pop_csv.exists():
    sub = list(csv.DictReader(open(pop_csv)))
    pts = [(float(r["h_e_ab"]), float(r["pipeline_median_bin_snr"]))
           for r in sub if r["pipeline_median_bin_snr"] not in ("", "nan")
           and r["h_e_ab"] not in ("", "nan")
           and np.isfinite(float(r["pipeline_median_bin_snr"]))]
    axA.scatter([p[0] for p in pts], [p[1] for p in pts], s=14, color="0.75",
                edgecolors="none", alpha=0.7, label="random subsample (n=35)")
axA.set_yscale("log")
axA.set_xlabel("H_E (AB)")
axA.set_ylabel("workbench continuum S/N per bin")
axA.set_title("The two tails against MER photometry\n"
              "(workbench S/N saturates at 20: 5% systematic floor)", fontsize=10.5)
axA.grid(alpha=0.2)
axA.legend(fontsize=7, loc="lower left")
axB.set_yscale("log")
axB.set_xlabel("redshift z")
axB.set_title("The two tails across redshift (ESA S/N)", fontsize=10.5)
axB.grid(alpha=0.2)
axB.legend(fontsize=7, loc="lower left")

for col, (tail, color) in enumerate([("bright", "#1f5c8b"), ("faint", "#b03030")]):
    t = [r for r in rows if r["tail"] == tail]
    picks = []
    for zlo, zhi in [(0.0, 1.8), (1.8, 5.0), (5.0, 9.5)]:
        cand = [r for r in t if zlo <= r["spe_z"] < zhi]
        if cand:
            picks.append(sorted(cand, key=lambda r: -float(r["spe_cont_snr"]))[0])
    for k, r in enumerate(picks):
        ax = fig.add_subplot(gs[2 + k, col])
        oid = int(r["object_id"])
        z = r["spe_z"]
        snr = (float(r["pipeline_median_bin_snr"])
               if r["pipeline_median_bin_snr"] not in ("", "nan") else float("nan"))
        ax.set_title(f"{tail} tail  \u2014  z = {z:.2f}", fontsize=10,
                     color=color, fontweight="bold")
        path = spec_dir / f"{oid}_SPECTRA_RGS.fits"
        if not path.exists():
            continue
        from nisp_quasar_workbench import read_euclid_spectrum
        spec = read_euclid_spectrum(str(path), oid, None, 1.0)
        g = spec.good
        x = spec.wavelength[g] / 1e4
        y = spec.flux[g] / 1e-16
        e = spec.error[g] / 1e-16
        ax.fill_between(x, y - e, y + e, alpha=0.25, linewidth=0, color="#9db8d9",
                        label="1\u03c3 error band")
        ax.plot(x, y, lw=0.7, color="#123a6b", label="binned flux")
        ys = np.convolve(y, np.ones(20) / 20, mode="same")
        ax.plot(x, ys, lw=1.6, color="#d9772a", label="20-bin boxcar")
        lam = SHORT_LAM.get(r.get("primary_line", ""))
        if lam:
            obs = lam * (1 + z)
            if 1.19 <= obs <= 1.91:
                ax.axvline(obs, color="#2e8b57", ls="--", lw=1.3)
                ax.text(obs, 0.94, "expected line", fontsize=7.5, color="#1f5c3d",
                        ha="right", rotation=90, va="top",
                        transform=ax.get_xaxis_transform())
        mag = f"H={float(r['h_e_ab']):.2f}  " if r["h_e_ab"] != "" else ""
        ax.text(0.015, 0.94,
                f"{mag}ESA S/N={r['spe_cont_snr']:.1f}  "
                f"wb S/N={snr:.3f}  bins={r['n_good_bins']}",
                transform=ax.transAxes, fontsize=7.5, va="top",
                bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.85))
        if col == 0 and k == 0:
            ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim(1.19, 1.91)
        ax.set_ylabel(r"$f_\lambda$ [$10^{-16}$]")
        ax.grid(alpha=0.2)

fig.suptitle("Euclid Q1 quasar extremes: confirmed brightest vs confirmed faintest "
             "(re-measured with the workbench)", fontsize=12.5, fontweight="bold",
             y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(run_dir / "bright_faint_comparison.png", dpi=150)
print(f"written: {run_dir / 'bright_faint_comparison.png'}")
