"""Observed quasar-candidate demographics for Euclid Q1.

This example intentionally does NOT claim to measure a completeness-corrected
quasar luminosity function or the intrinsic cosmic SMBH abundance. It plots
rank-1 Q1 SPE quasar candidates returned by the public catalogue query. A
nominal survey area is an explicit assumption because this script does not
apply a per-tile mask or redshift-dependent selection function.

Run after the NISP S/N survey (the latter supplies the optional H_E/z sample):

    python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
    python examples/04_snr_survey/make_cosmology_demo.py snr_run --area-deg2 63.0

Methods and references:
- Planck18 flat-LambdaCDM distances and volumes: Astropy Planck18 cosmology.
- Exact central 68.27% Poisson intervals: Garwood (1936), Ann. Math. Stat. 7,
  1-15, doi:10.1214/aoms/1177732379 (implemented through chi-square quantiles).
- Candidate selection: Euclid Q1 SPE quasar-candidate table, spe_rank=1.
The area-normalised density is an observed candidate density, not a true
completeness-corrected QSO density.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astropy.cosmology import Planck18  # noqa: E402
from nisp_quasar_workbench import _tap_sync_csv  # noqa: E402

DEFAULT_RELEASE = "q1"
DEFAULT_AREA_DEG2 = 63.0
FULL_SKY_DEG2 = 4.0 * np.pi * (180.0 / np.pi) ** 2
DEFAULT_BIN_WIDTH = 0.5
POISSON_COVERAGE = 0.682689492


def poisson_interval(counts: np.ndarray, coverage: float = POISSON_COVERAGE):
    """Garwood central interval for integer Poisson counts."""
    n = np.asarray(counts, dtype=float)
    alpha = 1.0 - coverage
    lower = np.zeros_like(n)
    positive = n > 0
    lower[positive] = 0.5 * chi2.ppf(alpha / 2.0, 2.0 * n[positive])
    upper = 0.5 * chi2.ppf(1.0 - alpha / 2.0, 2.0 * (n + 1.0))
    return lower, upper


def comoving_shell_volumes(edges: np.ndarray, area_deg2: float,
                            cosmology=Planck18) -> np.ndarray:
    """Return shell comoving volumes for an assumed survey area.

    Astropy cosmology.comoving_volume is the full-sky enclosed volume. The
    area fraction is applied exactly once.
    """
    if not (0.0 < float(area_deg2) <= FULL_SKY_DEG2):
        raise ValueError("area_deg2 must be positive and no larger than the full sky")
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("redshift edges must be a strictly increasing 1-D array")
    shell_full_sky = np.array([
        cosmology.comoving_volume(hi).to_value("Gpc**3")
        - cosmology.comoving_volume(lo).to_value("Gpc**3")
        for lo, hi in zip(edges[:-1], edges[1:])
    ])
    return shell_full_sky * (float(area_deg2) / FULL_SKY_DEG2)


def read_h_e_sample(run_dir: Path):
    points = []
    for filename in ("snr_survey_objects.csv", "bright_faint_extremes.csv"):
        path = run_dir / filename
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                try:
                    h = float(row.get("h_e_ab", "nan"))
                    z = float(row.get("spe_z", row.get("z", "nan")))
                except (TypeError, ValueError):
                    continue
                if np.isfinite(h) and np.isfinite(z):
                    points.append((z, h, filename))
    return points


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", default=".",
                        help="Output directory from the NISP S/N survey")
    parser.add_argument("--release", choices=("q1",), default=DEFAULT_RELEASE,
                        help="The underlying cosmology example uses the Q1 SPE candidate table")
    parser.add_argument("--area-deg2", type=float, default=DEFAULT_AREA_DEG2,
                        help=("Nominal effective area used for volume normalisation in deg^2. "
                              "Default 63.0 is a historical project assumption, not a tile mask."))
    parser.add_argument("--bin-width", type=float, default=DEFAULT_BIN_WIDTH,
                        help="Redshift-bin width (default 0.5)")
    parser.add_argument("--z-max", type=float, default=9.5,
                        help="Upper redshift boundary (default 9.5)")
    args = parser.parse_args(argv)

    if not (0.0 < args.area_deg2 <= FULL_SKY_DEG2):
        parser.error("--area-deg2 must be positive and no larger than the full sky")
    if args.bin_width <= 0 or args.z_max <= 0:
        parser.error("--bin-width and --z-max must be positive")

    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    release = args.release
    edges = np.arange(0.0, args.z_max + args.bin_width * 0.5, args.bin_width)
    if edges[-1] < args.z_max:
        edges = np.append(edges, args.z_max)
    else:
        edges[-1] = args.z_max
    counts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        adql = (
            f"SELECT COUNT(*) AS n FROM {release}.spectro_zcatalog_spe_qso_candidates "
            f"WHERE spe_rank=1 AND spe_z>={lo:.6f} AND spe_z<{hi:.6f}"
        )
        rows = _tap_sync_csv(adql, timeout=300)
        if not rows:
            raise RuntimeError(f"Euclid TAP count query returned no result for {lo:g} <= z < {hi:g}")
        counts.append(int(rows[0]["n"]))
    counts = np.asarray(counts, dtype=int)
    mids = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]

    # Astropy comoving_volume is the full-sky volume inside z. Convert each
    # shell to the selected solid angle ONCE; do not divide counts by area again.
    shell_volume_gpc3 = comoving_shell_volumes(edges, args.area_deg2)
    sky_fraction = args.area_deg2 / FULL_SKY_DEG2
    density = np.divide(
        counts, shell_volume_gpc3,
        out=np.full_like(shell_volume_gpc3, np.nan, dtype=float),
        where=shell_volume_gpc3 > 0,
    )
    count_lo, count_hi = poisson_interval(counts)
    density_lo = np.divide(count_lo, shell_volume_gpc3,
                           out=np.zeros_like(density), where=shell_volume_gpc3 > 0)
    density_hi = np.divide(count_hi, shell_volume_gpc3,
                           out=np.full_like(density, np.nan), where=shell_volume_gpc3 > 0)
    dndz_deg2 = counts / (widths * args.area_deg2)
    dndz_lo = count_lo / (widths * args.area_deg2)
    dndz_hi = count_hi / (widths * args.area_deg2)
    lookback = Planck18.lookback_time(mids).to_value("Gyr")

    count_csv = run_dir / "quasar_cosmology_counts.csv"
    columns = [
        "z_lo", "z_hi", "z_mid", "n_candidates", "poisson68_lo", "poisson68_hi",
        "dN_dz_per_deg2", "dN_dz_poisson68_lo", "dN_dz_poisson68_hi",
        "comoving_shell_volume_Gpc3_assumed", "candidate_density_Gpc3",
        "candidate_density_poisson68_lo", "candidate_density_poisson68_hi",
        "lookback_Gyr",
    ]
    with count_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for i in range(len(mids)):
            writer.writerow({
                "z_lo": f"{edges[i]:.5f}", "z_hi": f"{edges[i + 1]:.5f}",
                "z_mid": f"{mids[i]:.5f}", "n_candidates": int(counts[i]),
                "poisson68_lo": f"{count_lo[i]:.6g}", "poisson68_hi": f"{count_hi[i]:.6g}",
                "dN_dz_per_deg2": f"{dndz_deg2[i]:.8g}",
                "dN_dz_poisson68_lo": f"{dndz_lo[i]:.8g}",
                "dN_dz_poisson68_hi": f"{dndz_hi[i]:.8g}",
                "comoving_shell_volume_Gpc3_assumed": f"{shell_volume_gpc3[i]:.9g}",
                "candidate_density_Gpc3": f"{density[i]:.9g}",
                "candidate_density_poisson68_lo": f"{density_lo[i]:.9g}",
                "candidate_density_poisson68_hi": f"{density_hi[i]:.9g}",
                "lookback_Gyr": f"{lookback[i]:.6g}",
            })

    assumptions = {
        "release": release,
        "catalogue_table": f"{release}.spectro_zcatalog_spe_qso_candidates",
        "selection": "spe_rank=1; redshift bins applied to spe_z",
        "n_object_definition": "Catalogue rows returned by the public TAP query; not a spectroscopically validated complete QSO sample.",
        "area_deg2": float(args.area_deg2),
        "area_status": "User-adjustable nominal area. No per-tile footprint, depth, seeing, masking or completeness map is applied.",
        "sky_fraction": float(sky_fraction),
        "cosmology": "Astropy Planck18",
        "volume_method": "Difference of full-sky comoving volumes from Planck18, multiplied once by area/full_sky_area.",
        "uncertainty": "Central 68.27% Garwood Poisson intervals on raw counts; does not include cosmic variance, redshift errors, selection uncertainty, or area uncertainty.",
        "interpretation": "Observed selection-incomplete quasar-candidate demographics. Not a luminosity function and not an intrinsic cosmic SMBH number density.",
        "limitations": [
            "No redshift-dependent spectroscopic completeness correction.",
            "No survey mask or effective-area map is applied; area normalisation is conditional on the supplied nominal area.",
            "Candidate redshifts and SPE ranking can include aliases and contaminants; inspect the release documentation and spectra before interpreting high-z bins.",
            "Poisson intervals do not include cosmic variance or systematic uncertainties.",
        ],
        "method_references": [
            {
                "citation": "Garwood, F. (1936), Fiducial limits for the Poisson distribution, Annals of Mathematical Statistics, 7, 1-15.",
                "doi": "10.1214/aoms/1177732379",
                "method_used": "Exact central confidence limits for Poisson counts, transformed to surface density and volume density by the same area/volume factors."
            },
            {
                "citation": "Planck Collaboration (2020), Planck 2018 results. VI. Cosmological parameters, A&A, 641, A6.",
                "doi": "10.1051/0004-6361/201833910",
                "method_used": "Planck18 background cosmology used by Astropy to calculate comoving shell volumes and lookback times."
            },
            {
                "citation": "Euclid Collaboration (2025), Euclid Quick Data Release (Q1). Spectroscopic catalogue/data release papers.",
                "url": "https://www.cosmos.esa.int/web/euclid/q1-data-release",
                "method_used": "The Q1 SPE candidate table and rank field are used as catalogue selection inputs; no completeness calibration is imported here."
            },
        ],
    }
    (run_dir / "quasar_cosmology_assumptions.json").write_text(
        json.dumps(assumptions, indent=2), encoding="utf-8"
    )

    points = read_h_e_sample(run_dir)
    total = int(counts.sum())
    print(f"Q1 rank-1 SPE quasar-candidate rows in queried bins: {total:,}")
    print(f"Nominal area used for normalisation: {args.area_deg2:.3f} deg^2 "
          f"(f_sky={sky_fraction:.6g}; no per-tile mask)")
    print("Interpretation: observed, selection-incomplete candidate demographics; "
          "not a completeness-corrected luminosity function.")
    print(f"Written: {count_csv.name} and quasar_cosmology_assumptions.json")

    fig, axes = plt.subplots(3, 1, figsize=(13.2, 14.2), constrained_layout=True)
    ax = axes[0]
    ax.bar(mids, counts, width=0.88 * widths, color="#4878b0", alpha=0.70,
           edgecolor="white", linewidth=0.5, label="rank-1 Q1 SPE candidate rows")
    ax.errorbar(mids, counts, yerr=np.vstack([counts - count_lo, count_hi - counts]),
                fmt="none", ecolor="#173b61", elinewidth=1.1, capsize=2.2,
                label="68.27% exact Poisson interval")
    ax.set_ylabel(f"N per {args.bin_width:g} redshift bin")
    ax.set_xlabel(r"Spectroscopic catalogue redshift $z_{\rm SPE}$")
    ax.set_title("(a) Observed Q1 candidate redshift distribution", loc="left")
    ax.grid(alpha=0.20, axis="y")
    ax.legend(frameon=False, fontsize=8)
    ax.text(
        0.985, 0.96,
        f"Selection: spe_rank=1\nNominal area used below: {args.area_deg2:g} deg$^2$\n"
        "No completeness or footprint mask applied",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round", fc="white", ec="0.75", alpha=0.9),
    )

    ax = axes[1]
    positive = counts > 0
    if positive.any():
        ax.errorbar(
            lookback[positive], density[positive],
            yerr=np.vstack([density[positive] - density_lo[positive],
                            density_hi[positive] - density[positive]]),
            fmt="o", ms=4.5, color="#c46d28", ecolor="#8c4b1b",
            capsize=2.2, lw=1.0, label="observed candidate density (Planck18 volume)",
        )
    zero = ~positive
    if zero.any():
        ax.scatter(lookback[zero], density_hi[zero], marker="v", color="#c46d28",
                   s=24, label="68.27% upper limit for zero-count bin")
    ax.set_yscale("log")
    ax.set_xlabel("Lookback time [Gyr] (Planck18; increases to the right)")
    ax.set_ylabel(r"Candidate rows / comoving volume [Gpc$^{-3}$]")
    ax.set_title("(b) Area-normalised observed candidate density (selection-incomplete)", loc="left")
    ax.grid(alpha=0.20, which="both")
    ax.legend(frameon=False, fontsize=8)
    ax.text(
        0.02, 0.04,
        "Poisson-only intervals. Excludes cosmic variance, redshift errors,\n"
        "spectroscopic selection/completeness and area-mask uncertainty.",
        transform=ax.transAxes, fontsize=8, va="bottom",
        bbox=dict(boxstyle="round", fc="white", ec="0.75", alpha=0.9),
    )

    ax = axes[2]
    subsample = [p for p in points if p[2] == "snr_survey_objects.csv"]
    extremes = [p for p in points if p[2] == "bright_faint_extremes.csv"]
    if subsample:
        ax.scatter([p[0] for p in subsample], [p[1] for p in subsample],
                   s=20, alpha=0.65, color="#4878b0", edgecolors="none",
                   label="S/N survey re-measured sample")
    if extremes:
        ax.scatter([p[0] for p in extremes], [p[1] for p in extremes],
                   s=34, alpha=0.80, marker="D", color="#d9772a",
                   edgecolors="k", linewidths=0.25, label="bright/faint extremes")
    zz = np.linspace(0.05, args.z_max, 160)
    distance_modulus = Planck18.distmod(zz).value
    for absolute_mag, color, style in [(-26.5, "#2e8b57", "--"), (-28.5, "#7a5fb5", ":")]:
        ax.plot(zz, absolute_mag + distance_modulus, color=color, ls=style,
                lw=1.5, label=f"constant M_H={absolute_mag:g} (Planck18)")
    ax.axhline(22.5, color="#9d3c32", lw=1.2, ls="-.",
               label=r"illustrative H_E=22.5 extraction threshold")
    ax.set_ylim(25, 9.5)
    ax.set_xlim(0, args.z_max)
    ax.set_xlabel(r"Catalogue redshift $z_{\rm SPE}$")
    ax.set_ylabel(r"Euclid H-band apparent magnitude $H_E$ [AB]")
    ax.set_title("(c) Flux/redshift context for the re-measured S/N sample", loc="left")
    ax.grid(alpha=0.20)
    if subsample or extremes:
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.text(
        0.985, 0.96,
        "Constant-absolute-magnitude guides are illustrative.\n"
        "They are not a calibrated QSO standard-candle relation.",
        transform=ax.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round", fc="white", ec="0.75", alpha=0.9),
    )

    fig.suptitle(
        "Euclid Q1 quasar-candidate demographics\n"
        "Observed catalogue selection; area and completeness assumptions are explicit",
        fontsize=13, fontweight="bold",
    )
    out = run_dir / "quasar_cosmology.png"
    fig.savefig(out, dpi=190)
    plt.close(fig)
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
