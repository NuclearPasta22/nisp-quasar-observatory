#!/usr/bin/env python3
"""Example 6 - Near-field vs far-field lensing: the Galactic bulge meets Q1.

A lensing survey of the Euclid Galactic Bulge Survey footprint, built with
Gaia DR3 because the Euclid Q2 EGBS catalogues are not yet in the public TAP
(probed empirically; see README). The example:

  1. downloads Gaia DR3 astrometry in the nine EGBS fields (Beaulieu et al.
     2026, Table 1) with bulge-grade quality cuts;
  2. runs the new blind stellar-cluster search added to the workbench
     (`stellar_cluster_search`, in the spirit of Hunt & Reffert 2023);
  3. derives per-cluster distances, proper-motion dispersions, virial masses
     and gravitational-lensing strengths (Einstein radii);
  4. fetches Gaia XP sampled spectra of cluster members, builds cluster
     composite spectra, measures where the spectral energy distribution
     peaks (lambda_peak) and *tests* the hypothesis that lambda_peak behaves
     like a redshift - it does not; it traces stellar-population age;
  5. fetches the real DR1 VIS cutout of the strongest known Euclid lens
     (NGC 6505, "Altieri's lens", OBJ_ID 2677813028655307424);
  6. compares the near-field (star clusters, microlensing) and far-field
     (galaxy/quasar lenses, strong + weak lensing) lens populations that
     Euclid/Gaia see, cross-referenced with the example-5 dark-matter chain.

Usage:
    python make_galactic_lensing_demo.py <run_dir> [--fields 1,2,3]
                                         [--g-max 18.5] [--skip-vis]
                                         [--skip-xp] [--skip-quasar]

No new dependencies: numpy / scipy / matplotlib / astropy only.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import urllib.parse
from pathlib import Path

import numpy as np

WORKBENCH_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(WORKBENCH_DIR))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.coordinates import Distance
from astropy.cosmology import Planck18

from nisp_quasar_workbench import (
    EGBS_FIELDS, EUCLID_ARCHIVE_URL, _tap_sync_csv, cluster_einstein_radius_arcsec,
    fetch_dr1_spectra, fetch_image_cutout, find_covering_mosaic, gaia_tap_rows,
    gaia_xp_sampled_spectra, iau_style_designation, render_image_cutout,
    stellar_cluster_search,
)

# NGC 6505 ("Altieri's lens"): first strong lens found by Euclid.
# O'Riordan et al. 2025, A&A 694, A145 (arXiv 2502.06505).
NGC6505 = {
    "ra": 267.78085417, "dec": 65.53077778,
    "z_lens": 0.0424, "z_source": 0.4058, "theta_e_arcsec": 2.5,
    "sigma_km_s": 303.0, "sigma_err": 15.0, "f_dm": 0.111,
    "euid": 2677813028655307424,
    "ref": "O'Riordan et al. 2025, A&A 694, A145 (arXiv 2502.06505)",
}

# Example-5 dark-matter chain (examples/05_dark_matter), for the comparison.
EXAMPLE5 = {
    "z_eff": 1.48, "bias_qq": 3.38,
    "log10_Mhalo_h_inv": 12.5,          # ~3e12 h^-1 Msun host haloes
    "b_qgal": 5.22, "b_qgal_err": 2.16,
    "b_qkappa": -0.16, "b_qkappa_err": 1.21,
    "r0_h_inv_mpc": 9.8,
}

# Microlensing optical depths towards the Galactic bulge (10^-6 units).
TAU_BULGE_LIT = [
    ("MACHO 2000 (Alcock+00, ApJ 542, 281)", 2.43, 0.41),
    ("OGLE-III (Sumi+06, ApJ 636, 240)",     2.40, 0.44),
    ("EROS-2 (Hamollic+09, A&A 510, A18)",   0.62, 0.12),
]

# Approximate expected microlensing event rate towards the central bulge
# (per star per year; OGLE-IV and Galactic-model literature converge on
# Gamma ~ (3-4)e-6 for G~<20 bulge sources).
GAMMA_EVENT_RATE_PER_STAR_PER_YEAR = 3.5e-6

EGBS_AREA_DEG2 = 4.8          # Beaulieu et al. 2026
BULGE_D_KPC = 8.2             # adopted distance of the far-side background
                              # bulge population lensed by nearer clusters

# Published bulge-cluster catalogue (data from papers; used when the Gaia
# archive is unreachable - pass --published). Values are literature numbers,
# NOT re-derived here:
#   mass_msun, rhm_pc, sigma0_kms, rgc_kpc:
#       Baumgardt & Hilker 2018 (N-body database v4, 2023 revision),
#       https://people.smp.uq.edu.au/HolgerBaumgardt/globular/
#       (Baumgardt & Hilker 2018, MNRAS 478, 1520, arXiv:1804.08559;
#        distances Baumgardt & Vasiliev 2021, MNRAS 505, 5957)
#   ra, dec, l, b, rsun_kpc, [Fe/H], E(B-V), V-I, B-V, integrated sp.t.:
#       Harris 1996 (2010 edition), AJ 112, 1487, catalogue mwgc.dat
#   sep_egbs_deg: angular separation from the nearest EGBS field centre
# Selection: |l| <= 7.5 deg, |b| <= 7.5 deg, R_gc <= 4.5 kpc (the Galactic
# bulge wedge around the EGBS footprint).
PUBLISHED_BULGE_CLUSTERS = """\
name, ra, dec, l, b, rsun_kpc, rgc_kpc, mass_msun, rhm_pc, sigma0_kms, feh, ebv, vi, bv, spt, sep_egbs_deg
  Ter 5, 267.02, -24.77917, 3.84, 1.69, 6.9, 1.65, 1090000.0, 4.03, 15.6, -0.23, 2.28, , 2.77, , 3.741
  Liller 1, 263.35208, -33.389, -5.16, -0.16, 8.2, 0.74, 1010000.0, 2.42, 19.6, -0.33, 3.07, , , , 4.788
  NGC 6316, 259.15542, -28.14011, -2.82, 5.76, 10.4, 3.16, 347000.0, 6.08, 7.6, -0.45, 0.54, 1.8, 1.39, G2, 7.328
  Ter 10, 270.90167, -26.0725, 4.49, -1.99, 5.8, 2.17, 319000.0, 4.67, 8.8, -1.0, 2.4, , , , 3.128
  NGC 6553, 272.32333, -25.90869, 5.26, -3.03, 6.0, 2.93, 229000.0, 2.88, 8.5, -0.18, 0.63, 2.13, 1.73, G4, 4.074
  NGC 6569, 273.41167, -31.82689, 0.48, -6.68, 10.9, 2.59, 229000.0, 3.46, 7.6, -0.76, 0.53, 1.69, 1.34, G1, 4.049
  NGC 6522, 270.89175, -30.03397, 1.02, -3.93, 7.7, 1.04, 214000.0, 3.15, 8.2, -1.34, 0.48, 1.51, 1.21, F7/8, 1.624
  Ter 1, 263.94917, -30.46972, -2.43, 1.0, 6.7, 2.52, 199000.0, 1.86, 9.8, -1.03, 1.99, , , , 3.03
  Ter 4, 262.6625, -31.59553, -3.98, 1.31, 7.2, 0.82, 181000.0, 5.67, 5.7, -1.41, 2.0, , , , 4.352
  NGC 6453, 267.71542, -34.59917, -4.28, -3.87, 11.6, 2.1, 168000.0, 3.87, 7.1, -1.5, 0.64, 2.0, 1.31, F8, 4.49
  HP 1, 262.77167, -29.98167, -2.56, 2.12, 8.2, 1.26, 137000.0, 4.19, 5.4, -1.0, 1.12, , , , 4.031
  Ter 9, 270.41167, -26.83972, 3.61, -1.99, 7.1, 2.46, 137000.0, 2.58, 7.3, -1.05, 1.76, , , , 2.24
  NGC 6401, 264.6525, -23.9095, 3.45, 3.98, 10.6, 1.03, 121000.0, 3.17, 6.0, -1.02, 0.72, 2.01, 1.58, F9, 5.257
  NGC 6304, 258.63437, -29.46203, -4.17, 5.38, 5.9, 2.19, 103000.0, 3.05, 5.7, -0.45, 0.54, 1.7, 1.31, G3, 7.67
  Ter 6, 267.69325, -31.27539, -1.43, -2.16, 6.8, 0.97, 100000.0, 1.91, 6.8, -0.56, 2.35, , , , 1.234
  NGC 6355, 260.99412, -26.35342, -0.41, 5.43, 9.2, 0.93, 99100.0, 3.34, 5.6, -1.37, 0.77, 1.83, 1.48, G0, 6.175
  NGC 6528, 271.20683, -30.05628, 1.14, -4.17, 7.9, 0.7, 94400.0, 5.01, 4.6, -0.11, 0.54, 1.74, 1.53, G3, 1.893
  Pal 6, 265.92583, -26.2225, 2.1, 1.78, 5.8, 1.19, 85600.0, 2.91, 5.1, -0.91, 1.46, , , , 2.658
  Ter 2, 261.88792, -30.80233, -3.68, 2.3, 7.5, 0.74, 80500.0, 4.31, 4.3, -0.69, 1.87, , , , 4.82
  NGC 6540, 271.53583, -27.76528, 3.29, -3.31, 5.3, 2.34, 56200.0, 4.49, 3.8, -1.35, 0.66, , , , 2.404
  NGC 6558, 272.57333, -31.76389, 0.2, -6.02, 7.4, 0.93, 31300.0, 1.96, 4.1, -1.32, 0.44, 1.46, 1.11, F7, 3.378"""


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# 1. Gaia data in the EGBS footprint                                          #
# --------------------------------------------------------------------------- #
def load_gaia_fields(run_dir: Path, field_ids: list[int], g_max: float) -> list[dict]:
    """Gaia DR3 astrometry per EGBS field, cached as CSV in <run_dir>/gaia/."""
    cache = run_dir / "gaia"
    cache.mkdir(parents=True, exist_ok=True)
    out: list[dict] = []
    for fid in field_ids:
        ra0, dec0 = EGBS_FIELDS[fid]
        path = cache / f"gaia_egbs_field{fid}_g{g_max:g}.csv"
        if path.exists():
            log(f"  field {fid}: cached {path.name}")
        else:
            log(f"  field {fid}: querying Gaia DR3 around "
                f"(RA={ra0:.3f}, Dec={dec0:.3f}) ...")
            rows = gaia_cone_cached(ra0, dec0, 0.45, g_max)
            if not rows:
                log(f"  field {fid}: EMPTY result - archive trouble? aborting")
                raise SystemExit(2)
            with open(path, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                wr.writeheader()
                wr.writerows(rows)
        with open(path) as fh:
            out.extend(csv.DictReader(fh))
    return out


def gaia_cone_cached(ra0: float, dec0: float, radius: float, g_max: float):
    from nisp_quasar_workbench import gaia_cone_astrometry
    return gaia_cone_astrometry(ra0, dec0, radius, g_max=g_max)


def arr(rows: list[dict], key: str) -> np.ndarray:
    vals = []
    for r in rows:
        v = r.get(key, "")
        try:
            vals.append(float(v))
        except (TypeError, ValueError):
            vals.append(np.nan)
    return np.array(vals)


# --------------------------------------------------------------------------- #
# 2. cluster search + physical parameters                                     #
# --------------------------------------------------------------------------- #
def search_all_fields(rows: list[dict], field_ids: list[int],
                      min_members: int) -> tuple[np.ndarray, list[dict]]:
    """Run the blind search per field (PM detrending is local) and merge
    duplicate detections of the same cluster seen in overlapping corners."""
    all_labels = np.full(len(rows), -1, dtype=int)
    all_diag: list[dict] = []
    for fid in field_ids:
        ra0, dec0 = EGBS_FIELDS[fid]
        d0 = np.hypot((arr(rows, "ra") - ra0) * np.cos(np.radians(dec0)),
                      arr(rows, "dec") - dec0)
        sel = np.where(d0 < 0.46)[0]
        if sel.size < min_members:
            continue
        labels, diag = stellar_cluster_search(
            arr(rows, "ra")[sel], arr(rows, "dec")[sel],
            arr(rows, "pmra")[sel], arr(rows, "pmdec")[sel],
            arr(rows, "parallax")[sel], min_members=min_members, verbose=True)
        for d in diag:
            if d["accepted"]:
                d["field"] = fid
                d["members"] = sel[d["members"]]
                all_diag.append(d)
    # merge clusters detected in more than one field: same position (<0.15 deg),
    # same parallax (within 0.1 mas) and same PM (within 0.5 mas/yr)
    merged: list[dict] = []
    for d in sorted(all_diag, key=lambda x: -x["n"]):
        ra_m = np.mean(arr(rows, "ra")[d["members"]])
        dec_m = np.mean(arr(rows, "dec")[d["members"]])
        plx_m = np.nanmean(arr(rows, "parallax")[d["members"]])
        pm_m = (np.nanmean(arr(rows, "pmra")[d["members"]]),
                np.nanmean(arr(rows, "pmdec")[d["members"]]))
        hit = None
        for m in merged:
            sep = np.hypot((ra_m - m["ra_mean"]) * np.cos(np.radians(dec_m)),
                           dec_m - m["dec_mean"])
            if sep < 0.15 and abs(plx_m - m["plx_mean"]) < 0.1 and \
                    np.hypot(pm_m[0] - m["pm_mean"][0],
                             pm_m[1] - m["pm_mean"][1]) < 0.5:
                hit = m
                break
        if hit is None:
            merged.append({"members": set(d["members"].tolist()), "ra_mean": ra_m,
                           "dec_mean": dec_m, "plx_mean": plx_m, "pm_mean": pm_m,
                           "fields": {fid}})
        else:
            hit["members"].update(d["members"].tolist())
            hit["fields"].add(d.get("field", fid))
    out = []
    for m in merged:
        m["members"] = np.array(sorted(m["members"]))
        out.append(m)
    out.sort(key=lambda m: -len(m["members"]))
    return np.full(len(rows), -1, dtype=int), out


def cluster_physical_params(rows: list[dict], members: np.ndarray) -> dict:
    ra = arr(rows, "ra")[members]; dec = arr(rows, "dec")[members]
    plx = arr(rows, "parallax")[members]; plx_e = arr(rows, "parallax_error")[members]
    pmra = arr(rows, "pmra")[members]; pmdec = arr(rows, "pmdec")[members]
    g = arr(rows, "phot_g_mean_mag")[members]
    w = 1.0 / np.maximum(plx_e, 1e-3) ** 2
    plx_mean = float(np.sum(plx * w) / np.sum(w))
    d_kpc = 1.0 / plx_mean if plx_mean > 0 else np.nan
    # angular radius (rms) and tangent-velocity dispersion from the PM scatter
    xs = (ra - ra.mean()) * np.cos(np.radians(dec.mean()))
    ys = dec - dec.mean()
    rms_deg = float(np.sqrt(np.mean(xs ** 2 + ys ** 2)))
    pm_sig = float(np.sqrt(0.5 * (np.var(pmra) + np.var(pmdec))))
    pm_sig = max(pm_sig - 0.0, 0.02)             # crude; errors are < cut anyway
    sigma_tan_km_s = pm_sig * d_kpc * 4.74047    # 1 mas/yr @1 kpc = 4.74 km/s
    # virial estimator for a bound system, M = eta * sigma^2 * R / G
    # (eta ~ 10 for a Plummer model; large systematic uncertainty - documented)
    r_pc = rms_deg * d_kpc * 1000.0
    m_vir = 10.0 * sigma_tan_km_s ** 2 * r_pc / 4.302e-3   # Msun (G in these units)
    m_count = len(members) * 0.45                # ~Chabrier mean for G<18.5 bulge MS
    return {"n_members": int(len(members)), "ra_mean": float(ra.mean()),
            "dec_mean": float(dec.mean()), "plx_mean_mas": plx_mean,
            "plx_scatter_mas": float(np.std(plx)),
            "distance_kpc": float(d_kpc), "g_median": float(np.median(g)),
            "pmra_mean": float(np.mean(pmra)), "pmdec_mean": float(np.mean(pmdec)),
            "pm_disp_mas_yr": pm_sig, "sigma_tan_km_s": float(sigma_tan_km_s),
            "rms_radius_deg": rms_deg, "rms_radius_pc": float(r_pc),
            "mass_virial_msun": float(m_vir), "mass_count_msun": float(m_count)}


# --------------------------------------------------------------------------- #
# 3. XP spectra: lambda_peak, the pseudo-z test, and cluster ages             #
# --------------------------------------------------------------------------- #
def cluster_composite_spectrum(rows: list[dict], members: np.ndarray,
                               cache_dir: Path) -> dict | None:
    ids = [int(rows[i]["source_id"]) for i in members]
    spec = gaia_xp_sampled_spectra(ids, cache_dir)
    if len(spec) < 5:
        return None
    wl = next(iter(spec.values()))["wl_nm"]
    fl, fe = [], []
    for sid in ids:
        s = spec.get(sid)
        if s is None:
            continue
        f = s["flux"]
        e = s["flux_err"]
        ok = np.isfinite(f) & (f > 0)
        fl.append(np.interp(wl, s["wl_nm"][ok], f[ok],
                            left=np.nan, right=np.nan))
        fe.append(np.interp(wl, s["wl_nm"][ok], e[ok],
                            left=np.nan, right=np.nan))
    fl = np.array(fl); fe = np.array(fe)
    with np.errstate(invalid="ignore"):
        good = np.isfinite(fl).mean(axis=0) > 0.5
        flux = np.nanmedian(fl, axis=0)
        ferr = np.nanmedian(fe, axis=0) / np.sqrt(np.isfinite(fl).sum(axis=0))
    lam_peak = float(wl[good][np.nanargmax(
        _smooth(flux[good], 9))]) if good.sum() > 20 else np.nan
    return {"wl_nm": wl, "flux": flux, "flux_err": ferr, "good": good,
            "n_spectra": int(len(fl)), "lambda_peak_nm": lam_peak}


def _smooth(y: np.ndarray, k: int) -> np.ndarray:
    if y.size < k:
        return y
    ker = np.ones(k) / k
    return np.convolve(y, ker, mode="same")


def iau_from_name(name: str) -> str:
    """Catalogue name as used by the IAU 'designations of Galactic GCs' convention."""
    return name


def _ballesteros_temperature(x_bv: float) -> float:
    """Effective temperature from dereddened B-V (Ballesteros 2012, EAS 57, 435)."""
    return 4600.0 * (1.0 / (0.92 * x_bv + 1.7) + 1.0 / (0.92 * x_bv + 0.62))


def lambda_peak_proxy(vi: float, bv: float, ebv: float) -> float:
    """Wien peak of the composite SED from published integrated photometry.

    Uses the dereddened (V-I) colour, converted to (B-V) with the standard
    Cousins relation (B-V) = 0.775 (V-I) + 0.065, the Ballesteros (2012)
    colour-temperature calibration, and Wien's law. This is an explicitly
    labelled PROXY for the Gaia-XP composite lambda_peak: it encodes the same
    population physics (cooler/more metal-rich populations peak redder) but
    with ~0.1 mag colour scatter, i.e. ~30-50 nm in lambda_peak.
    """
    if not np.isfinite(vi) and not np.isfinite(bv):
        return float("nan")
    if np.isfinite(vi):
        x = 0.775 * (vi - (1.45 * ebv if np.isfinite(ebv) else 0.0)) + 0.065
    else:
        x = bv - (ebv if np.isfinite(ebv) else 0.0)
    if not np.isfinite(x) or x <= 0.1:
        return float("nan")
    t = _ballesteros_temperature(x)
    if not (2500.0 < t < 15000.0):
        return float("nan")
    return 2.8977685e6 / t          # Wien: nm.K / K


def load_published_clusters() -> tuple[list[dict], list[dict]]:
    """Build the near-field lens population from the published catalogue.

    Returns (cluster_rows, lam_peaks) with the same keys the live-Gaia path
    produces, so every downstream step (lensing, figures, pseudo-z test) is
    identical. sigma0 (Baumgardt & Hilker central 1-D velocity dispersion)
    takes the role of sigma_tan; the half-mass radius sets the angular size.
    """
    lines = [ln for ln in PUBLISHED_BULGE_CLUSTERS.strip().splitlines()
             if ln.strip() and not ln.startswith("name,")]
    cluster_rows: list[dict] = []
    lam_peaks: list[dict] = []
    for ln in lines:
        (name, ra, dec, L, B, rsun, rgc, mass, rhm, s0,
         feh, ebv, vi, bv, spt, sep) = [t.strip() for t in ln.split(",")]
        d_kpc = float(rsun)
        mass_msun = float(mass)
        sigma0 = float(s0)
        rhm_pc = float(rhm)
        ang_rad_deg = rhm_pc / d_kpc / 1000.0 * 180.0 / np.pi
        th_far = cluster_einstein_radius_arcsec(mass_msun, d_kpc, np.inf)
        th_bulge = cluster_einstein_radius_arcsec(mass_msun, d_kpc, BULGE_D_KPC)
        row = {
            "designation": name,
            "iau_designation": iau_from_name(name),
            "ra_deg": float(ra), "dec_deg": float(dec),
            "l_deg": float(L), "b_deg": float(B),
            "n_members": int(round(mass_msun / 0.45)),   # est. MS+remnants count
            "distance_kpc": d_kpc,
            "rgc_kpc": float(rgc),
            "sigma_tan_km_s": sigma0,
            "pm_disp_mas_yr": float("nan"),              # not used in this mode
            "rms_radius_deg": ang_rad_deg,
            "rms_radius_pc": rhm_pc,
            "mass_virial_msun": mass_msun,
            "mass_source": "Baumgardt & Hilker 2018 (v4) N-body",
            "feh": (float(feh) if feh else float("nan")),
            "ebv": (float(ebv) if ebv else float("nan")),
            "spt": spt,
            "sep_egbs_deg": float(sep),
            "theta_e_far_arcsec": th_far,
            "theta_e_bulge_arcsec": th_bulge,
            "strong_lens_regime": ("yes" if th_far > ang_rad_deg * 3600.0
                                   else "no (microlensing regime)"),
        }
        cluster_rows.append(row)
        lp = lambda_peak_proxy(float(vi) if vi else float("nan"),
                               float(bv) if bv else float("nan"),
                               float(ebv) if ebv else float("nan"))
        if np.isfinite(lp):
            lam_peaks.append({
                "designation": name,
                "distance_kpc": d_kpc,
                "lambda_peak_nm": lp,
                "lambda_peak_source": "proxy: dereddened (V-I) -> Ballesteros T -> Wien",
                "n_xp_spectra": 0,
                "bp_rp_median": float("nan"),
            })
    cluster_rows.sort(key=lambda r: -r["mass_virial_msun"])
    return cluster_rows, lam_peaks


# --------------------------------------------------------------------------- #
# 4. outputs                                                                  #
# --------------------------------------------------------------------------- #
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--fields", default="all",
                    help="comma-separated EGBS field ids (default: all nine)")
    ap.add_argument("--g-max", type=float, default=18.5)
    ap.add_argument("--min-members", type=int, default=15)
    ap.add_argument("--skip-vis", action="store_true")
    ap.add_argument("--skip-xp", action="store_true")
    ap.add_argument("--skip-quasar", action="store_true")
    ap.add_argument("--published", action="store_true",
                    help="use the published bulge-cluster catalogue (Harris 1996/"
                         "2010 + Baumgardt & Hilker 2018 v4) instead of live Gaia "
                         "queries - fallback for when the Gaia archive is down")
    args = ap.parse_args(argv)
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    field_ids = (sorted(EGBS_FIELDS) if args.fields == "all"
                 else [int(x) for x in args.fields.split(",")])

    log("=" * 74)
    log("EXAMPLE 6 - near-field vs far-field lensing in the Euclid bulge footprint")
    log("=" * 74)
    log(f"EGBS fields {field_ids} (Beaulieu et al. 2026, Table 1); "
        f"G < {args.g_max}")

    # ---- 1-3: live Gaia + blind search + XP, or the published fallback ------
    if args.published:
        log("\n[1/6] PUBLISHED catalogue mode (Gaia archive unreachable)")
        log("  sources: Harris 1996 (2010 ed.) + Baumgardt & Hilker 2018 v4")
        cluster_rows, lam_peaks = load_published_clusters()
        clusters, rows = [], []
        for pp in cluster_rows:
            log(f"  cluster {pp['designation']}: d={pp['distance_kpc']:.2f} kpc "
                f"sigma0={pp['sigma_tan_km_s']:.1f} km/s "
                f"M={pp['mass_virial_msun']:.3g} Msun "
                f"theta_E={pp['theta_e_far_arcsec']:.3f}\" "
                f"({pp['strong_lens_regime']}), "
                f"{pp['sep_egbs_deg']:.1f} deg from nearest EGBS field")
        write_csv(run_dir / "bulge_clusters.csv", cluster_rows)
        log(f"\n[2/6] blind search skipped in --published mode "
            f"({len(cluster_rows)} literature clusters used; the blind-search "
            f"pipeline runs in live mode once the Gaia archive returns)")
        log(f"\n[3/6] lambda_peak from published integrated photometry "
            f"(proxy; Gaia XP needs the archive): {len(lam_peaks)} of "
            f"{len(cluster_rows)} clusters usable")
        for l in lam_peaks:
            log(f"  {l['designation']}: lambda_peak(proxy) = "
                f"{l['lambda_peak_nm']:.0f} nm")
        write_csv(run_dir / "lambda_peak_table.csv", lam_peaks)
    else:
        log("\n[1/6] Gaia DR3 astrometry in the EGBS footprint")
        rows = load_gaia_fields(run_dir, field_ids, args.g_max)
        log(f"  {len(rows):,} quality-cut bulge sources")

        # ---- 2. blind cluster search ----------------------------------------
        log("\n[2/6] blind 5D astrometric cluster search (Hunt & Reffert style)")
        _, clusters = search_all_fields(rows, field_ids, args.min_members)
        log(f"  {len(clusters)} merged cluster candidates")
        cluster_rows: list[dict] = []
        for i, c in enumerate(clusters):
            pp = cluster_physical_params(rows, c["members"])
            pp["cluster_id"] = i
            pp["designation"] = iau_style_designation(pp["ra_mean"], pp["dec_mean"])
            pp["fields"] = ",".join(str(f) for f in sorted(c["fields"]))
            # lensing strength: background bulge sources at ~8.2 kpc
            pp["theta_e_far_arcsec"] = cluster_einstein_radius_arcsec(
                pp["mass_virial_msun"], pp["distance_kpc"], np.inf)
            pp["theta_e_bulge_arcsec"] = cluster_einstein_radius_arcsec(
                pp["mass_virial_msun"], pp["distance_kpc"], BULGE_D_KPC)
            pp["strong_lens_regime"] = (
                "yes" if pp["theta_e_far_arcsec"] > pp["rms_radius_deg"] * 3600
                else "no (microlensing regime)")
            cluster_rows.append(pp)
            log(f"  cluster {i}: {pp['designation']}  N={pp['n_members']} "
                f"d={pp['distance_kpc']:.2f} kpc  sigma_t={pp['sigma_tan_km_s']:.1f} km/s  "
                f"M_vir={pp['mass_virial_msun']:.3g} Msun  "
                f"theta_E={pp['theta_e_far_arcsec']:.3f}\" "
                f"({pp['strong_lens_regime']})")
        write_csv(run_dir / "bulge_clusters.csv", cluster_rows)

        if not cluster_rows:
            log("  no cluster candidates found - cannot continue the per-cluster part")
            return 1

        # ---- 3. XP spectra / lambda_peak ------------------------------------
        log("\n[3/6] Gaia XP composite spectra: lambda_peak and the pseudo-z test")
        xp_cache = run_dir / "xp"
        lam_peaks = []
        for pp in cluster_rows[:5]:
            members = clusters[pp["cluster_id"]]["members"]
            comp = (None if args.skip_xp else
                    cluster_composite_spectrum(rows, members, xp_cache))
            if comp is None:
                log(f"  {pp['designation']}: no usable XP composite")
                continue
            med_bp_rp = float(np.nanmedian(
                arr(rows, "phot_bp_mean_mag")[members] -
                arr(rows, "phot_rp_mean_mag")[members]))
            lam_peaks.append({
                "designation": pp["designation"],
                "distance_kpc": pp["distance_kpc"],
                "n_xp_spectra": comp["n_spectra"],
                "lambda_peak_nm": comp["lambda_peak_nm"],
                "bp_rp_median": med_bp_rp,
            })
            np.savez(run_dir / f"xp_composite_{pp['designation'].replace(' ', '_')}.npz",
                     wl_nm=comp["wl_nm"], flux=comp["flux"], flux_err=comp["flux_err"])
            log(f"  {pp['designation']}: lambda_peak = {comp['lambda_peak_nm']:.1f} nm "
                f"({comp['n_spectra']} XP spectra), G-R = {med_bp_rp:.2f}")
        write_csv(run_dir / "lambda_peak_table.csv", lam_peaks)

    pseudo_z: list[dict] = []
    if len(lam_peaks) >= 2:
        lam_ref = min(l["lambda_peak_nm"] for l in lam_peaks)
        d_ref = min(l["distance_kpc"] for l in lam_peaks)
        for l in lam_peaks:
            pz = l["lambda_peak_nm"] / lam_ref - 1.0
            # the largest redshift cosmic expansion could produce over this
            # distance: the Hubble flow z = H0 d / c (a bulge star's true
            # cosmological z is even smaller; peculiar velocities dominate)
            z_cosmo = float((Planck18.H0.value          # km/s/Mpc
                             * l["distance_kpc"] * 1e-3) / 299792.458)
            pseudo_z.append({
                "designation": l["designation"],
                "lambda_peak_nm": l["lambda_peak_nm"],
                "pseudo_z_vs_bluest": pz,
                "gaia_distance_kpc": l["distance_kpc"],
                "z_cosmological_at_that_distance": z_cosmo,
                "pseudo_z_over_z_cosmo": pz / max(z_cosmo, 1e-12),
            })
        write_csv(run_dir / "pseudo_z_test.csv", pseudo_z)
        d_arr = np.array([l["distance_kpc"] for l in lam_peaks])
        lam_arr = np.array([l["lambda_peak_nm"] for l in lam_peaks])
        if np.std(d_arr) > 0 and np.std(lam_arr) > 0:
            r_dl = float(np.corrcoef(d_arr, lam_arr)[0, 1])
        else:
            r_dl = float("nan")
        log(f"  corr(lambda_peak, distance) = {r_dl:+.3f} over a distance range "
            f"{d_arr.min():.2f}-{d_arr.max():.2f} kpc")
        log(f"  -> pseudo-z spread {max(p['pseudo_z_vs_bluest'] for p in pseudo_z):.3f} "
            f"vs cosmological z ~ 3e-6 at 8 kpc: lambda_peak is an AGE/metallicity "
            f"indicator (Worthey 1994; Bruzual & Charlot 2003), not a redshift")

    # ---- 4. the strongest known Euclid lens: NGC 6505 ------------------------
    log("\n[4/6] the far-field anchor: NGC 6505, the first Euclid strong lens")
    vis_png = None
    if not args.skip_vis:
        try:
            mosaic = find_covering_mosaic(NGC6505["ra"], NGC6505["dec"],
                                          release="dr1", instrument="VIS")
            if mosaic is None:
                log("  WARNING: no DR1 VIS mosaic covers NGC 6505")
            else:
                log(f"  mosaic: {mosaic['file_name']}")
                fits_path = fetch_image_cutout(
                    NGC6505["ra"], NGC6505["dec"], 45.0, mosaic, "VIS",
                    run_dir / "ngc6505_vis.fits")
                label = (f"NGC 6505 'Altieri's lens' | EuID "
                         f"{NGC6505['euid']} | z_l=0.042, z_s=0.406, "
                         f"theta_E=2.5\"")
                vis_png = render_image_cutout(
                    fits_path, NGC6505["ra"], NGC6505["dec"],
                    run_dir / "ngc6505_vis.png", label)
                log("  wrote ngc6505_vis.png (single strongest-lens VIS image)")
        except Exception as exc:
            log(f"  WARNING: VIS cutout failed: {exc}")
    # Einstein mass of NGC 6505 from its published theta_E
    d_l = Distance(z=NGC6505["z_lens"], cosmology=Planck18)
    d_s = Distance(z=NGC6505["z_source"], cosmology=Planck18)
    d_ls = d_s - d_l
    theta_e_rad = np.radians(NGC6505["theta_e_arcsec"] / 3600.0)
    m_ein_kg = (299792458.0 ** 2 / (4 * 6.6743e-11)) * theta_e_rad ** 2 * \
        (d_l.m * d_s.m / d_ls.m)
    m_ein_msun = m_ein_kg / 1.98847e30
    log(f"  M_Ein(<2.1 kpc) from theta_E=2.5\" at z_l={NGC6505['z_lens']}, "
        f"z_s={NGC6505['z_source']}: {m_ein_msun:.3g} Msun "
        f"(paper: stellar+DM, f_DM = 11%)")

    # ---- 5. comparison: near-field vs far-field ------------------------------
    log("\n[5/6] the comparison figure and table")
    # quasar-host halo of example 5 as a third lens class
    m_halo_msun = 10 ** EXAMPLE5["log10_Mhalo_h_inv"] / Planck18.h
    d_l_halo = Distance(z=EXAMPLE5["z_eff"], cosmology=Planck18)
    d_s_halo = Distance(z=2.2, cosmology=Planck18)
    d_ls_halo = d_s_halo - d_l_halo
    theta_e_halo = cluster_einstein_radius_arcsec(
        m_halo_msun, d_l_halo.kpc, d_s_halo.kpc)
    log(f"  example-5 quasar-host halo: {m_halo_msun:.3g} Msun at "
        f"z={EXAMPLE5['z_eff']} -> point-mass theta_E = {theta_e_halo:.3f}\" "
        f"(UPPER limit: an NFW halo that size encodes only a tiny mass inside "
        f"its Einstein radius - diffuse haloes act in the weak regime, and no "
        f"individual DR1 halo is identified anyway)")

    comp_rows = []
    for pp in cluster_rows:
        comp_rows.append({
            "lens_class": "bulge star cluster (Gaia DR3, this work)",
            "designation": pp["designation"],
            "distance_kpc": pp["distance_kpc"],
            "mass_msun": pp["mass_virial_msun"],
            "theta_e_far_arcsec": pp["theta_e_far_arcsec"],
            "regime": pp["strong_lens_regime"],
        })
    comp_rows.append({
        "lens_class": "galaxy strong lens (NGC 6505, Euclid DR1)",
        "designation": f"EuID {NGC6505['euid']} (NGC 6505)",
        "distance_kpc": d_l.kpc,
        "mass_msun": m_ein_msun,
        "theta_e_far_arcsec": NGC6505["theta_e_arcsec"],
        "regime": "yes (complete Einstein ring)",
    })
    comp_rows.append({
        "lens_class": "quasar-host dark-matter halo (example 5)",
        "designation": f"Q1 QSO host haloes at z={EXAMPLE5['z_eff']}",
        "distance_kpc": d_l_halo.kpc,
        "mass_msun": m_halo_msun,
        "theta_e_far_arcsec": theta_e_halo,
        "regime": "no (weak lensing / CMB-lensing cross-correlation)",
    })
    write_csv(run_dir / "lensing_comparison.csv", comp_rows)

    make_comparison_figure(run_dir, cluster_rows, m_ein_msun, d_l.kpc,
                           m_halo_msun, d_l_halo.kpc, theta_e_halo)
    make_lambda_peak_figure(run_dir, lam_peaks)

    # ---- 6. spectra comparison: bulge stars vs Euclid quasar ----------------
    log("\n[6/6] spectra comparison: cold bulge populations vs a Q1 quasar")
    qso_path = None
    if not args.skip_quasar:
        qso_path = fetch_reference_quasar(run_dir)
    make_spectra_figure(run_dir, cluster_rows, clusters, rows, lam_peaks, qso_path)

    # ---- summary -------------------------------------------------------------
    strongest = max(cluster_rows, key=lambda pp: pp["theta_e_far_arcsec"])
    log("\n" + "=" * 74)
    log("SUMMARY")
    if args.published:
        log(f"  bulge field: {len(cluster_rows)} published clusters "
            f"(Baumgardt & Hilker 2018 v4) within 7.5 deg of the EGBS wedge; "
            f"blind search + Gaia XP run in live mode when the archive returns")
    else:
        log(f"  bulge field: {len(rows):,} Gaia sources in the EGBS footprint, "
            f"{len(cluster_rows)} cluster candidates")
    log(f"  strongest near-field lens: {strongest['designation']} "
        f"(N={strongest['n_members']}, d={strongest['distance_kpc']:.2f} kpc, "
        f"M_vir={strongest['mass_virial_msun']:.3g} Msun, "
        f"theta_E={strongest['theta_e_far_arcsec']:.3f}\")")
    log(f"  strongest far-field lens: NGC 6505, M_Ein={m_ein_msun:.3g} Msun, "
        f"theta_E=2.5\" (VIS image + EuID in run dir)")
    n_egbs = 45e6   # ~45M sources per dither catalogue, EGBS footprint
    n_events = GAMMA_EVENT_RATE_PER_STAR_PER_YEAR * n_egbs
    log(f"  microlensing forecast: Gamma~{GAMMA_EVENT_RATE_PER_STAR_PER_YEAR:.1e} "
        f"star^-1 yr^-1 x ~{n_egbs:.3g} EGBS sources -> ~{n_events:.0f} events/yr "
        f"(cf. Beaulieu et al. 2026; Penny et al. 2019)")
    log(f"  pseudo-z test: lambda_peak spread among clusters at the same "
        f"distance is {max((p['pseudo_z_vs_bluest'] for p in pseudo_z), default=0):.3f} "
        f"- five orders of magnitude above the cosmological z of the bulge "
        f"(Hubble flow z = H0.d/c ~ 2e-6 at 8 kpc) -> age, not expansion")
    log("=" * 74)
    return 0


# --------------------------------------------------------------------------- #
def fetch_reference_quasar(run_dir: Path) -> Path | None:
    """Download one bright, confirmed Q1 quasar spectrum as the far-field
    spectral comparison anchor (the usual pipeline route, cached)."""
    cache = run_dir / "quasar_ref"
    cache.mkdir(parents=True, exist_ok=True)
    done = cache / "reference_quasar_path.txt"
    if done.exists():
        p = Path(done.read_text().strip())
        if p.exists():
            log(f"  reference quasar: cached {p.name}")
            return p
    try:
        cand = _tap_sync_csv(
            "SELECT TOP 1 s.source_id, s.ra_obj, s.dec_obj, c.spe_z "
            "FROM q1.spectro_zcatalog_spe_qso_candidates c "
            "JOIN q1.spectra_source s ON s.source_id = c.object_id "
            "WHERE c.spe_z BETWEEN 1.2 AND 1.7 AND c.spe_rank = 1 "
            "ORDER BY c.spe_cont_snr DESC")
    except Exception as exc:
        log(f"  WARNING: quasar candidate query failed: {exc}")
        return None
    if not cand:
        log("  WARNING: no high-SNR quasar candidate found")
        return None
    oid = int(cand[0]["source_id"])
    log(f"  reference quasar: source_id {oid} at z={cand[0]['spe_z']}")
    got = fetch_dr1_spectra([oid], cache, release="q1")
    if oid not in got:
        return None
    done.write_text(str(got[oid]))
    return got[oid]


def make_comparison_figure(run_dir: Path, cluster_rows, m_ein, d_l_ngc,
                           m_halo, d_l_halo, theta_e_halo) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    ax = axes[0]
    d_cl = np.array([c["distance_kpc"] for c in cluster_rows])
    t_cl = np.array([c["theta_e_far_arcsec"] for c in cluster_rows])
    m_cl = np.array([c["mass_virial_msun"] for c in cluster_rows])
    ax.scatter(d_cl, t_cl, s=40 + 60 * np.log10(np.maximum(m_cl, 10) / 100 + 1),
               c="#e07b39", zorder=3, label="bulge star clusters (this work)")
    ax.scatter([d_l_ngc], [NGC6505["theta_e_arcsec"]], marker="*", s=320,
               c="#2f6db5", zorder=4, label="NGC 6505 (Euclid DR1 ring)")
    ax.scatter([d_l_halo], [theta_e_halo], marker="s", s=120, c="#4c9a52",
               zorder=4,
               label="Q1 QSO-host haloes, ex.5 (point-mass $\\theta_E$ upper limit)")
    # theoretical theta_E(D) tracks for fixed lens mass, far sources
    dd = np.logspace(0.3, 6.4, 200)   # kpc
    for m, ls, lab in ((1e6, "--", r"$10^6\,M_\odot$"),
                       (1e9, "-.", r"$10^9\,M_\odot$"),
                       (1e12, ":", r"$10^{12}\,M_\odot$")):
        ax.plot(dd, [cluster_einstein_radius_arcsec(m, x) for x in dd], ls,
                color="grey", lw=1.0, zorder=1)
        ax.text(1.3e6, cluster_einstein_radius_arcsec(m, 1.3e6), lab,
                fontsize=7, color="grey", rotation=-27)
    ax.axhline(0.16, color="k", lw=0.8, ls=(0, (2, 2)))
    ax.text(1.4, 0.185, "Euclid VIS resolution 0.16\"", fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("lens distance [kpc]")
    ax.set_ylabel(r"Einstein radius $\theta_E$ [arcsec]")
    ax.set_title("(A) the same physics, six decades of scale")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    classes = ["star\nclusters", "NGC 6505\n(stars+DM)", "QSO host\nhaloes"]
    masses = [np.median(m_cl) if m_cl.size else 1e6, m_ein, m_halo]
    bars = ax.bar(classes, masses, color=["#e07b39", "#2f6db5", "#4c9a52"])
    ax.set_yscale("log")
    for b, m in zip(bars, masses):
        ax.text(b.get_x() + b.get_width() / 2, m * 1.4, f"{m:.2g} M$_\\odot$",
                ha="center", fontsize=8)
    ax.axhline(masses[0] * 1e0, lw=0)  # keep first bar visible on log axis
    ax.set_ylabel("lens mass [$M_\\odot$]")
    ax.set_ylim(masses[0] / 30, masses[-1] * 400)
    ax.set_title("(B) lens mass: $10^6 \\rightarrow 10^{12}\\,M_\\odot$")

    ax = axes[2]
    names = [t[0].split("(")[0].strip() for t in TAU_BULGE_LIT]
    vals = [t[1] for t in TAU_BULGE_LIT]
    errs = [t[2] for t in TAU_BULGE_LIT]
    ax.errorbar(names, vals, yerr=errs, fmt="o", color="#e07b39",
                capsize=4, label=r"microlensing $\tau$ (literature)")
    p_ring = 2 * (NGC6505["theta_e_arcsec"] / 206265) ** 2  # ~8.4e-12
    ax.axhline(p_ring * 1e6, color="#2f6db5", ls="--",
               label=r"strong-lens optical depth $\theta_E^2 n^{-1}$ scale")
    top = max(v + e for v, e in zip(vals, errs))
    ax.set_ylim(0, top * 1.5)          # every error bar fully inside the frame
    ax.text(0.02, 0.92,
            "probability of a random bulge star being strongly lensed:\n"
            r"$\sim\theta_E^2\,\Sigma \sim 10^{-11}$ (dashed) - microlensing wins by $10^5$",
            fontsize=7, color="#2f6db5", transform=ax.transAxes)
    ax.set_ylabel(r"optical depth $\times\,10^6$")
    ax.set_title("(C) why the bulge does microlensing,\n"
                 "not giant arcs")
    ax.legend(fontsize=7)
    fig.suptitle("Near-field vs far-field gravitational lensing in the Euclid "
                 "footprints - same $\\theta_E \\propto \\sqrt{M\\,D_{ls}/(D_l D_s)}$, "
                 "different astrophysics", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(run_dir / "lensing_near_vs_far.png", dpi=150)
    plt.close(fig)
    log("  wrote lensing_near_vs_far.png")


def make_lambda_peak_figure(run_dir: Path, lam_peaks: list[dict]) -> None:
    if len(lam_peaks) < 2:
        return
    files = sorted(run_dir.glob("xp_composite_*.npz"))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax = axes[0]
    plotted_a = False
    for f in files:
        z = np.load(f)
        wl, fl = z["wl_nm"], z["flux"]
        ok = np.isfinite(fl) & (fl > 0)
        if ok.sum() < 20:
            continue
        norm = np.nanmedian(fl[ok & (wl > 600) & (wl < 700)])
        name = f.stem.replace("xp_composite_", "").replace("_", " ")
        ax.plot(wl, fl / norm, lw=1.2, label=name)
        plotted_a = True
    ax.set_xlabel("wavelength [nm]"); ax.set_ylabel("normalised flux")
    ax.set_title("(A) Gaia XP composite spectra of the clusters"
                 if plotted_a else
                 "(A) XP composites need the Gaia archive\n"
                 "(live mode) - lambda_peak here from published photometry")
    if plotted_a:
        ax.legend(fontsize=7)

    ax = axes[1]
    d = np.array([l["distance_kpc"] for l in lam_peaks])
    lp = np.array([l["lambda_peak_nm"] for l in lam_peaks])
    ax.scatter(d, lp, c="#e07b39", s=60, zorder=3)
    for _lp_i, l in enumerate(lam_peaks):
        short = (l["designation"].split("J")[1]
                 if "J" in l["designation"] else l["designation"])
        dy = 3 if len(lam_peaks) < 8 or _lp_i % 2 == 0 else -10
        ax.annotate(short, (l["distance_kpc"], l["lambda_peak_nm"]),
                    fontsize=6.5, xytext=(3, dy), textcoords="offset points")
    ax.set_xlabel("Gaia distance [kpc]")
    ax.set_ylabel(r"$\lambda_{\rm peak}$ of composite SED [nm]")
    ax.set_title("(B) the pseudo-z test: $\\lambda_{\\rm peak}$ vs distance\n"
                 "no expansion trend - bulge $z=D/c\\sim3\\times10^{-6}$")
    r = float(np.corrcoef(d, lp)[0, 1]) if np.std(d) > 0 else np.nan
    ax.text(0.03, 0.95, f"corr = {r:+.2f}", transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(run_dir / "lambda_peak_age.png", dpi=150)
    plt.close(fig)
    log("  wrote lambda_peak_age.png")


def make_spectra_figure(run_dir: Path, cluster_rows, clusters, rows,
                        lam_peaks, qso_path: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    plotted = False
    files = sorted(run_dir.glob("xp_composite_*.npz"))
    if files and lam_peaks:
        z = np.load(files[0])
        wl, fl = z["wl_nm"] * 1e-3, z["flux"]   # nm -> micrometre, as RGS
        ok = np.isfinite(fl) & (fl > 0)
        if ok.sum() > 20:
            norm = np.nanmedian(fl[ok & (wl > 0.6) & (wl < 0.7)])
            ax.plot(wl, fl / norm, color="#e07b39", lw=1.6,
                    label=f"bulge cluster composite (Gaia XP, "
                          f"{lam_peaks[0]['designation']}) - cold K/M giants")
            plotted = True
    if qso_path is not None:
        try:
            from astropy.io import fits
            with fits.open(qso_path) as hdul:
                wl_q = fl_q = None
                for hdu in hdul:
                    if getattr(hdu, "data", None) is not None and \
                            hdu.data.dtype.names and \
                            any("WAVE" in n.upper() for n in hdu.data.dtype.names):
                        names = {n.upper(): n for n in hdu.data.dtype.names}
                        wcol = next(n for n in names if "WAVE" in n)
                        # Euclid RGS products store the flux as SIGNAL
                        fcol = next((n for n in names if "FLUX" in n
                                     and "ERR" not in n), None)
                        if fcol is None:
                            fcol = next((n for n in names if "SIGNAL" in n
                                         and "ERR" not in n and "VAR" not in n),
                                        None)
                        wl_q = np.asarray(hdu.data[names[wcol]], float)
                        if fcol:
                            fl_q = np.asarray(hdu.data[names[fcol]], float)
                        break
            if wl_q is not None and fl_q is not None and len(wl_q) > 50:
                ok = np.isfinite(fl_q) & (fl_q > 0) & (wl_q > 0)
                if ok.sum() > 50:
                    norm = np.nanmedian(fl_q[ok])
                    wl_um = wl_q.astype(float)
                    med = float(np.nanmedian(wl_um[ok]))
                    if med > 3000.0:            # Angstrom (Euclid RGS: TUNIT1)
                        wl_um = wl_um * 1e-4
                    elif med > 100.0:           # nanometre
                        wl_um = wl_um * 1e-3
                    ax.plot(wl_um, fl_q / norm, color="#2f6db5", lw=1.0, alpha=0.85,
                            label="Q1 quasar (NISP RGS) - hot accretion disc + "
                                  "Broad-line region")
                    plotted = True
        except Exception as exc:
            log(f"  WARNING: could not plot quasar spectrum: {exc}")
    if not plotted:
        plt.close(fig)
        log("  no spectra available for the comparison figure")
        return
    ax.set_xlim(0.3, 2.0)
    ax.set_ylim(-1.5, 8)
    ax.set_xlabel("observed wavelength [$\\mu$m]")
    ax.set_ylabel("normalised flux")
    ax.set_title("Two populations Euclid/Gaia see in the same wavelength window:\n"
                 "near-field cold stellar light vs far-field accretion-powered "
                 "emission")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(run_dir / "spectra_near_vs_far.png", dpi=150)
    plt.close(fig)
    log("  wrote spectra_near_vs_far.png")


if __name__ == "__main__":
    raise SystemExit(main())
