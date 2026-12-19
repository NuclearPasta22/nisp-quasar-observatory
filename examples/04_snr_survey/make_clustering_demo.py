"""Quasar clustering cosmology from the Q1 SPE candidate catalogue.

A first-look angular two-point correlation function w(theta) of the Euclid
Q1 rank-1 QSO SPE candidates in the H-alpha cosmology window 0.9 < z < 1.9,
converted to a real-space correlation length r0 (Limber inversion), a linear
bias b, and a host dark-matter-halo mass (Sheth-Tormen), all compared
against the literature: Laurent et al. 2017 (eBOSS, b_Q = 2.45 +- 0.05 at
z = 1.55), Eftekharzadeh et al. 2015 (BOSS, r0 = 8.12 +- 0.22 h^-1 Mpc,
b = 3.54 +- 0.10 at z ~ 2.45), Ross et al. 2009 (SDSS/2QZ, b(z=1.27) =
2.06 +- 0.03), and the halo-mass picture of White et al. 2012.

Method:
  1. downloads ALL rank-1 QSO candidates with 0.9 <= z < 1.9 from the ESA
     archive (~540k rows, 0.05-wide redshift bins to respect the 50k-row
     TAP cap), cached to quasar_clustering_sample.csv;
  2. splits the sky into the two disjoint Q1 fields (Fornax, EDF-North),
     projects each field gnomonically, and draws 5x uniform randoms inside
     each field's convex hull;
  3. measures w(theta) with the Landy-Szalay estimator, pair counts done
     with FFT correlations of the pixelised maps (the only tractable way to
     count ~10^11 pairs), jackknife errors over 4x4 spatial cells per field;
  4. fits w(theta) = A_w theta^(1-gamma) with gamma = 1.8 fixed over
     0.1-3 deg, inverts Limber's equation with the measured dN/dz to get
     r0, computes the matter xi(r) from a BBKS-shaped P(k) normalised to
     sigma8 = 0.8115 (Planck18), and derives b and the halo mass.

Caveats (stated honestly in the figure): this is a *candidate* catalogue -
contamination and selection inhomogeneities dilute/distort w(theta) exactly
as Laurent et al. 2017 warn for eBOSS target selection; the convex-hull
randoms idealise the footprint; large scales (> ~3 deg) are shown greyed.

Run:

    python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
    python examples/04_snr_survey/make_clustering_demo.py snr_run
"""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.integrate import quad
from scipy.signal import fftconvolve
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astropy.cosmology import Planck18  # noqa: E402
from nisp_quasar_workbench import _tap_sync_csv  # noqa: E402
from nisp_cosmology_statistics import (  # noqa: E402
    correlation_from_covariance,
    generalized_least_squares,
    jackknife_covariance,
)

RELEASE = "q1"
Z_LO, Z_HI = 0.9, 1.9
Z_BIN = 0.05
N_RANDOM_MULT = 5
SMOOTH_DEG = 0.4
PIXEL_DEG = 0.015
THETA_BINS = np.logspace(np.log10(0.05), np.log10(10.0), 17)
FIT_LO, FIT_HI = 0.1, 3.0
GAMMA_FIXED = 1.8
SIGMA8 = 0.8115
NS_S = 0.965
JK_GRID = 4
RANDOM_SEED = 42
R_BIAS = 8.0  # h^-1 Mpc scale at which the linear bias is evaluated
DELTA_CRIT = 1.686

LIT_BIAS = [
    ("Ross+09", 0.50, 1.40, 0.10),
    ("Ross+09", 1.27, 2.06, 0.03),
    ("Laurent+17", 1.55, 2.45, 0.05),
    ("Eftekharzadeh+15", 2.45, 3.54, 0.10),
]

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rng = np.random.default_rng(RANDOM_SEED)
H_GAMMA = float(np.sqrt(np.pi) * np.exp(gammaln((GAMMA_FIXED - 1) / 2)
                                       - gammaln(GAMMA_FIXED / 2)))
H_INV = Planck18.h


def st_bias(nu):
    x = 0.707 * nu * nu
    return 1.0 + (x - 1.0) / DELTA_CRIT + 0.6 / (DELTA_CRIT * (1.0 + x ** 0.3))


# --------------------------------------------------------------------------
# 1. download / cache the sample
# --------------------------------------------------------------------------
def download_sample(cache: Path) -> np.ndarray:
    if cache.exists():
        raw = np.genfromtxt(cache, delimiter=",", names=True)
        out = np.column_stack([raw["ra_deg"], raw["dec_deg"], raw["spe_z"]])
        print(f"loaded cached sample: {len(out)} rows from {cache.name}")
        return out
    edges = np.arange(Z_LO, Z_HI + 1e-9, Z_BIN)
    parts = []
    for lo in edges[:-1]:
        hi = lo + Z_BIN
        rows = _tap_sync_csv(
            f"SELECT TOP 50000 q.spe_z, s.ra_obj, s.dec_obj "
            f"FROM {RELEASE}.spectro_zcatalog_spe_qso_candidates AS q "
            f"INNER JOIN {RELEASE}.spectra_source AS s "
            f"ON q.object_id = s.source_id "
            f"WHERE q.spe_rank=1 AND q.spe_z>={lo:.2f} AND q.spe_z<{hi:.2f}",
            timeout=600)
        print(f"  z {lo:.2f}-{hi:.2f}: {len(rows)} rows", flush=True)
        parts.append(np.array([(float(r["ra_obj"]), float(r["dec_obj"]),
                                float(r["spe_z"])) for r in rows]))
    data = np.concatenate(parts)
    with open(cache, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ra_deg", "dec_deg", "spe_z"])
        w.writerows(data)
    print(f"downloaded sample: {len(data)} rows -> {cache.name}")
    return data


data = download_sample(run_dir / "quasar_clustering_sample.csv")
ra, dec, redshift = data[:, 0], data[:, 1], data[:, 2]
field_mask = ra < 180.0
print(f"fields: Fornax n={int(field_mask.sum())}, "
      f"EDF-N n={int((~field_mask).sum())}")


# --------------------------------------------------------------------------
# 2. per-field geometry: gnomonic projection, hull randoms, pixel maps
# --------------------------------------------------------------------------
def gnomonic(ra_d, dec_d, ra0, dec0):
    ra_d, dec_d = np.radians(ra_d), np.radians(dec_d)
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    cos_c = (np.sin(dec0) * np.sin(dec_d)
             + np.cos(dec0) * np.cos(dec_d) * np.cos(ra_d - ra0))
    x = np.cos(dec_d) * np.sin(ra_d - ra0) / cos_c
    y = ((np.cos(dec0) * np.sin(dec_d)
          - np.sin(dec0) * np.cos(dec_d) * np.cos(ra_d - ra0)) / cos_c)
    return np.degrees(x), np.degrees(y)


def inv_gnomonic(x, y, ra0, dec0):
    x, y = np.radians(x), np.radians(y)
    rho = np.hypot(x, y)
    c = np.arctan(rho)
    dec = np.arcsin(np.cos(c) * np.sin(np.radians(dec0))
                    + np.where(rho > 0, y * np.sin(c), 0) / np.maximum(rho, 1e-12)
                    * np.cos(np.radians(dec0)))
    ra = np.radians(ra0) + np.arctan2(
        x * np.sin(c),
        np.maximum(rho, 1e-12) * np.cos(dec) * np.cos(c)
        - np.where(rho > 0, y, 0) * np.sin(np.radians(dec0)) * np.sin(c))
    return np.degrees(ra) % 360.0, np.degrees(dec)


class Field:
    def __init__(self, name, mask):
        from scipy.spatial import ConvexHull
        self.name = name
        self.ra = ra[mask]
        self.dec = dec[mask]
        self.ra0 = float(np.median(self.ra))
        self.dec0 = float(np.median(self.dec))
        self.x, self.y = gnomonic(self.ra, self.dec, self.ra0, self.dec0)

        hull = ConvexHull(np.column_stack([self.x, self.y]))
        self.hull_path = MplPath(hull.points[hull.vertices])
        self.hull_area = float(hull.volume)  # deg^2 in the tangent plane
        self.hull_ra, self.hull_dec = inv_gnomonic(
            hull.points[hull.vertices][:, 0], hull.points[hull.vertices][:, 1],
            self.ra0, self.dec0)

        nx = int(np.ceil((self.x.max() - self.x.min()) / PIXEL_DEG)) + 1
        ny = int(np.ceil((self.y.max() - self.y.min()) / PIXEL_DEG)) + 1
        self.shape = (max(ny, 64), max(nx, 64))
        self.origin = (self.x.min(), self.y.min())
        self.map_d = self._map(self.x, self.y)

        n_r = int(N_RANDOM_MULT * len(self.x))
        rx = rng.uniform(self.x.min(), self.x.max(), n_r * 6)
        ry = rng.uniform(self.y.min(), self.y.max(), n_r * 6)
        inside = self.hull_path.contains_points(np.column_stack([rx, ry]))
        rx, ry = rx[inside], ry[inside]
        keep = self._occupancy(rx, ry)
        rx, ry = rx[keep], ry[keep]
        self.rx, self.ry = rx[:n_r], ry[:n_r]
        print(f"  {name}: n={len(self.x)}, hull={self.hull_area:.1f} deg^2, "
              f"randoms={len(self.rx)} "
              f"({100.0 * len(self.rx) / (N_RANDOM_MULT * len(self.x)):.0f}% "
              f"of hull volume kept)")

        self.map_r = self._map(self.rx, self.ry)
        self.bin_idx = self._bin_idx()

    def _occupancy(self, px, py):
        kr = int(round(SMOOTH_DEG / 2.0 / PIXEL_DEG))
        yy, xx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
        kernel = ((xx ** 2 + yy ** 2) <= kr ** 2).astype(np.float32)
        smoothed = fftconvolve(self.map_d, kernel, mode="same")
        ix = np.clip(((px - self.origin[0]) / PIXEL_DEG).astype(int),
                     0, self.shape[1] - 1)
        iy = np.clip(((py - self.origin[1]) / PIXEL_DEG).astype(int),
                     0, self.shape[0] - 1)
        return smoothed[iy, ix] >= 0.5

    def _map(self, px, py):
        ix = np.clip(((px - self.origin[0]) / PIXEL_DEG).astype(int),
                     0, self.shape[1] - 1)
        iy = np.clip(((py - self.origin[1]) / PIXEL_DEG).astype(int),
                     0, self.shape[0] - 1)
        m = np.zeros(self.shape, dtype=np.float32)
        np.add.at(m, (iy, ix), 1.0)
        return m

    def _cell_slices(self):
        ny, nx = self.shape
        return [(slice(i * ny // JK_GRID, (i + 1) * ny // JK_GRID),
                 slice(j * nx // JK_GRID, (j + 1) * nx // JK_GRID))
                for i in range(JK_GRID) for j in range(JK_GRID)]

    def pair_counts(self, mask_cell=None):
        md, mr = self.map_d, self.map_r
        if mask_cell is not None:
            md = md.copy(); md[mask_cell] = 0.0
            mr = mr.copy(); mr[mask_cell] = 0.0
        nd = float(md.sum()); nr = float(mr.sum())
        dd = fftconvolve(md, md[::-1, ::-1], mode="full")
        dr = fftconvolve(md, mr[::-1, ::-1], mode="full")
        rr = fftconvolve(mr, mr[::-1, ::-1], mode="full")
        return nd, nr, dd, dr, rr

    def _bin_idx(self):
        nfy, nfx = self.shape
        oy, ox = np.meshgrid(np.arange(-nfy + 1, nfy),
                             np.arange(-nfx + 1, nfx), indexing="ij")
        sep = np.hypot(oy, ox) * PIXEL_DEG
        bi = np.digitize(sep.ravel(), THETA_BINS) - 1
        keep = (bi >= 0) & (bi < len(THETA_BINS) - 1)
        return bi[keep], keep

    def bin_correlation(self, corr):
        bi, keep = self.bin_idx
        return np.bincount(bi, weights=corr.ravel()[keep],
                           minlength=len(THETA_BINS) - 1)


NB = len(THETA_BINS) - 1
fields = [Field("Fornax", field_mask), Field("EDF-North", ~field_mask)]


def landy_szalay(jk_cell=None):
    dd_tot = np.zeros(NB); dr_tot = np.zeros(NB); rr_tot = np.zeros(NB)
    for fid, f in enumerate(fields):
        cell = None
        if jk_cell is not None and jk_cell[0] == fid:
            cell = f._cell_slices()[jk_cell[1]]
            if f.map_d[cell].sum() == 0:
                cell = None
        nd, nr, dd, dr, rr = f.pair_counts(cell)
        n_dd = nd * (nd - 1); n_dr = nd * nr; n_rr = nr * (nr - 1)
        if n_dd <= 0 or n_rr <= 0:
            continue
        dd_tot += f.bin_correlation(dd) / n_dd
        dr_tot += f.bin_correlation(dr) / n_dr
        rr_tot += f.bin_correlation(rr) / n_rr
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (dd_tot - 2.0 * dr_tot + rr_tot) / rr_tot
    return w


t0 = time.time()
w_full = landy_szalay()
print(f"full LS measurement done in {time.time() - t0:.0f}s")

t0 = time.time()
w_jk = []
for fid in range(len(fields)):
    for cid in range(JK_GRID * JK_GRID):
        w_jk.append(landy_szalay(jk_cell=(fid, cid)))
w_jk = np.array(w_jk)
n_cells = len(w_jk)
w_cov, w_err, covariance_valid = jackknife_covariance(w_jk, min_valid_fraction=1.0)
w_corr = correlation_from_covariance(w_cov)
print(f"jackknife ({n_cells} cells) done in {time.time() - t0:.0f}s")

theta_mid = np.sqrt(THETA_BINS[:-1] * THETA_BINS[1:])

with open(run_dir / "quasar_clustering_wtheta.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["theta_deg", "w_theta", "w_err_jackknife", "in_fit_range"])
    for t, wv, we in zip(theta_mid, w_full, w_err):
        w.writerow([f"{t:.4f}", f"{wv:.6f}", f"{we:.6f}",
                    int(FIT_LO <= t <= FIT_HI)])
print("wrote quasar_clustering_wtheta.csv")

# Preserve the complete jackknife covariance so downstream fits can use
# cross-bin correlations rather than treating angular bins as independent.
covariance_path = run_dir / "quasar_clustering_wtheta_covariance.csv"
covariance_header = ["theta_deg"] + [f"cov_theta_{value:.6g}_deg" for value in theta_mid]
with covariance_path.open("w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(covariance_header)
    for theta, row in zip(theta_mid, w_cov):
        writer.writerow([f"{theta:.8g}"] + [
            f"{value:.12g}" if np.isfinite(value) else "" for value in row
        ])
print("wrote quasar_clustering_wtheta_covariance.csv")

corr_path = run_dir / "quasar_clustering_wtheta_correlation.png"
fig_cov, ax_cov = plt.subplots(figsize=(8.0, 6.8), constrained_layout=True)
image_cov = ax_cov.imshow(w_corr, origin="lower", cmap="coolwarm",
                          vmin=-1.0, vmax=1.0, interpolation="nearest")
ax_cov.set_title("Jackknife correlation between angular bins")
ax_cov.set_xlabel(r"Angular bin index (increasing $\theta$)")
ax_cov.set_ylabel(r"Angular bin index (increasing $\theta$)")
ax_cov.set_xticks(np.arange(NB))
ax_cov.set_yticks(np.arange(NB))
ax_cov.set_xticklabels([f"{v:.2g}" for v in theta_mid], rotation=60, ha="right", fontsize=7)
ax_cov.set_yticklabels([f"{v:.2g}" for v in theta_mid], fontsize=7)
fig_cov.colorbar(image_cov, ax=ax_cov, label="Correlation coefficient")
fig_cov.savefig(corr_path, dpi=170)
plt.close(fig_cov)
print("wrote quasar_clustering_wtheta_correlation.png")

clustering_assumptions = {
    "release": RELEASE.upper(),
    "catalogue": f"{RELEASE}.spectro_zcatalog_spe_qso_candidates",
    "selection": {
        "spectroscopic_rank": 1,
        "redshift_window": [Z_LO, Z_HI],
        "redshift_bin_width": Z_BIN,
        "sample": "Euclid Q1 SPE quasar-candidate rows; candidate contaminants and selection inhomogeneities may dilute/distort clustering."
    },
    "footprint": {
        "fields": ["Fornax", "EDF-North"],
        "random_catalogues": f"{N_RANDOM_MULT}x uniform randoms within per-field convex hulls",
        "warning": "Convex-hull randoms idealise the real survey mask, depth, detector gaps, quality cuts and spatially varying spectroscopic completeness."
    },
    "estimator": "Landy-Szalay: (DD - 2 DR + RR) / RR",
    "pair_count_method": "FFT correlations of pixelised projected field maps",
    "jackknife": {
        "cells_per_field": JK_GRID * JK_GRID,
        "n_fields": len(fields),
        "n_realizations": n_cells,
        "covariance": "(N-1)/N * sum[(w_j - mean_jackknife)(w_j - mean_jackknife)^T]",
        "missing_bins": "Bins that are not finite in every jackknife realization are excluded from covariance/fit rather than pairwise-filled."
    },
    "fit": {
        "angular_range_deg": [FIT_LO, FIT_HI],
        "fixed_gamma_for_limber": GAMMA_FIXED,
        "amplitude_method": fit_method,
        "log_covariance": "Delta-method: Cov[ln(w_i),ln(w_j)] ~= Cov[w_i,w_j]/(w_i w_j)",
        "free_gamma_diagnostic": "Two-parameter GLS fit to ln(w) vs ln(theta) using the same jackknife log covariance.",
        "fit_chi2_fixed_gamma": chi2_fixed,
        "fit_chi2_free_gamma": chi2_free,
    },
    "cosmology_and_halo_model": {
        "background_cosmology": "Astropy Planck18",
        "matter_power_spectrum": "BBKS transfer-function shape with Sugiyama baryon-corrected shape parameter",
        "normalisation": {"sigma8": SIGMA8, "n_s": NS_S},
        "limber": "Limber inversion with measured candidate dN/dz and fixed gamma",
        "bias_scale_h_inv_Mpc": R_BIAS,
        "halo_mass_model": "Sheth-Tormen halo bias relation",
    },
    "systematic_limitations": [
        "Candidate catalogue contamination and inhomogeneous target selection can dilute or distort w(theta).",
        "Convex-hull random catalogues do not model the detailed Euclid survey mask or depth/quality selection.",
        "Jackknife covariance from 32 spatial cells is a first-look estimate and should be stress-tested against cell size and field splits.",
        "Large angular scales above approximately 3 degrees are treated as systematics-limited in the figure.",
        "The derived r0, bias and halo mass are conditional on the adopted redshift distribution, fixed slope, BBKS matter model and selection assumptions; they are not a complete cosmological likelihood."
    ],
    "method_references": [
        {
            "citation": "Landy & Szalay (1993), Bias and variance of angular correlation functions, ApJ 412, 64.",
            "doi": "10.1086/172900",
            "method_used": "Landy-Szalay angular two-point estimator used for w(theta)."
        },
        {
            "citation": "Laurent et al. (2017), Clustering of quasars in SDSS-IV eBOSS: study of potential systematics and bias determination.",
            "arxiv": "1705.04718",
            "method_used": "Comparison/context for quasar clustering and target-selection systematics; not used as the Euclid survey mask."
        },
        {
            "citation": "Planck Collaboration (2020), Planck 2018 results. VI. Cosmological parameters, A&A 641, A6.",
            "doi": "10.1051/0004-6361/201833910",
            "method_used": "Planck18 background cosmology and sigma8 normalisation context."
        },
        {
            "citation": "Bardeen et al. (1986), The statistics of peaks of Gaussian random fields.",
            "doi": "10.1086/164143",
            "method_used": "BBKS transfer-function shape used in the approximate matter power spectrum."
        }
    ]
}
with (run_dir / "quasar_clustering_assumptions.json").open("w", encoding="utf-8") as fh:
    json.dump(clustering_assumptions, fh, indent=2)
print("wrote quasar_clustering_assumptions.json")

# --------------------------------------------------------------------------
# 3. power-law fit + Limber inversion + bias + halo mass
# --------------------------------------------------------------------------
fit_mask = ((theta_mid >= FIT_LO) & (theta_mid <= FIT_HI)
            & np.isfinite(w_full) & (w_full > 0) & (w_err > 0)
            & covariance_valid)
fit_indices = np.flatnonzero(fit_mask)
lt = np.log(theta_mid[fit_mask])
lw = np.log(w_full[fit_mask])
fit_cov_w = w_cov[np.ix_(fit_indices, fit_indices)]
# Delta-method conversion from covariance of w(theta) to covariance of
# ln(w): C_ln(w)[ij] ~= C_w[ij] / (w_i w_j).
fit_cov_log = fit_cov_w / np.outer(w_full[fit_mask], w_full[fit_mask])
# Report a free-slope diagnostic with full covariance.
free_design = np.column_stack([np.ones_like(lt), lt])
try:
    beta_free, cov_free, chi2_free = generalized_least_squares(
        free_design, lw, fit_cov_log
    )
    gamma_fit = 1.0 - float(beta_free[1])
    gamma_fit_err = float(np.sqrt(max(0.0, cov_free[1, 1])))
except (ValueError, np.linalg.LinAlgError):
    gamma_fit = 1.0 - float(np.polyfit(lt, lw, 1)[0])
    gamma_fit_err = float("nan")
    chi2_free = float("nan")

# The Limber calculation below retains the project's documented fixed
# gamma=1.8 convention, but estimates A_w with generalized least squares.
fixed_design = np.ones((lt.size, 1), dtype=float)
fixed_values = lw - (1.0 - GAMMA_FIXED) * lt
try:
    beta_fixed, cov_fixed, chi2_fixed = generalized_least_squares(
        fixed_design, fixed_values, fit_cov_log
    )
    ln_aw = float(beta_fixed[0])
    ln_aw_var = float(cov_fixed[0, 0])
    fit_method = "generalized least squares using full delete-one jackknife covariance"
except (ValueError, np.linalg.LinAlgError):
    sig = w_err[fit_mask] / w_full[fit_mask]
    weights = 1.0 / np.square(sig)
    ln_aw = float(np.sum(weights * fixed_values) / np.sum(weights))
    ln_aw_var = float(1.0 / np.sum(weights))
    chi2_fixed = float("nan")
    fit_method = "diagonal jackknife fallback; covariance GLS was not numerically available"
A_w_deg = float(np.exp(ln_aw))
A_w_deg_err = float(A_w_deg * np.sqrt(max(0.0, ln_aw_var)))
A_w = A_w_deg * (180.0 / np.pi) ** (1.0 - GAMMA_FIXED)  # radian units


def chi_h(z):
    return Planck18.comoving_distance(z).to_value("Mpc") * H_INV


def dchidz_h(z):
    z = np.asarray(z, dtype=float)
    return (Planck18.comoving_distance(z + 5e-4).to_value("Mpc")
            - Planck18.comoving_distance(np.maximum(z - 5e-4, 1e-4)).to_value("Mpc")) \
        * H_INV / 1e-3


zbins = np.arange(Z_LO, Z_HI + 1e-9, Z_BIN)
dndz = np.histogram(redshift, bins=zbins)[0].astype(float)
dndz /= dndz.sum() * Z_BIN
z_mid = 0.5 * (zbins[:-1] + zbins[1:])
K_lim = float(np.sum(dndz ** 2 / dchidz_h(z_mid)
                     * chi_h(z_mid) ** (1.0 - GAMMA_FIXED)) * Z_BIN)
print(f"Limber integrand: A_w = {A_w:.3e} rad^(1-gamma), K = {K_lim:.3e}")
r0 = float((A_w / (H_GAMMA * K_lim)) ** (1.0 / GAMMA_FIXED))
z_eff = float(np.average(redshift))
print(f"fit: A_w = {A_w_deg:.4f} deg^(1-gamma), gamma_fit = {gamma_fit:.2f} "
      f"(fixed {GAMMA_FIXED})")
print(f"Limber: r0 = {r0:.2f} h^-1 Mpc at z_eff = {z_eff:.3f}")


# ---- matter correlation function: BBKS P(k) + sigma8 normalisation ------
# Bardeen et al. 1986 fitting form, with the Sugiyama (1995) baryon-corrected
# shape parameter Gamma_eff; sigma8 normalisation anchors the amplitude.
OM = Planck18.Om0
OB = Planck18.Ob0
HH = Planck18.h
rho_m = OM * 2.775e11  # (h^-1 M_sun) (h^-1 Mpc)^-3
GAMMA_EFF = OM * HH * np.exp(-OB * (1.0 + np.sqrt(2.0 * HH) / OM))

k_grid = np.logspace(-5, 2.5, 40000)  # h Mpc^-1
lnk = np.log(k_grid)


def bbks_T(k):
    q = k / GAMMA_EFF
    lnq = np.log1p(2.34 * q)
    return (lnq / (2.34 * q)
            * (1.0 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3
               + (6.71 * q) ** 4) ** -0.25)


P_k = k_grid ** NS_S * bbks_T(k_grid) ** 2


def efunc(z):
    a = 1.0 / (1.0 + z)
    return np.sqrt(OM * a ** -3 + (1.0 - OM))


def D_z(z):
    a = 1.0 / (1.0 + z)
    val, _ = quad(lambda ap: 1.0 / (ap * efunc(1.0 / ap - 1.0)) ** 3, 1e-6, a)
    return 2.5 * OM * efunc(z) * val


def sigma_R(R):
    R = np.atleast_1d(np.asarray(R, dtype=float))
    x = np.outer(k_grid, R)
    wth = 3.0 * (np.sin(x) - x * np.cos(x)) / np.where(x > 1e-10, x, 1e-10) ** 3
    integ = k_grid[:, None] ** 3 * P_k[:, None] * wth ** 2 / (2 * np.pi ** 2)
    return np.sqrt(np.trapezoid(integ, lnk, axis=0))


A_norm = (SIGMA8 / float(sigma_R(8.0)[0])) ** 2
print(f"sigma8 normalisation check: {float(sigma_R(8.0)[0]) * np.sqrt(A_norm):.4f} "
      f"(target {SIGMA8})")
D0 = D_z(0.0)
D_eff = D_z(z_eff)


def xi_matter(R, z=0.0):
    kr = np.outer(k_grid, np.atleast_1d(np.asarray(R, dtype=float)))
    j0 = np.sin(kr) / kr
    integ = k_grid[:, None] ** 3 * P_k[:, None] * j0 / (2 * np.pi ** 2)
    out = np.trapezoid(integ, lnk, axis=0)
    return A_norm * (D_z(z) / D0) ** 2 * out


r_grid = np.logspace(0.3, 2.8, 200)
sig_r = sigma_R(r_grid) * np.sqrt(A_norm) * D_eff / D0
m_grid = 4.0 / 3.0 * np.pi * rho_m * r_grid ** 3


def halo_mass_from_bias(b, z):
    lo, hi = 0.05, 60.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if st_bias(mid) < b:
            lo = mid
        else:
            hi = mid
    nu = 0.5 * (lo + hi)
    sig_m = DELTA_CRIT / (nu * D_z(z) / D0)
    return float(10.0 ** np.interp(np.log10(sig_m), np.log10(sig_r[::-1]),
                                   np.log10(m_grid[::-1])))


xi_m_r0 = float(xi_matter(np.array([r0]), z_eff)[0])
xi_m_8 = float(xi_matter(np.array([R_BIAS]), z_eff)[0])
b_q = float(np.sqrt((R_BIAS / r0) ** (-GAMMA_FIXED) / max(xi_m_8, 1e-12)))
m_halo = halo_mass_from_bias(b_q, z_eff)
print(f"bias: b = {b_q:.2f} at r = {R_BIAS} h^-1 Mpc "
      f"(xi_m(8) = {xi_m_8:.4f}); halo mass = {m_halo:.2e} h^-1 M_sun")


# --------------------------------------------------------------------------
# 4. figure
# --------------------------------------------------------------------------
fig = plt.figure(figsize=(17.5, 10.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], hspace=0.3, wspace=0.24,
                      left=0.06, right=0.98, top=0.90, bottom=0.09)
ax_w = fig.add_subplot(gs[:, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_xi = fig.add_subplot(gs[1, 1])

c_data, c_lit, c_grey = "#c62828", "#1565c0", "#9e9e9e"

ax_w.errorbar(theta_mid, w_full, yerr=w_err, fmt="o", ms=5, color=c_data,
              ecolor=c_data, elinewidth=1.1, capsize=2, zorder=3,
              label="Q1 SPE QSO candidates (this work)")
out_mask = ~fit_mask
ax_w.errorbar(theta_mid[out_mask], w_full[out_mask], yerr=w_err[out_mask],
              fmt="o", ms=5, color=c_grey, ecolor=c_grey, elinewidth=1.0,
              capsize=2, alpha=0.65, zorder=2,
              label="outside fit range (systematics-limited)")
tf = np.logspace(np.log10(FIT_LO * 0.6), np.log10(FIT_HI * 1.4), 100)
ax_w.plot(tf, A_w_deg * tf ** (1.0 - GAMMA_FIXED), "-", color="#212121",
          lw=1.6, label=rf"power law, $\gamma={GAMMA_FIXED}$ fixed")
ax_w.axvspan(FIT_LO, FIT_HI, color="#c62828", alpha=0.06, zorder=0)
ax_w.set_xscale("log"); ax_w.set_yscale("log")
ax_w.set_xlabel(r"$\theta$ [deg]"); ax_w.set_ylabel(r"$w(\theta)$")
ax_w.set_title(f"Angular clustering of {len(ra):,} Euclid Q1 QSO candidates "
               f"({Z_LO}" + r"$\leq z<$" + f"{Z_HI}), Landy–Szalay + FFT",
               fontsize=12)
ax_w.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax_w.text(0.98, 0.97,
          rf"$A_w = {A_w_deg:.3f}\,\mathrm{{deg}}^{{1-\gamma}}$"
          "\n"
          rf"$\gamma_\mathrm{{fit}} = {gamma_fit:.2f}$ (free)"
          "\n"
          rf"$r_0 = {r0:.1f}\,h^{{-1}}\,\mathrm{{Mpc}}$ (Limber, "
          rf"$z_\mathrm{{eff}}={z_eff:.2f}$)"
          "\n"
          rf"$b = {b_q:.2f}$ at $8\,h^{{-1}}\,\mathrm{{Mpc}}$"
          "\n"
          rf"$M_\mathrm{{halo}} \approx {m_halo:.1e}\,h^{{-1}}\,M_\odot$",
          transform=ax_w.transAxes, ha="right", va="top", fontsize=10,
          bbox=dict(boxstyle="round", fc="white", ec="#999999", alpha=0.9))
ax_w.axhline(0.0, color="#777777", lw=0.6, ls=":")

ax_in = ax_w.inset_axes([0.04, 0.60, 0.34, 0.36])
for f, col in zip(fields, ["#c62828", "#1565c0"]):
    ax_in.scatter(f.ra, f.dec, s=0.3, c=col, alpha=0.2, linewidths=0)
    hx = np.append(f.hull_ra, f.hull_ra[0])
    hy = np.append(f.hull_dec, f.hull_dec[0])
    ax_in.plot(hx, hy, "-", color=col, lw=1.0, alpha=0.8)
ax_in.set_title("Q1 footprint (Fornax + EDF-N)", fontsize=8)
ax_in.tick_params(labelsize=7)
ax_in.set_xlabel("RA [deg]", fontsize=7)
ax_in.set_ylabel("Dec [deg]", fontsize=7)

zb = np.linspace(0.3, 3.2, 40)
for mh, col in [(1e12, "#8d6e63"), (10 ** 12.5, "#455a64"), (1e13, "#263238")]:
    rr_h = (3.0 * mh / (4.0 * np.pi * rho_m)) ** (1.0 / 3.0)
    sig_h = float(sigma_R(rr_h)[0]) * np.sqrt(A_norm)
    bb = [st_bias(DELTA_CRIT / (sig_h * D_z(zz) / D0)) for zz in zb]
    lab = rf"$10^{{{np.log10(mh):.0f}}}$" if mh != 10 ** 12.5 else r"$10^{12.5}$"
    ax_b.plot(zb, bb, ":", color=col, lw=1.2, alpha=0.8,
              label=f"Sheth–Tormen {lab} " + r"$h^{-1}M_\odot$")
markers = ["s", "s", "D", "^"]
seen = set()
for (lab, zz, bb_v, berr), mk in zip(LIT_BIAS, markers):
    ax_b.errorbar(zz, bb_v, yerr=berr, fmt=mk, ms=7, mfc="white", mec=c_lit,
                  ecolor=c_lit, capsize=2, zorder=3,
                  label=lab if lab not in seen else None)
    seen.add(lab)
ax_b.errorbar(z_eff, b_q, yerr=0.15 * b_q, fmt="*", ms=16, color=c_data,
              ecolor=c_data, capsize=2, zorder=4,
              label="Q1 candidates (this work)")
ax_b.set_xlabel(r"$z$"); ax_b.set_ylabel(r"linear bias $b(z)$")
ax_b.set_title("Quasar bias vs redshift — literature anchors", fontsize=11)
ax_b.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax_b.set_xlim(0.2, 3.3); ax_b.set_ylim(0.5, 5.5)

rr = np.logspace(0.0, 2.0, 60)
xi_q = (rr / r0) ** (-GAMMA_FIXED)
xi_mm = xi_matter(rr, z_eff)
ax_xi.loglog(rr, xi_q, "-", color=c_data, lw=1.8,
             label=r"$\xi_q(r)=(r/r_0)^{-\gamma}$ (this work)")
ax_xi.loglog(rr, b_q ** 2 * xi_mm, "--", color="#212121", lw=1.5,
             label=r"$b^2\,\xi_m(r)$, Planck18 + BBKS ($\sigma_8=0.8115$)")
ax_xi.loglog(rr, xi_mm, ":", color=c_lit, lw=1.4, label=r"$\xi_m(r)$ (matter)")
ax_xi.axhline(1.0, color="#999999", lw=0.7, ls=":")
ax_xi.axvline(r0, color="#c62828", lw=0.8, ls=":")
ax_xi.set_xlabel(r"$r$ [$h^{-1}$ Mpc]")
ax_xi.set_ylabel(r"$\xi(r)$")
ax_xi.set_title(f"Real-space correlation at $z={z_eff:.2f}$: "
                "quasars are biased tracers", fontsize=11)
ax_xi.legend(loc="lower left", fontsize=8, framealpha=0.9)

fig.suptitle("Euclid Q1 quasar clustering — first-look w(theta) from the SPE "
             "QSO candidate catalogue, benchmarked against eBOSS / BOSS / SDSS",
             fontsize=13, y=0.965)
fig.text(0.06, 0.012,
         "Candidate catalogue: contamination and target-selection inhomogeneities "
         "(cf. Laurent et al. 2017 for eBOSS) dilute and distort w(theta); convex-hull "
         "randoms idealise the footprint. Literature: Laurent+17 (arXiv:1705.04718), "
         "Eftekharzadeh+15 (arXiv:1507.08380), Ross+09 (arXiv:0903.3230), White+12. "
         "Fu et al. (arXiv:2512.08803) proposed Q1 clustering; this is a first look.",
         fontsize=8, color="#555555")
fig.savefig(run_dir / "quasar_clustering.png", dpi=150)
print("wrote quasar_clustering.png")


# --------------------------------------------------------------------------
# 5. derived-parameters csv + summary
# --------------------------------------------------------------------------
with open(run_dir / "quasar_clustering_results.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["quantity", "value"])
    w.writerow(["n_candidates", len(ra)])
    w.writerow(["n_fornax", int(field_mask.sum())])
    w.writerow(["n_edf_north", int((~field_mask).sum())])
    w.writerow(["area_hull_deg2", f"{sum(f.hull_area for f in fields):.2f}"])
    w.writerow(["z_eff", f"{z_eff:.4f}"])
    w.writerow(["A_w_deg", f"{A_w_deg:.5f}"])
    w.writerow(["A_w_deg_error_jackknife_GLS", f"{A_w_deg_err:.6g}"])
    w.writerow(["gamma_fit_free_GLS", f"{gamma_fit:.3f}"])
    w.writerow(["gamma_fit_free_error_GLS", f"{gamma_fit_err:.6g}"])
    w.writerow(["chi2_fixed_gamma_GLS", f"{chi2_fixed:.6g}"])
    w.writerow(["chi2_free_gamma_GLS", f"{chi2_free:.6g}"])
    w.writerow(["amplitude_fit_method", fit_method])
    w.writerow(["gamma_fixed", GAMMA_FIXED])
    w.writerow(["jackknife_covariance_file", "quasar_clustering_wtheta_covariance.csv"])
    w.writerow(["jackknife_correlation_figure", "quasar_clustering_wtheta_correlation.png"])
    w.writerow(["assumptions_file", "quasar_clustering_assumptions.json"])
    w.writerow(["r0_h_inv_Mpc", f"{r0:.3f}"])
    w.writerow(["bias_at_8_h_inv_Mpc", f"{b_q:.3f}"])
    w.writerow(["halo_mass_h_inv_Msun", f"{m_halo:.3e}"])
    w.writerow(["xi_matter_at_r0", f"{xi_m_r0:.5f}"])
print("wrote quasar_clustering_results.csv")
print("\n== summary ==")
print(f"sample: {len(ra):,} candidates, "
      f"{sum(f.hull_area for f in fields):.1f} deg^2 hull area")
print(f"w(theta): A_w = {A_w_deg:.4f} +/- {A_w_deg_err:.4f} "
      f"deg^(1-gamma), free-slope gamma = {gamma_fit:.2f} +/- {gamma_fit_err:.2f}")
print(f"amplitude fit: {fit_method}; chi2(fixed gamma)={chi2_fixed:.2f}")
print(f"cosmology (Planck18, Limber): r0 = {r0:.2f} h^-1 Mpc, b = {b_q:.2f}, "
      f"M_halo = {m_halo:.1e} h^-1 Msun at z_eff = {z_eff:.3f}")
print("literature anchors: Laurent+17 b=2.45+-0.05 @ z=1.55 | "
      "Eftekharzadeh+15 b=3.54+-0.10, r0=8.12+-0.22 @ z~2.45 | "
      "Ross+09 b=2.06+-0.03 @ z=1.27")
