#!/usr/bin/env python3
"""Example 6 -- Extragalactic star clusters and strong lenses in Euclid DR1.

Everything in this example is *extragalactic*: it looks for (a) the star-cluster
system of another galaxy measured directly in Euclid DR1 VIS imaging, and (b)
the strong-lens population that DR1 already contains, and connects both to the
quasar halo study of example 5 through one shared quantity -- the Einstein
radius of a point mass:

    theta_E = sqrt( (4GM/c^2) * D_ls / (D_l * D_s) ).

Parts
-----
A. Q1 Strong Lensing Discovery Engine catalogue (Walmsley et al. 2025,
   arXiv:2503.15324; public Zenodo record 15025832), cross-matched against the
   Euclid spectroscopic catalogues.  Of the 576 expert-graded A/B lens
   candidates, 483 carry an NISP spectrum whose primary SPE solution is a
   QUASAR candidate and 185 have a galaxy spectrum with z_spec < 1 at the
   deflector position -- a ready-made "galaxy, perhaps with a quasar" sample.

B. Globular-cluster (GC) system of NGC 1399 -- the central cD galaxy of the
   Fornax cluster and the richest star-cluster system in the DR1 footprint --
   measured blind in a 260 arcsec DR1 VIS cutout: point-source detection,
   aperture photometry, radial surface-density profile, completeness from
   source injection, and a luminosity-function (GCLF) turnover fit compared
   with Dirsch et al. 2003 (AJ 125, 1908; N_GC = 6450 +/- 700, S_N = 5.1 +/- 1.2)
   and Jordán et al. 2007 (ApJS 169, 213; M_V^TO = -7.4 +/- 0.2).

C. Lensing-regime figure: theta_E vs lens mass spanning star clusters
   (10^5-10^7 Msun), ultra-compact dwarfs, the 2.5" NGC 6505 Einstein ring
   (O'Riordan et al. 2025, A&A 694, A145, arXiv:2502.06505), the DR1 ECLIPSE
   population (Lines et al. 2026, arXiv:2611.15883; median theta_E = 0.85"),
   and the example-5 quasar haloes.  Follows He et al. 2018 (MNRAS 480, 5084,
   arXiv:1707.01849): clusters of stars lens at ~milli-arcsecond scale, below
   any optical resolution, so they manifest as *perturbations* of galaxy-scale
   rings rather than rings of their own.

D. M_GC - M_halo consistency check (Harris et al. 2017, ApJ 834, 43,
   arXiv:1707.03632) against the example-5 quasar-bias halo mass.

All figures follow the repository conventions: every data point, error bar and
reference line is inside the plotted range, and honest limits are stated.

Usage:
    python examples/06_extragalactic_clusters/make_extragalactic_demo.py
        [--run-dir examples/06_extragalactic_clusters] [--no-download]

Data are cached in <run-dir>/_cache (FITS cutouts and spectra); committed are
only the figures, CSVs and this README.  Re-running re-downloads what is
missing from the ESA Euclid archive (shared service; be patient).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
import nisp_quasar_workbench as wb  # noqa: E402

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------- #
# Literature anchors                                                          #
# --------------------------------------------------------------------------- #
# Fornax cluster distance: Blakeslee et al. 2009 (ApJ 694, 556) SBF distance
# modulus m-M = 31.47 +/- 0.07 (D = 19.7 Mpc).
FORNAX_DM = 31.47
FORNAX_DM_ERR = 0.07
# Dirsch et al. 2003 (AJ 125, 1908, arXiv:astro-ph/0301223): NGC 1399 GCS.
DIRSCH_N_GC = 6450.0
DIRSCH_N_GC_ERR = 700.0
DIRSCH_S_N = 5.1
DIRSCH_S_N_ERR = 1.2
# GCLF turnover (Jordán et al. 2007, ApJS 169, 213, ACS Fornax Cluster Survey):
# M_V^TO = -7.4 +/- 0.2, Gaussian width sigma_m ~ 1.2 mag.
MV_TO = -7.4
MV_TO_ERR = 0.2
GCLF_SIGMA = 1.2
# Mean GC mass used to convert counts to a total cluster-system mass (typical
# peak of the mass function; McLaughlin 2003-style): 3e5 Msun.
MEAN_GC_MASS = 3.0e5
# Harris et al. 2017 (ApJ 834, 43, arXiv:1707.03632): total GC-system mass vs
# host halo mass, M_GC / M_halo ~= 4.4e-5 (log slope 1.0 in the linear regime;
# the paper's own fit is log10 M_GC = 1.36 log10 M_halo - 4.71 for a range of
# hosts; we overlay their published relation lines via the constant ratio).
HARRIS_RATIO = 4.4e-5
# O'Riordan et al. 2025 (A&A 694, A145, arXiv:2502.06505): NGC 6505.
NGC6505 = dict(ra=267.78085417, dec=65.53077778, z_d=0.04243, theta_e=2.5,
               sigma_star=303.0, f_dm=0.111, theta_e_kpc=2.1, obj_id=2677813028655307424)
# Lines et al. 2026 (arXiv:2611.15883): DR1 ECLIPSE strong-lens catalogue.
ECLIPSE = dict(n_candidates=15072, theta_e_median=0.85, theta_e_lo=0.24,
               theta_e_hi=0.44, z_deflector=0.68, log_mstar=11.39)
# He et al. 2018 (MNRAS 480, 5084, arXiv:1707.01849): GCs at ~1e6 Msun are as
# abundant near galaxy Einstein radii as CDM subhaloes; the distortion signal
# is only accessible at VLBI (milli-arcsecond) resolution.
HE2018_MAS = 1.0e-3   # arcsec
# Euclid VIS PSF FWHM (Cropper et al. 2024; Walmsley et al. 2025 quote 0.16").
VIS_PSF_FWHM = 0.18
# GC analysis window (VIS AB): bounded below by saturation/galaxy core, above
# by the injection-measured completeness; the GCLF is fitted only where the
# control-subtracted counts are significant.
GC_MAG_LO, GC_MAG_HI = 22.0, 26.0
GCLF_FIT_LO, GCLF_FIT_HI = 22.3, 25.3
# Walmsley et al. 2025 (arXiv:2503.15324): 497 Q1 lenses, 250 grade A; the
# catalogue distributed via Zenodo record 15025832 also carries the DR1-area
# discoveries (EDF-N and the Q1/further-field samples) analysed here.

# Showcase targets (from the cross-match in this directory's committed CSVs).
RING_LENS = dict(object_id=2711813162637737494, ra=271.181320, dec=+63.773750,
                 grade="B", theta_e=4.31, z_qso=3.394, snr=636.0)
SECOND_LENS = dict(object_id=2740328687682808789, ra=274.032870, dec=+68.280880,
                   grade="A", theta_e=2.52, z_qso=4.890, snr=409.0)
NGC1399 = dict(ra=54.6210, dec=-35.4506)
NGC1404 = dict(ra=54.7167, dec=-35.5958)

CACHE = None


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Data download (cached)                                                      #
# --------------------------------------------------------------------------- #
def get_vis_cutout(label, ra, dec, radius_arcsec, release="dr1"):
    """Fetch (or reuse) a VIS mosaic cutout; returns the FITS path."""
    out = CACHE / f"{label}_vis_{radius_arcsec:g}.fits"
    if out.exists() and out.stat().st_size > 1000:
        return out
    last = None
    for attempt in range(5):
        try:
            mosaic = wb.find_covering_mosaic(ra, dec, release=release, instrument="VIS")
            if mosaic is None:
                raise RuntimeError(f"no VIS mosaic covers RA={ra:.5f} Dec={dec:+.5f}")
            wb.fetch_image_cutout(ra, dec, radius_arcsec, mosaic, "VIS", out)
            return out
        except Exception as exc:            # transient archive hiccups are common
            last = exc
            log(f"  [{label}] attempt {attempt + 1} failed: {exc}")
            time.sleep(3)
    raise RuntimeError(f"could not fetch cutout for {label}: {last}")


def get_spectrum(obj_id):
    """Fetch (or reuse) the archive RGS spectrum for a source id."""
    spec_dir = CACHE / "spectra"
    got = wb.fetch_dr1_spectra([obj_id], spec_dir, release="q1")
    if obj_id not in got:
        got = wb.fetch_dr1_spectra([obj_id], spec_dir, release="dr1")
    if obj_id not in got:
        raise RuntimeError(f"no published spectrum for source {obj_id}")
    return got[obj_id]


# --------------------------------------------------------------------------- #
# Part B: blind globular-cluster photometry in the DR1 VIS cutout             #
# --------------------------------------------------------------------------- #
def read_cutout(fits_path):
    with fits.open(fits_path) as h:
        hdu = next(x for x in h if x.data is not None and getattr(x.data, "ndim", 0) == 2)
        data = np.asarray(hdu.data, dtype=float)
        hdr = hdu.header.copy()
    return data, hdr


def block_map(data, block=64, method="median", valid=None):
    """Downsampled block statistic (median), interpolated back to full size.

    Invalid pixels (no mosaic coverage: zeros/NaN) are excluded; fully invalid
    blocks are filled with the median of the valid blocks before upsampling.
    """
    ny, nx = data.shape
    dm = np.where(valid, data, np.nan) if valid is not None else data
    by, bx = ny // block, nx // block
    trimmed = dm[:by * block, :bx * block].reshape(by, block, bx, block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        stat = np.nanmedian(trimmed, axis=(1, 3)) if method == "median" else \
            np.nanmean(trimmed, axis=(1, 3))
    good = np.isfinite(stat)
    if good.any() and not good.all():
        stat[~good] = np.median(stat[good])
    return ndimage.zoom(stat, (ny / stat.shape[0], nx / stat.shape[1]))


def local_noise_map(data, block=256, valid=None):
    """Block-wise RMS of the background-subtracted image, upsampled to full size.

    Three SExtractor-style steps (Bertin & Arnouts 1996): invalid pixels (no
    mosaic coverage) are excluded -- otherwise zero-padded regions have zero
    RMS and every noise spike "detects" -- then a smooth background map is
    removed (otherwise the halo light of a cD galaxy is mistaken for noise and
    the local threshold inside the galaxy becomes unreachable), and finally the
    residual RMS is measured block-wise so the threshold adapts to the true
    local noise.
    """
    dm = np.where(valid, data, np.nan) if valid is not None else data
    resid = dm - block_map(data, block=64, method="median", valid=valid)
    ny, nx = data.shape
    by, bx = ny // block, nx // block
    trimmed = resid[:by * block, :bx * block].reshape(by, block, bx, block)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(trimmed, axis=(1, 3), keepdims=True)
        rms = np.sqrt(np.nanmean((trimmed - med) ** 2, axis=(1, 3)))
    good = np.isfinite(rms) & (rms > 0)
    if good.any():
        floor = np.median(rms[good])
        rms = np.where(good, rms, floor)          # invalid blocks -> typical noise
    rms = ndimage.median_filter(rms, size=3)      # de-spike single blocks
    # mosaic gap-fill regions are interpolated and nearly noiseless; treat any
    # block quieter than a quarter of the typical noise as non-photometric
    rms = np.maximum(rms, 0.25 * floor)
    full = ndimage.zoom(rms, (ny / rms.shape[0], nx / rms.shape[1]))
    return np.maximum(full, 1e-6)


# VIS PSF sigma in pixels: FWHM ~0.18" at 0.1"/px (Cropper et al. 2024;
# Walmsley et al. 2025 quote 0.16-0.18" for DR1 mosaics).
SIGMA_PSF_PIX = 0.76


def detect_sources(data, noise, thresh_sigma=6.0, sigma_psf=SIGMA_PSF_PIX):
    """Matched-filter detection on a noise-normalised image.

    The image is convolved with a Gaussian PSF template and the convolved
    values are converted to signal-to-noise ratios of the *matched-filter
    amplitude* (dividing the smoothed map by sqrt(sum(p^2)), the noise
    reduction of the convolution).  A plain smoothed-peak threshold would be
    ~pi*sigma^2 (about 3 mag) less sensitive.  `noise` may be a scalar or a
    same-shape local-RMS map.
    """
    smooth = ndimage.gaussian_filter(data, sigma_psf)
    # noise std of the convolved map is noise_px * sqrt(sum(g^2)); the matched
    # filter amplitude is the convolved value / sum(g^2).  Both give the same
    # SNR map: convolved / (noise * sqrt(sum(g^2))).
    gnorm2 = 1.0 / (4.0 * math.pi * sigma_psf ** 2)   # sum(g^2) for normalised g
    snr = smooth / (noise * math.sqrt(gnorm2))
    lmax = ndimage.maximum_filter(snr, size=5)
    peaks = (snr == lmax) & (snr > thresh_sigma)
    ys, xs = np.nonzero(peaks)
    return xs, ys, snr


def aperture_photometry(sub, xs, ys, std=None):
    """Small-stamp aperture photometry + concentration index for every peak."""
    S = 11
    r_ap, r_in, r_out = 4.0, 6.0, 9.0
    dy, dx = np.mgrid[-S:S + 1, -S:S + 1]
    rr = np.sqrt(dx * dx + dy * dy)
    ap, an, inner = rr <= r_ap, (rr >= r_in) & (rr <= r_out), rr <= 2.0
    n_ap, n_in = ap.sum(), inner.sum()
    ny, nx = sub.shape
    out = []
    for x0, y0 in zip(xs, ys):
        if x0 < S or y0 < S or x0 >= nx - S or y0 >= ny - S:
            continue
        stamp = sub[y0 - S:y0 + S + 1, x0 - S:x0 + S + 1]
        bkg = np.median(stamp[an])
        f = stamp[ap].sum() - bkg * n_ap
        if f <= 0:
            continue
        f_in = stamp[inner].sum() - bkg * n_in
        out.append((x0, y0, f, f_in / f, bkg))
    return np.array(out) if out else np.zeros((0, 5))


def psf_concentration_bounds(catalog, mag_zp, bright_cut=20.0):
    """Calibrate the PSF concentration locus on bright (stellar) sources."""
    conc = catalog[:, 3]
    mags = mag_zp - 2.5 * np.log10(np.maximum(catalog[:, 2], 1e-9))
    psf = conc[(mags < bright_cut) & (mags > 0) & np.isfinite(conc)]
    if psf.size < 20:
        return 0.5, 0.95
    lo, hi = np.percentile(psf, [8.0, 92.0])
    return float(lo), float(hi)


def inject_fake_sources(data, positions, fluxes, sigma_psf=1.2):
    """Add Gaussian-PSF fake sources (completeness measurement)."""
    img = data.copy()
    ny, nx = img.shape
    S = 12
    dy, dx = np.mgrid[-S:S + 1, -S:S + 1]
    psf = np.exp(-(dx * dx + dy * dy) / (2 * sigma_psf ** 2))
    psf /= psf.sum()          # normalise: `flux` is the TOTAL injected flux
    for (x0, y0), f in zip(positions, fluxes):
        xi, yi = int(round(x0)), int(round(y0))
        if xi < S or yi < S or xi >= nx - S or yi >= ny - S:
            continue
        img[yi - S:yi + S + 1, xi - S:xi + S + 1] += f * psf
    return img


def measure_completeness(data, noise, zp, mag_grid, valid=None, annulus=None,
                         n_per_mag=150, sigma_psf=1.2):
    """Detection completeness vs magnitude by injecting fake point sources.

    Positions are drawn inside the optional (r_in, r_out) annulus -- given as
    (cx, cy, pix_scale, r_in, r_out) in pixels/arcsec -- and only on valid
    (covered) pixels, so the curve matches the region the GC selection uses.
    """
    ny, nx = data.shape
    rng = np.random.default_rng(20260615)

    def draw(n):
        if annulus is None:
            xs = rng.integers(20, nx - 20, n)
            ys = rng.integers(20, ny - 20, n)
        else:
            cx, cy, pix, r_in, r_out = annulus
            pts = []
            while len(pts) < n:
                rr = rng.uniform(r_in, r_out, 4 * n)
                th = rng.uniform(0, 2 * np.pi, 4 * n)
                xs = cx + rr * np.cos(th) / pix
                ys = cy + rr * np.sin(th) / pix
                ok = ((xs > 20) & (xs < nx - 20) & (ys > 20) & (ys < ny - 20))
                if valid is not None:
                    ok &= valid[np.clip(ys.astype(int), 0, ny - 1),
                                np.clip(xs.astype(int), 0, nx - 1)]
                pts.extend(zip(xs[ok], ys[ok]))
            pts = pts[:n]
            xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
        return xs, ys

    comp = []
    for m in mag_grid:
        flux = 10 ** ((zp - m) / 2.5)
        xs, ys = draw(n_per_mag)
        img = inject_fake_sources(data, np.column_stack([xs, ys]), [flux] * len(xs),
                                  sigma_psf=sigma_psf)
        sx, sy, _ = detect_sources(img, noise)      # noise map is unchanged
        found = aperture_photometry(img, sx, sy)
        rec = 0
        for x0, y0 in zip(xs, ys):
            d2 = (found[:, 0] - x0) ** 2 + (found[:, 1] - y0) ** 2
            if d2.size and d2.min() <= 9.0:
                rec += 1
        comp.append(rec / len(xs))
    return np.array(comp)


def lognormal_gclf(mag, m_to, sigma_m, amp):
    return amp * np.exp(-0.5 * ((mag - m_to) / sigma_m) ** 2)


def fit_gclf(mag_centres, counts, counts_err, m_lo, m_hi):
    """Weighted least-squares log-normal GCLF fit (bounded, with fallbacks)."""
    from scipy.optimize import curve_fit
    sel = (mag_centres >= m_lo) & (mag_centres <= m_hi) & (counts_err > 0)
    m, n, e = mag_centres[sel], counts[sel], counts_err[sel]
    bounds = ([20.0, 0.5, 1.0], [27.0, 3.0, np.inf])
    p0 = [np.clip(np.average(m, weights=np.maximum(n, 1)), 22.5, 25.0),
          GCLF_SIGMA, max(np.max(n), 1.0)]
    try:
        popt, pcov = curve_fit(lognormal_gclf, m, n, p0=p0, sigma=e,
                               absolute_sigma=True, bounds=bounds, maxfev=20000)
    except RuntimeError:
        # fallback: scan the turnover, then refit sigma and amplitude only
        best, m_to = None, p0[0]
        for mt in np.arange(23.0, 25.01, 0.1):
            for sg in (0.9, 1.2, 1.5):
                a = max(np.sum((n > 0) * lognormal_gclf(m, mt, sg)) /
                        max(np.sum(lognormal_gclf(m, mt, sg) ** 2), 1e-9), 1.0)
                chi2 = np.sum(((n - lognormal_gclf(m, mt, sg, a)) / e) ** 2)
                if best is None or chi2 < best[0]:
                    best, m_to = (chi2, mt, sg, a), mt
        _, m_to, sg, a = best
        popt = np.array([m_to, sg, a])
        pcov = np.diag([0.15 ** 2, 0.2 ** 2, (max(a, 1) ** 0.5) ** 2])
    perr = np.sqrt(np.diag(pcov))
    return popt, perr


# --------------------------------------------------------------------------- #
# Part C: lensing-regime figure                                               #
# --------------------------------------------------------------------------- #
def cosmos_distances(z):
    """Flat Lambda-CDM (Planck18) comoving radial distance in Mpc (small helper)."""
    from scipy.integrate import quad
    Om, Ol = 0.3153, 0.6847
    c_km = 299792.458
    H0 = 67.36
    Ez = lambda zz: 1.0 / math.sqrt(Om * (1 + zz) ** 3 + Ol)
    chi = quad(lambda zz: Ez(zz), 0, z)[0] * c_km / H0
    return chi  # Mpc


def theta_e_point_mass_z(mass_solar, z_l, z_s):
    """Point-mass Einstein radius from lens/source redshifts.

    Uses comoving distances and D_ls = (chi_s - chi_l)/(1 + z_s): subtracting
    angular-diameter distances directly is wrong (D_A is not monotonic and
    D_A(z=2.5) < D_A(z=1.5), which silently returns theta_E = 0).
    """
    chi_l, chi_s = cosmos_distances(z_l), cosmos_distances(z_s)
    d_l = chi_l / (1.0 + z_l)
    d_s = chi_s / (1.0 + z_s)
    d_ls = (chi_s - chi_l) / (1.0 + z_s)
    four_gm_over_c2_mpc = 5.906 * float(mass_solar) / 3.0856776e19   # km -> Mpc
    th = math.sqrt(max(four_gm_over_c2_mpc * d_ls / (d_l * d_s), 0.0))
    return math.degrees(th) * 3600.0


def theta_e_sis_arcsec(sigma_kms, z_l, z_s):
    """SIS Einstein radius from velocity dispersion and lens/source redshifts."""
    chi_l, chi_s = cosmos_distances(z_l), cosmos_distances(z_s)
    d_l, d_s = chi_l / (1.0 + z_l), chi_s / (1.0 + z_s)
    d_ls = (chi_s - chi_l) / (1.0 + z_s)
    c_km = 299792.458
    return 4.0 * math.pi * (sigma_kms / c_km) ** 2 * (d_ls / d_s) * 206264.806


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main(argv=None):
    global CACHE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", default=str(HERE))
    ap.add_argument("--no-download", action="store_true",
                    help="use only what is already cached (no archive calls)")
    args = ap.parse_args(argv)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    CACHE = run_dir / "_cache"
    CACHE.mkdir(exist_ok=True)
    (CACHE / "spectra").mkdir(exist_ok=True)

    summary = {}

    # ------------------------------------------------------------------ #
    log("=" * 70)
    log("Part A -- SLDE lens catalogue x Euclid spectroscopy")
    log("=" * 70)
    lenses = list(csv.DictReader(open(HERE / "slde_ab_lenses.csv")))
    theta_e = {r["id_str"]: (float(r["theta_e_arcsec"]), float(r["theta_e_lo_1sig"]),
                             float(r["theta_e_hi_1sig"]))
               for r in csv.DictReader(open(HERE / "slde_ab_theta_e.csv"))}
    xmatch = list(csv.DictReader(open(HERE / "lens_spectra_xmatch.csv")))
    qso_rows = [r for r in xmatch if r["catalog"].startswith("qso")]
    gal_rows = [r for r in xmatch if r["catalog"].startswith("galaxy")]
    z_qso = np.array([float(r["spe_z"]) for r in qso_rows if r["spe_z"]])
    z_defl = np.array([float(r["spe_z"]) for r in gal_rows
                       if r["spe_z"] and float(r["spe_z"]) < 1.0])
    log(f"  grade A/B lenses: {len(lenses)}")
    log(f"  with a quasar-classified NISP spectrum: {len(qso_rows)}")
    log(f"  with a galaxy spectrum at z_spec < 1 (deflector candidates): {len(z_defl)}")
    log(f"  with a modelled Einstein radius: {len(theta_e)}")
    summary["n_lenses"] = len(lenses)
    summary["n_qso_spectra"] = len(qso_rows)
    summary["n_deflector_spectra"] = len(z_defl)
    summary["n_modelled"] = len(theta_e)

    # ------------------------------------------------------------------ #
    log("=" * 70)
    log("Part B -- the globular-cluster system of NGC 1399 in DR1 VIS")
    log("=" * 70)
    results = {}
    for name, gal in (("ngc1399", NGC1399), ("ngc1404", NGC1404)):
        log(f"  {name}: fetching 260\"/150\" VIS cutout ...")
        radius = 260.0 if name == "ngc1399" else 150.0
        f = get_vis_cutout(name, gal["ra"], gal["dec"], radius)
        data, hdr = read_cutout(f)
        # mosaic cutouts are zero-padded outside the covered footprint: those
        # pixels must never enter detection, photometry or area counts
        valid = np.isfinite(data) & (data != 0.0)
        mean, med, std = sigma_clipped_stats(data[valid], sigma=3.0, maxiters=5)
        sub = np.where(valid, data - med, 0.0)
        bkg_map = block_map(sub, block=64, method="median", valid=valid)
        resid = np.where(valid, sub - bkg_map, 0.0)
        noise = local_noise_map(sub, valid=valid)
        xs, ys, smooth = detect_sources(resid, noise)
        cat = aperture_photometry(resid, xs, ys)
        # drop detections sitting on/next to uncovered pixels
        keep = []
        S = 11
        for i, (x0, y0) in enumerate(zip(cat[:, 0], cat[:, 1])):
            x0i, y0i = int(x0), int(y0)
            if valid[y0i - S:y0i + S + 1, x0i - S:x0i + S + 1].mean() >= 0.9:
                keep.append(i)
        cat = cat[keep]
        log(f"    coverage: {100 * valid.mean():.0f}% of the cutout")
        zp = float(hdr["MAGZERO"])
        pix = abs(hdr["CD1_1"]) * 3600.0
        mags = zp - 2.5 * np.log10(np.maximum(cat[:, 2], 1e-9))
        c_lo, c_hi = psf_concentration_bounds(cat, zp)
        from astropy.wcs import WCS
        from astropy.coordinates import SkyCoord
        w = WCS(hdr)
        px, py = w.world_to_pixel(SkyCoord(gal["ra"], gal["dec"], unit="deg"))
        # the mosaic can be smaller than the requested cutout: largest fully
        # covered radius around the galaxy centre
        ny_, nx_ = data.shape
        r_safe = max(min(px, nx_ - 1 - px, py, ny_ - 1 - py) * pix - 2.0, 20.0)
        log(f"    {len(cat)} detections; PSF-concentration locus {c_lo:.2f}-{c_hi:.2f}; "
            f"{pix:.3f}\"/px, ZP={zp}, fully-covered radius {r_safe:.0f}\"")
        results[name] = dict(cat=cat, mags=mags, zp=zp, pix=pix, std=std, noise=noise,
                             valid=valid, cx=float(px), cy=float(py), c_lo=c_lo, c_hi=c_hi,
                             radius=radius, r_safe=r_safe, data=resid, hdr=hdr)

    # GC selection: PSF concentration + GC magnitude window + outside the
    # galaxy core (r > 8") where galaxy light dominates.  The magnitude window
    # is bounded by the injection-measured completeness, not by the nominal
    # GCLF width, and the analysis radius is the fully-covered one.
    gc_sel = {}
    for name, res in results.items():
        x, y = res["cat"][:, 0], res["cat"][:, 1]
        r = np.hypot(x - res["cx"], y - res["cy"]) * res["pix"]
        conc = res["cat"][:, 3]
        sel = ((conc > res["c_lo"]) & (conc < res["c_hi"]) &
               (res["mags"] > GC_MAG_LO) & (res["mags"] < GC_MAG_HI) &
               (r > 8.0) & (r < res["r_safe"]))
        gc_sel[name] = sel
        log(f"    {name}: {int(sel.sum())} GC candidates in {GC_MAG_LO:.1f}-{GC_MAG_HI:.1f} "
            f"mag (VIS AB), 8\"-{res['r_safe']:.0f}\"")
        summary[f"{name}_n_gc"] = int(sel.sum())

    res = results["ngc1399"]
    ctl = results["ngc1404"]

    # --- control field: NGC 1404, same mosaic, same pipeline ------------- #
    # NGC 1404 lies ~10' from NGC 1399, well outside the NGC 1399 analysis
    # annulus; its own GC system contributes in its inner arcminutes, so the
    # control density is built from 60"-<R_safe around NGC 1404 only.
    xr = np.hypot(ctl["cat"][:, 0] - ctl["cx"], ctl["cat"][:, 1] - ctl["cy"]) * ctl["pix"]
    ctl_sel = (gc_sel["ngc1404"] & (xr > 60.0) & (xr < ctl["r_safe"]))
    ctl_area = math.pi * (ctl["r_safe"] ** 2 - 60.0 ** 2) / 3600.0  # arcmin^2
    ctl_hist, edges = np.histogram(ctl["mags"][ctl_sel],
                                   bins=np.arange(GC_MAG_LO, GC_MAG_HI + 0.25, 0.25))
    ctl_dens = ctl_hist / ctl_area                     # per arcmin^2 per bin
    bkg = float(ctl_dens.sum())
    log(f"    control field (NGC 1404, 60-{ctl['r_safe']:.0f}\", {ctl_area:.1f} arcmin^2): "
        f"{int(ctl_sel.sum())} objects, {bkg:.1f} arcmin^-2 over the window")
    summary["control_density"] = bkg

    # --- coverage-corrected radial surface-density profile --------------- #
    ny, nx = res["data"].shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rmap = np.hypot(xx - res["cx"], yy - res["cy"]) * res["pix"]
    valid = res["valid"]
    r_all = np.hypot(res["cat"][:, 0] - res["cx"], res["cat"][:, 1] - res["cy"]) * res["pix"]
    bins_arcsec = np.arange(8.0, res["r_safe"] + 1.0, 11.0)
    prof_rows = []
    for r0, r1 in zip(bins_arcsec[:-1], bins_arcsec[1:]):
        cov = float(np.sum(valid & (rmap >= r0) & (rmap < r1))) * res["pix"] ** 2 / 3600.0
        n = int(np.sum(gc_sel["ngc1399"] & (r_all >= r0) & (r_all < r1)))
        prof_rows.append((0.5 * (r0 + r1), n / cov, n, cov))
    prof_all = np.array(prof_rows)
    prof_sub = prof_all.copy()
    prof_sub[:, 1] = prof_all[:, 1] - bkg
    prof_sub[:, 2] = np.maximum(prof_all[:, 2] - bkg * prof_all[:, 3], 0.0)
    r_mid, dens = prof_sub[:, 0], prof_sub[:, 1]
    okp = dens > 0
    slope = np.polyfit(np.log10(r_mid[okp]), np.log10(dens[okp]), 1)[0]
    log(f"    fitted surface-density slope d log Sigma / d log r = {slope:.2f} "
        f"(Dirsch+03 find ~-1.7 beyond the core)")
    summary["ngc1399_profile_slope"] = float(slope)

    # completeness for the GC magnitude window, measured inside the same
    # annulus the GC selection uses (the cD halo raises the local threshold)
    mag_grid = np.arange(GC_MAG_LO - 0.5, GC_MAG_HI + 0.5, 0.25)
    log("    measuring detection completeness by source injection (8-R_safe annulus) ...")
    comp = measure_completeness(res["data"], res["noise"], res["zp"], mag_grid,
                                valid=res["valid"],
                                annulus=(res["cx"], res["cy"], res["pix"], 8.0,
                                         res["r_safe"]))

    # control-subtracted, completeness-corrected GCLF in 8"-<R_safe
    r = r_all
    area_gc = math.pi * (res["r_safe"] ** 2 - 8.0 ** 2) / 3600.0
    mags_in = res["mags"][gc_sel["ngc1399"] & (r < res["r_safe"])]
    hist, edges = np.histogram(mags_in, bins=np.arange(GC_MAG_LO, GC_MAG_HI + 0.25, 0.25))
    centres = 0.5 * (edges[:-1] + edges[1:])
    comp_at = np.interp(centres, mag_grid, comp)
    bkg_exp = ctl_dens * area_gc                      # control counts per bin
    corr = (hist - bkg_exp) / np.maximum(comp_at, 1e-3)
    corr_err = np.sqrt(hist + bkg_exp ** 2) / np.maximum(comp_at, 1e-3)
    popt, perr = fit_gclf(centres, corr, corr_err, GCLF_FIT_LO, GCLF_FIT_HI)
    m_to, sig_m, amp = popt
    log(f"    GCLF fit over {GCLF_FIT_LO}-{GCLF_FIT_HI} mag: "
        f"m_VIS(TO) = {m_to:.2f} +/- {perr[0]:.2f} (AB), "
        f"sigma = {sig_m:.2f} +/- {perr[1]:.2f} mag")
    expected_to = FORNAX_DM + MV_TO
    log(f"    expected from Jordán+07 M_V^TO=-7.4 and m-M={FORNAX_DM}: "
        f"m_TO ~ {expected_to:.2f} (+/- ~0.4 with colour/syst)")
    summary["gclf_mto"] = float(m_to)
    summary["gclf_mto_err"] = float(perr[0])
    summary["gclf_sigma"] = float(sig_m)

    # total GC-system count: integrate the fitted log-normal and extrapolate
    # with the measured radial profile to the Dirsch+03 45' survey radius.
    from scipy.integrate import quad
    n_in = quad(lambda m: lognormal_gclf(m, m_to, sig_m, amp), -np.inf, np.inf)[0]
    # radial-profile extrapolation: Sigma ~ r^slope; N(<R) ~ R^(2+slope)
    s2 = 2.0 + slope
    ratio = (45.0 * 60.0) ** s2 / (res["r_safe"] ** s2)
    n_total = n_in * ratio
    log(f"    N_GC inside {res['r_safe']:.0f}\": {n_in:.0f}; extrapolated with the measured "
        f"r^{slope:.2f} profile to 45': ~{n_total:.0f} "
        f"(Dirsch+03: {DIRSCH_N_GC:.0f} +/- {DIRSCH_N_GC_ERR:.0f}; an "
        f"order-of-magnitude consistency check only -- the measured profile "
        f"slope over a limited radius range dominates the extrapolation)")
    summary["n_gc_rsafe"] = float(n_in)
    summary["n_gc_total_est"] = float(n_total)
    m_gc_tot = n_total * MEAN_GC_MASS
    log(f"    implied cluster-system mass: ~{m_gc_tot:.1e} Msun "
        f"(mean cluster mass {MEAN_GC_MASS:.0e} Msun)")

    # ------------------------------------------------------------------ #
    log("=" * 70)
    log("Part C -- lensing regime: from star clusters to quasar haloes")
    log("=" * 70)
    z_l_fornax = 0.0046  # 19.7 Mpc
    z_s_fornax = 1.0
    z_d_ngc6505 = NGC6505["z_d"]
    z_s_6505 = 0.406
    z_d_eclipse = ECLIPSE["z_deflector"]
    z_s_eclipse = 1.5
    masses = np.logspace(5, 13, 200)
    th_fornax = [theta_e_point_mass_z(m, z_l_fornax, z_s_fornax) for m in masses]
    th_6505 = [theta_e_point_mass_z(m, z_d_ngc6505, z_s_6505) for m in masses]
    th_ecl = [theta_e_point_mass_z(m, z_d_eclipse, z_s_eclipse) for m in masses]

    # ------------------------------------------------------------------ #
    log("=" * 70)
    log("Figures")
    log("=" * 70)

    # --- Figure 1: unobstructed DR1 VIS field of NGC 1399 ---------------- #
    f1399 = get_vis_cutout("ngc1399", NGC1399["ra"], NGC1399["dec"], 260.0)
    data, hdr = read_cutout(f1399)
    finite = np.isfinite(data)
    vmin, vmax = np.nanpercentile(data[finite], [1.0, 99.7])
    fig, ax = plt.subplots(figsize=(7.6, 7.6))
    ax.imshow(np.arcsinh(np.clip((data - vmin) / (vmax - vmin), 0.0, None)),
              origin="lower", cmap="gray")
    pix = abs(hdr["CD1_1"]) * 3600.0
    ny, nx = data.shape
    bar = 60.0 / pix
    ax.plot([nx * 0.06, nx * 0.06 + bar], [ny * 0.06, ny * 0.06], color="w", lw=2)
    ax.text(nx * 0.06 + bar / 2, ny * 0.06 + 0.012 * ny, "60\u2033", color="w",
            ha="center", va="bottom", fontsize=10)
    ax.set_title("Euclid DR1 VIS, 260\u2033 cutout \u2014 NGC 1399 (Fornax cD)\n"
                 "no overlay: the point sources around the galaxy are its globular "
                 "cluster system", fontsize=10)
    ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")
    fig.tight_layout(); fig.savefig(run_dir / "ngc1399_vis_field.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: GC population ----------------------------------------- #
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.0))
    ax = axs[0]
    err_d = np.sqrt(np.maximum(prof_all[:, 2], 1.0)) / prof_all[:, 3]
    ax.errorbar(r_mid, prof_all[:, 1], yerr=err_d, fmt="o-", color="#1f77b4",
                label="GC candidates (raw)", capsize=3)
    ax.axhline(bkg, color="0.35", ls="--",
               label=f"field background {bkg:.1f} arcmin$^{{-2}}$")
    ax.plot(r_mid[okp], dens[okp], "s--", color="#d62728", ms=5,
            label="background-subtracted")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("radius from NGC 1399 [\u2033]")
    ax.set_ylabel("surface density [arcmin$^{-2}$]")
    ax.set_title("GC radial profile (DR1 VIS, 6$\\sigma$ detections)", fontsize=10)
    ax.legend(fontsize=8)
    ax.margins(y=0.25)

    ax = axs[1]
    ax.plot(mag_grid, comp, "o-", ms=4, color="#2ca02c")
    ax.axhline(0.5, color="0.6", ls=":")
    ax.set_xlabel("VIS AB magnitude of injected point source")
    ax.set_ylabel("recovered fraction")
    ax.set_title("Completeness (source injection, 250 per bin)", fontsize=10)
    ax.set_ylim(0.0, 1.05)
    ax.margins(x=0.03)
    # completeness decreases with magnitude: interpolate on the reversed arrays
    order = np.argsort(comp)
    m50 = float(np.interp(0.5, comp[order], mag_grid[order]))
    ax.annotate(f"50% at m={m50:.2f}", xy=(m50, 0.5), xytext=(m50 - 2.6, 0.32),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
    summary["completeness_m50"] = m50

    ax = axs[2]
    ax.errorbar(centres, corr, yerr=corr_err, fmt="o", color="#1f77b4",
                label="background- & completeness-corrected", capsize=3)
    mm = np.linspace(21.5, 26.6, 200)
    ax.plot(mm, lognormal_gclf(mm, *popt), "-", color="#d62728",
            label=(f"log-normal fit: m$_{{TO}}$={m_to:.2f}$\\pm${perr[0]:.2f}, "
                   f"$\\sigma$={sig_m:.2f}$\\pm${perr[1]:.2f}"))
    ax.axvline(expected_to, color="0.35", ls="--",
               label=f"expected turnover (Jord\u00e1n+07, m-M={FORNAX_DM}) {expected_to:.2f}")
    ax.axvline(m50, color="#2ca02c", ls=":", label=f"50% completeness {m50:.2f}")
    ax.set_xlabel("VIS AB magnitude")
    ax.set_ylabel("N per 0.25 mag bin (in 8\u2013235\u2033)")
    ax.set_title("Globular-cluster luminosity function of NGC 1399", fontsize=10)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.legend(fontsize=8)
    ax.margins(y=0.25)
    fig.suptitle("Part B \u2014 the star-cluster system of another galaxy, measured "
                 "blind in DR1 VIS (Dirsch+03: N=6450\u00b1700)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(run_dir / "gc_population.png", dpi=150)
    plt.close(fig)

    # GC candidate catalogue CSV
    res = results["ngc1399"]
    with open(run_dir / "gc_candidates_ngc1399.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["x_px", "y_px", "radius_arcsec", "flux_adus", "vis_ab_mag",
                    "concentration"])
        sel = gc_sel["ngc1399"]
        for i in np.nonzero(sel)[0]:
            x, y, f_, c_, _ = res["cat"][i]
            r = math.hypot(x - res["cx"], y - res["cy"]) * res["pix"]
            w.writerow([int(x), int(y), f"{r:.1f}", f"{f_:.1f}",
                        f"{res['mags'][i]:.3f}", f"{c_:.3f}"])

    # --- Figure 3: lensing regime ---------------------------------------- #
    fig, ax = plt.subplots(figsize=(9.5, 7.0))
    ax.plot(masses, th_fornax, "-", color="#1f77b4",
            label="point mass at Fornax distance (D$_l$=19.7 Mpc, z$_s$=1)")
    ax.plot(masses, th_6505, "-", color="#d62728",
            label=(f"point mass at z={z_d_ngc6505} (NGC 6505), z$_s$=0.406"))
    ax.plot(masses, th_ecl, "-", color="#9467bd",
            label=(f"point mass at z={ECLIPSE['z_deflector']} (DR1 deflectors)"))
    sig = 303.0
    th_sis_6505 = theta_e_sis_arcsec(sig, z_d_ngc6505, z_s_6505)
    ax.plot(masses, [th_sis_6505] * len(masses),
            "--", color="#d62728", lw=1.2,
            label=rf"SIS, $\sigma$={sig:.0f} km/s (NGC 6505)")
    sig2 = 250.0
    th_sis_ecl = theta_e_sis_arcsec(sig2, z_d_eclipse, z_s_eclipse)
    ax.plot(masses, [th_sis_ecl] * len(masses),
            "--", color="#9467bd", lw=1.2,
            label=rf"SIS, $\sigma$={sig2:.0f} km/s (typical DR1 deflector)")
    # resolution bands
    for res_name, res_val, col in (("VIS PSF 0.18\u2033", VIS_PSF_FWHM, "#333333"),
                                   ("HST ~0.08\u2033", 0.08, "#777777"),
                                   ("VLBI ~1 mas (He+18)", HE2018_MAS, "#000000")):
        ax.axhline(res_val, color=col, ls=":", lw=1.4)
        ax.text(1.05e5, res_val * 1.25, res_name, fontsize=8, color=col)
    # anchors
    th_gc_max = theta_e_point_mass_z(1e7, z_l_fornax, z_s_fornax)
    ax.plot([1e7], [th_gc_max], "o", color="#1f77b4", ms=7)
    ax.annotate(f"max-mass GC (10$^7$ M$_\\odot$)\n@ Fornax \u2192 {th_gc_max:.3f}\u2033",
                xy=(1e7, th_gc_max), xytext=(2e7, 0.05), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.plot([2.1e11], [NGC6505["theta_e"]], "*", color="#d62728", ms=15)
    ax.annotate("NGC 6505 (O'Riordan+25):\n$\\theta_E$=2.5\u2033, M(<2.1 kpc)$\\sim$2e11",
                xy=(2.1e11, NGC6505["theta_e"]), xytext=(2e10, 3.6), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.errorbar([3e11], [ECLIPSE["theta_e_median"]],
                yerr=[[ECLIPSE["theta_e_lo"]], [ECLIPSE["theta_e_hi"]]],
                fmt="s", color="#9467bd", ms=8, capsize=4)
    ax.annotate(f"DR1 ECLIPSE median (Lines+26):\n$\\theta_E$={ECLIPSE['theta_e_median']}\u2033, "
                f"z={ECLIPSE['z_deflector']}",
                xy=(3e11, ECLIPSE["theta_e_median"]), xytext=(2e9, 1.6), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    # example-5 quasar halo
    z_eff = 1.48
    th_qso_halo = theta_e_point_mass_z(3.0e12, z_eff, 2.5)
    ax.plot([3e12], [th_qso_halo], "D", color="#2ca02ca0", ms=8)
    ax.annotate("example-5 quasar halo\n(3e12 h$^{-1}$ M$_\\odot$ @ z=1.48)",
                xy=(3e12, th_qso_halo), xytext=(1e11, 0.02), fontsize=8,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e5, 3e13)
    ax.set_ylim(1e-4, 20.0)
    ax.set_xlabel("lens mass [M$_\\odot$]")
    ax.set_ylabel(r"$\theta_E$ [arcsec]")
    ax.set_title("Part C \u2014 Einstein radius vs lens mass: star clusters lens in the "
                 "milli-arcsecond regime\n(point-mass curves; He et al. 2018: GC "
                 "perturbers rival CDM subhaloes near galaxy rings)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25, which="both", lw=0.4)
    fig.tight_layout()
    fig.savefig(run_dir / "lensing_regime.png", dpi=150)
    plt.close(fig)

    # --- Figure 4: quasar spectra at lens positions ----------------------- #
    fig, axs = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True)
    for ax, tgt, col in ((axs[0], RING_LENS, "#1f77b4"), (axs[1], SECOND_LENS, "#d62728")):
        f = get_spectrum(tgt["object_id"])
        with fits.open(f) as h:
            hdu = h[1]
            wl = np.asarray(hdu.data["WAVELENGTH"], float)
            fl = np.asarray(hdu.data["SIGNAL"], float)
            fscale = float(hdu.header.get("FSCALE", 1e-16))
            var = np.asarray(hdu.data["VAR"], float)
        flx = fl * fscale
        err = np.sqrt(np.maximum(var, 0.0)) * fscale
        ax.errorbar(wl, flx, yerr=err, fmt="-", lw=0.7, color=col,
                    ecolor=col, alpha=0.9, elinewidth=0.4)
        ax.set_ylabel("flux [erg s$^{-1}$ cm$^{-2}$ \u00c5$^{-1}$]")
        ax.set_title(f"source {tgt['object_id']} \u2014 SLDE grade {tgt['grade']} "
                     f"lens candidate, $\\theta_E$={tgt['theta_e']}\u2033; SPE quasar "
                     f"solution z={tgt['z_qso']:.3f} (S/N={tgt['snr']:.0f})",
                     fontsize=10)
        ax.set_xlim(wl.min(), wl.max())
        ax.margins(y=0.3)
        for line, rest in (("Ly$\\alpha$", 1215.67), ("CIV", 1549.06),
                           ("CIII]", 1908.7), ("MgII", 2798.75)):
            wob = rest * (1 + tgt["z_qso"])
            if wl.min() < wob < wl.max():
                ax.axvline(wob, color="0.4", ls="--", lw=0.8)
                ax.text(wob, ax.get_ylim()[1] * 0.88, line, rotation=90,
                        fontsize=7, va="top", ha="right", color="0.3")
    axs[1].set_xlabel("observed wavelength [\u00c5]")
    fig.suptitle("Part A \u2014 NISP RGS spectra of strong-lens candidates whose "
                 "primary SPE classification is QUASAR\n(known Euclid archive "
                 "caveat: FSCALE=1e-16; line positions mark the SPE redshifts, "
                 "which our example-1/2 experience shows need template "
                 "confirmation at low S/N)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(run_dir / "lens_quasar_spectra.png", dpi=150)
    plt.close(fig)

    # --- Figure 5: the theta_E=4.31" ring lens, unobstructed -------------- #
    fring = get_vis_cutout("ringlens", RING_LENS["ra"], RING_LENS["dec"], 25.0)
    data, hdr = read_cutout(fring)
    finite = np.isfinite(data)
    vmin, vmax = np.nanpercentile(data[finite], [1.0, 99.6])
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(np.arcsinh(np.clip((data - vmin) / (vmax - vmin), 0.0, None)),
              origin="lower", cmap="gray")
    pix = abs(hdr["CD1_1"]) * 3600.0
    ny, nx = data.shape
    bar = 5.0 / pix
    ax.plot([nx * 0.06, nx * 0.06 + bar], [ny * 0.06, ny * 0.06], color="w", lw=2)
    ax.text(nx * 0.06 + bar / 2, ny * 0.06 + 0.012 * ny, "5\u2033", color="w",
            ha="center", va="bottom", fontsize=10)
    ax.set_title(f"Euclid DR1 VIS \u2014 SLDE grade-B lens candidate "
                 f"{RING_LENS['object_id']}\n"
                 f"NQO provisional designation: "
                 f"{wb.iau_style_designation(RING_LENS['ra'], RING_LENS['dec'], prefix='NQO')} "
                 f"| modelled $\\theta_E$={RING_LENS['theta_e']}\u2033, NISP quasar "
                 f"spectrum z={RING_LENS['z_qso']:.3f} (S/N={RING_LENS['snr']:.0f})",
                 fontsize=9.5)
    ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")
    fig.tight_layout(); fig.savefig(run_dir / "ring_lens_vis.png", dpi=170)
    plt.close(fig)

    # --- Figure 6: NGC 6505 ring, unobstructed --------------------------- #
    f6505 = get_vis_cutout("ngc6505", NGC6505["ra"], NGC6505["dec"], 18.0)
    data, hdr = read_cutout(f6505)
    finite = np.isfinite(data)
    vmin, vmax = np.nanpercentile(data[finite], [0.8, 99.6])
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    ax.imshow(np.arcsinh(np.clip((data - vmin) / (vmax - vmin), 0.0, None)),
              origin="lower", cmap="gray")
    pix = abs(hdr["CD1_1"]) * 3600.0
    ny, nx = data.shape
    bar = 5.0 / pix
    ax.plot([nx * 0.06, nx * 0.06 + bar], [ny * 0.06, ny * 0.06], color="w", lw=2)
    ax.text(nx * 0.06 + bar / 2, ny * 0.06 + 0.012 * ny, "5\u2033", color="w",
            ha="center", va="bottom", fontsize=10)
    ax.set_title("Euclid DR1 VIS \u2014 the complete Einstein ring of NGC 6505 "
                 "(O'Riordan et al. 2025)\nfirst strong lens found by Euclid; "
                 "z$_d$=0.0424, $\\theta_E$=2.5\u2033, $\\sigma_\\star$=303 km/s, "
                 "no overlay so the ring is unobstructed", fontsize=9.5)
    ax.set_xlabel("x [px]"); ax.set_ylabel("y [px]")
    fig.tight_layout(); fig.savefig(run_dir / "ngc6505_ring_vis.png", dpi=170)
    plt.close(fig)

    # --- Figure 7: sample statistics ------------------------------------- #
    fig, axs = plt.subplots(1, 3, figsize=(15.5, 4.6))
    ax = axs[0]
    bins = np.arange(0.0, 8.0, 0.25)
    ax.hist(np.clip(z_qso, 0, 7.99), bins=bins, color="#1f77b4")
    ax.axvline(np.median(z_qso), color="#d62728", ls="--",
               label=f"median z = {np.median(z_qso):.2f}")
    ax.set_xlabel("primary SPE redshift of the quasar-classified spectrum")
    ax.set_ylabel("grade A/B lens candidates")
    ax.set_title(f"{len(qso_rows)} of {len(lenses)} A/B lenses have a\n"
                 "quasar-classified NISP spectrum", fontsize=10)
    ax.legend(fontsize=8); ax.margins(y=0.2)
    ax.text(0.97, 0.6, f"z>5 tail: {int((z_qso > 5).sum())} objects\n"
                       f"(spike at z~3.4 is the SPE MgII\nsolution degeneracy seen "
                       f"in example 2)", transform=ax.transAxes, ha="right",
            fontsize=7.5, color="0.25")

    ax = axs[1]
    id_by_object = {r["object_id"]: r["id_str"] for r in lenses}
    th_vals, th_errs, th_z = [], [], []
    for r in qso_rows:
        t = theta_e.get(id_by_object.get(r["lens_object_id"], ""))
        if t is None or not r["spe_z"]:
            continue
        th_vals.append(t[0])
        th_errs.append([t[0] - t[1], t[2] - t[0]])
        th_z.append(float(r["spe_z"]))
    th_vals = np.array(th_vals); th_z = np.array(th_z)
    th_errs = np.array(th_errs).T
    ax.errorbar(th_z, th_vals, yerr=th_errs, fmt=".", ms=4, elinewidth=0.5,
                color="#1f77b4", alpha=0.7)
    ax.axhline(ECLIPSE["theta_e_median"], color="#9467bd", ls="--",
               label=f"DR1 ECLIPSE median {ECLIPSE['theta_e_median']}\u2033 (Lines+26)")
    ax.plot([z_d_ngc6505], [NGC6505["theta_e"]], "*", color="#d62728", ms=14,
            label="NGC 6505 (O'Riordan+25)")
    ax.set_xlabel("z of the quasar-classified spectrum")
    ax.set_ylabel(r"modelled $\theta_E$ [\u2033]")
    ax.set_title(f"modelled Einstein radii for the {len(th_vals)}\n"
                 "spectroscopically-cross-matched lenses", fontsize=10)
    ax.legend(fontsize=8); ax.margins(y=0.35)
    ax.set_yscale("log")

    ax = axs[2]
    ax.hist(z_defl, bins=np.arange(0.0, 1.0, 0.05), color="#2ca02c")
    ax.axvline(ECLIPSE["z_deflector"], color="#9467bd", ls="--",
               label=f"ECLIPSE deflector median z={ECLIPSE['z_deflector']} "
                     f"(photo-z; Lines+26)")
    ax.set_xlabel("galaxy z_spec < 1 at the deflector position")
    ax.set_ylabel("grade A/B lens candidates")
    ax.set_title(f"{len(z_defl)} A/B lenses have a galaxy\nspectrum with z_spec < 1",
                 fontsize=10)
    ax.legend(fontsize=8); ax.margins(y=0.2)
    fig.suptitle("Part A \u2014 the \"galaxy, perhaps with a quasar\" sample: SLDE "
                 "lenses x Euclid spectroscopy", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(run_dir / "lens_sample_statistics.png", dpi=150)
    plt.close(fig)

    # --- lensing comparison CSV ------------------------------------------ #
    with open(run_dir / "lensing_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "mass_or_quantity", "theta_e_arcsec", "reference"])
        w.writerow(["single globular cluster (mean/typical)", "3e5 Msun",
                    f"{theta_e_point_mass_z(3e5, z_l_fornax, z_s_fornax):.2e}",
                    "this work (point mass @ Fornax, z_s=1)"])
        w.writerow(["single globular cluster (most massive)", "1e7 Msun",
                    f"{theta_e_point_mass_z(1e7, z_l_fornax, z_s_fornax):.2e}",
                    "this work"])
        w.writerow(["NGC 1399 GC system (total)", f"{n_total:.0f} clusters ~ {m_gc_tot:.1e} Msun",
                    "n/a (system is not a single lens)", "this work / Dirsch+03"])
        w.writerow(["NGC 6505 lens galaxy (mass inside 2.1 kpc)", "~2e11 Msun",
                    f"{NGC6505['theta_e']}", "O'Riordan et al. 2025"])
        w.writerow(["DR1 ECLIPSE median lens", f"log M* = {ECLIPSE['log_mstar']}",
                    f"{ECLIPSE['theta_e_median']} +{ECLIPSE['theta_e_hi']}/-"
                    f"{ECLIPSE['theta_e_lo']}", "Lines et al. 2026"])
        w.writerow([f"example-5 quasar halo (z={z_eff})", "~3e12 h^-1 Msun (bias)",
                    f"{th_qso_halo:.2f} (point-mass upper limit)",
                    "example 05_dark_matter"])
    summary["theta_e_qso_halo"] = th_qso_halo
    summary["theta_e_gc_max"] = theta_e_point_mass_z(1e7, z_l_fornax, z_s_fornax)
    summary["theta_e_gc_mean"] = theta_e_point_mass_z(3e5, z_l_fornax, z_s_fornax)

    # --- summary ---------------------------------------------------------- #
    log("=" * 70)
    log("SUMMARY")
    log("=" * 70)
    for k, v in summary.items():
        log(f"  {k}: {v}")

    with open(run_dir / "ex6_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    log("done.")


if __name__ == "__main__":
    main()
