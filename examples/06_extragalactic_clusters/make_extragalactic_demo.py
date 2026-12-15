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
A. Literature context: the Q1 Strong Lensing Discovery Engine catalogue
   (Walmsley et al. 2025, arXiv:2503.15324; public Zenodo record 15025832)
   cross-matched against the Euclid spectroscopic catalogues.  This part is a
   *published-catalogue comparison only* -- none of the showcases below come
   from it (the showcases are found by this example's own methods, Part D).

B. Globular-cluster (GC) system of NGC 1399 -- the central cD galaxy of the
   Fornax cluster and the richest star-cluster system in the DR1 footprint --
   measured blind in a 260 arcsec DR1 VIS cutout: point-source detection,
   aperture photometry, radial surface-density profile, completeness from
   source injection, and a luminosity-function (GCLF) turnover fit compared
   with Dirsch et al. 2003 (AJ 125, 1908; N_GC = 6450 +/- 700, S_N = 5.1 +/- 1.2)
   and Jordán et al. 2007 (ApJS 169, 213; M_V^TO = -7.4 +/- 0.2).

C. Lensing-regime figure: theta_E vs lens mass spanning star clusters
   (10^5-10^7 Msun), ultra-compact dwarfs, the 2.5" NGC 6505 Einstein ring
   (O'Riordan et al. 2025, A&A 694, A145, arXiv:2502.06505, a literature
   anchor), the DR1 ECLIPSE population (Lines et al. 2026, arXiv:2611.15883;
   median theta_E = 0.85"), and the example-5 quasar haloes.  Follows He et
   al. 2018 (MNRAS 480, 5084, arXiv:1707.01849): clusters of stars lens at
   ~milli-arcsecond scale, below any optical resolution, so they manifest as
   *perturbations* of galaxy-scale rings rather than rings of their own.

D. Blind lens search with this example's OWN methods (no confirmed-lens
   catalogue is used for selection), following the geometric-preselection
   literature -- close-pair/arc searches in the style of More et al. 2016
   (MNRAS 456, 1595, arXiv:1509.06540, "RingFinder"), Gavazzi et al. 2014
   (arXiv:1404.4409), and Jacobs et al. 2019 (ApJS 241, 34, arXiv:1902.07071):

   D1. Galaxy-quasar close pairs in EDF-N: DR1 deep-field SPE catalogues
       (dr1.spectro_z_spe_qso_candidates_deep, rank 0, z>1.5) x foreground
       galaxy candidates (rank 0, 0.2<z<1.0, m_VIS<21.5) within 2" -- 19 pairs
       from 21,353 quasars x 1,178 bright galaxies.  Flagship pair: an
       m=18.2 galaxy (z_SPE=0.763) with a compact, much fainter quasar
       candidate (z_SPE=6.07, S/N=173) at 1.72".
   D2. GC-as-lens alignments: the Part B blind GC catalogue (538 candidates)
       x extended (non-PSF-like) field sources within 2.5"; the brightest
       alignment is an m_VIS=22.0 GC (M_V~-9.4, ~2e6 Msun) 1.01" from an
       extended m=24.5 background-galaxy candidate.  Honest scale: the GC
       Einstein radius is ~0.03" (He et al. 2018) -- far below the 0.18" VIS
       PSF -- so this is a *candidate alignment* suitable for follow-up,
       not a resolved ring.
   D3. Massive-galaxy arc search: the 20 brightest DR1 deep galaxies with
       0.2<z<0.6 and m_VIS<19.5 get an azimuthal-symmetry-subtraction
       residual analysis; connected 4-sigma residual blobs in a 0.6-3.5"
       annulus are tested for elongation beyond the PSF locus AND tangential
       alignment (the lensing signature).  Flagship: a tangentially aligned
       residual feature (misalignment 5.7 deg) at r=0.80" ~ theta_E from an
       m=14.8, z=0.261 galaxy of ~3e11 Msun.

   Caveats stated honestly: the DR1 RGS band (1.19-1.90 um) rarely covers a
   strong line at these SPE redshifts, so the SPE solutions are not
   independently verifiable in-band (the example-1/2 caveat), and DR1 VIS at
   0.18" cannot resolve mas-scale GC lenses.  The showcases are therefore
   *candidate systems selected by our own methods*, exactly the starting
   points that deeper spectroscopy / higher-resolution imaging would confirm.

E. M_GC - M_halo consistency check (Harris et al. 2017, ApJ 834, 43,
   arXiv:1707.03632) against the example-5 quasar-bias halo mass.

All figures follow the repository conventions (see make_plots in
nisp_quasar_workbench.py): numbered filenames, images rendered with
wb.render_image_cutout using the Euclid Q1 Strong Lensing Discovery
Engine display convention (MTF scaling: 99.85th-percentile clip,
stretch factor solved for a mean scaled value of 0.2; Walmsley et al.
2025, arXiv:2503.15324), 2" scale bar, RA/Dec title, NO target marker
over the object, spectra with fill_between error bands on a micron axis
in 1e-16 cgs, dpi=180, explicit axis margins so every data point and
error bar is visible, and honest limits stated in the caption/README.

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

# Showcase targets are NOT hardcoded from a confirmed-lens catalogue: Part D
# finds them at runtime with this example's own methods and caches the search
# results in <run-dir>/_cache/*.csv.  The constants below only define the
# search geometry and selection thresholds.
# Blind-search selection (DR1 deep field N, centre of the EDF-N footprint).
SEARCH_CONE = dict(ra=269.3, dec=66.1, radius_deg=0.3)
QSO_ZMIN = 1.5                       # background quasar candidates
GAL_ZMIN, GAL_ZMAX = 0.2, 1.0        # foreground deflector candidates
GAL_FLUX_MIN = 9.1                   # uJy  -> m_VIS < 21.5 (m = 23.9 - 2.5 lg f)
PAIR_SEP_LO, PAIR_SEP_HI = 0.3, 2.0  # arcsec; below 0.3" the pair is one object
# Arc-search deflector selection.
ARC_ZMIN, ARC_ZMAX = 0.2, 0.6
ARC_MAG_MAX = 19.5
ARC_FLUX_MIN = 10 ** ((23.9 - ARC_MAG_MAX) / 2.5)   # uJy
N_ARC_FIELDS = 20
ARC_ANN_LO, ARC_ANN_HI = 0.6, 3.5    # arcsec annulus around the deflector
# GC x background-galaxy alignment search.
GC_EXT_SEP_LO, GC_EXT_SEP_HI = 0.3, 2.5   # arcsec
NGC1399 = dict(ra=54.6210, dec=-35.4506)
NGC1404 = dict(ra=54.7167, dec=-35.5958)

CACHE = None
OFFLINE = False            # --no-download: never touch the archive


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Data download (cached)                                                      #
# --------------------------------------------------------------------------- #
def get_vis_cutout(label, ra, dec, radius_arcsec, release="dr1", min_radius=None,
                   attempts=None):
    """Fetch (or reuse) a VIS mosaic cutout; returns the FITS path or None.

    Data control: every downloaded file is validated (readable 2-D image,
    meaningful valid-pixel fraction) before it is accepted -- the archive
    intermittently returns empty or corrupt files, and a bad cutout must
    never silently enter the figures.  On repeated failure this returns
    None (callers skip the affected figure with a logged warning) instead
    of raising, so one flaky archive response can never abort the whole
    run and leave no plots at all.
    """
    out = CACHE / f"{label}_vis_{radius_arcsec:g}.fits"
    if out.exists() and _cutout_is_valid(out):
        return out
    # archive-independent fallback: reuse any earlier valid cutout of the
    # same field (a degraded-width figure beats a skipped one when the
    # cutout service is having one of its bad days)
    import re as _re
    _cands = []
    for _p in CACHE.glob(f"{label}_vis_*.fits"):
        _m = _re.match(rf"{label}_vis_([0-9.]+)\.fits", _p.name)
        if _m and _cutout_is_valid(_p):
            _cands.append((float(_m.group(1)), _p))
    if _cands:
        _r, _p = max(_cands)
        if _r != radius_arcsec:
            log(f"  [{label}] reusing the cached {_r:g}\" field (archive "
                "unavailable for a fresh fetch)")
        return _p
    if OFFLINE:
        log(f"  --no-download: [{label}] not in the cache; figure will be skipped")
        return None
    last = None
    # radius fallback ladder: the cutout service occasionally fails on the
    # largest cutouts of a mosaic while serving smaller ones fine, so a
    # degraded (but still wide) field beats no figure at all.  ``min_radius``
    # pins the floor: analysis fields (e.g. the 15" arc-search stamp) must
    # keep their methodological size and are never degraded.
    floor_r = min_radius if min_radius is not None else 0.35 * radius_arcsec
    radii = [radius_arcsec, radius_arcsec]
    if radius_arcsec > floor_r:
        mid = max(0.6 * radius_arcsec, floor_r)
        radii += [mid, mid]
        if mid > floor_r:
            radii += [floor_r, floor_r]
    if attempts is not None:
        radii = radii[:attempts]
    for attempt, r_try in enumerate(radii):
        out = CACHE / f"{label}_vis_{r_try:g}.fits"
        try:
            mosaic = wb.find_covering_mosaic(ra, dec, release=release, instrument="VIS")
            if mosaic is None:
                raise RuntimeError(f"no VIS mosaic covers RA={ra:.5f} Dec={dec:+.5f}")
            wb.fetch_image_cutout(ra, dec, r_try, mosaic, "VIS", out)
            if _cutout_is_valid(out):
                if r_try != radius_arcsec:
                    log(f"  [{label}] fell back to a {r_try:g}\" field after "
                        "the full-size request kept failing")
                return out
            raise RuntimeError("downloaded cutout failed validation "
                               "(empty / no valid pixels)")
        except Exception as exc:            # transient archive hiccups are common
            last = exc
            out.unlink(missing_ok=True)     # never keep a rejected file
            log(f"  [{label}] attempt {attempt + 1} ({r_try:g}\") failed: {exc}")
            time.sleep(1 + attempt)          # fast backoff: the service is
                                             # flaky, not rate-limiting us
    log(f"  WARNING: [{label}] cutout unavailable after retries ({last}); "
        "the affected figure will be skipped")
    return None


def _cutout_is_valid(fits_path):
    """Data control for a downloaded cutout: 2-D image, mostly valid pixels."""
    try:
        data, _hdr = read_cutout(fits_path)
    except Exception:
        return False
    if data.size < 400:                     # reject stub/blank responses
        return False
    valid = np.isfinite(data) & (data != 0.0)
    return float(valid.mean()) >= 0.30      # mosaic padding at edges is normal


def qc_showcase_cutout(fits_path, ra, dec, label):
    """Log the data-control record for a showcase cutout.

    Reports field of view, pixel scale, valid-pixel fraction and whether
    the target lands inside the frame with margin -- the checks that keep
    the showcase images honest (object centred, not clipped, not blank).
    """
    data, hdr = read_cutout(fits_path)
    valid = np.isfinite(data) & (data != 0.0)
    pix = abs(hdr["CD1_1"]) * 3600.0
    from astropy.wcs import WCS
    px, py = (float(v) for v in WCS(hdr).wcs_world2pix(ra, dec, 0))
    ny, nx = data.shape
    inside = (0.1 * nx <= px <= 0.9 * nx) and (0.1 * ny <= py <= 0.9 * ny)
    log(f"  [QC] {label}: {nx}x{ny} px = {nx * pix:.0f}\" x {ny * pix:.0f}\" FoV, "
        f"{pix:.2f}\"/px, valid {100 * valid.mean():.0f}%, "
        f"target at px ({px:.1f}, {py:.1f}) "
        f"{'centre-margin OK' if inside else 'NEAR EDGE -- check framing'}")
    return inside


def get_spectrum(obj_id):
    """Fetch (or reuse) the archive RGS spectrum for a source id."""
    if OFFLINE:
        raise RuntimeError(f"--no-download: no cached spectrum for {obj_id}")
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
    blk = min(block, ny, nx)                      # tiny cutouts: one block
    by, bx = max(1, ny // blk), max(1, nx // blk)
    trimmed = resid[:by * blk, :bx * blk].reshape(by, blk, bx, blk)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(trimmed, axis=(1, 3), keepdims=True)
        rms = np.sqrt(np.nanmean((trimmed - med) ** 2, axis=(1, 3)))
    good = np.isfinite(rms) & (rms > 0)
    if good.any():
        floor = np.median(rms[good])
        rms = np.where(good, rms, floor)          # invalid blocks -> typical noise
    else:
        # degenerate cutout (no block yields a usable RMS -- e.g. a mostly
        # blank archive response that slipped past validation): fall back to
        # a constant, finite noise floor instead of crashing downstream
        floor = 1e-3
        rms = np.full_like(rms, floor)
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


def fit_gclf(mag_centres, counts, counts_err, m_lo, m_hi, m_complete=None):
    """Weighted least-squares log-normal GCLF fit (bounded, with fallbacks).

    When the 50% completeness limit falls near/below the fitted turnover, the
    free 3-parameter fit is degenerate (the turnover is hidden behind the
    completeness roll-off).  The standard remedy in the GCLF literature is to
    anchor the width to the near-universal sigma ~ 1.2 mag and fit only the
    turnover and amplitude (e.g. Bassino+06 fix sigma=1.2 for Fornax fields;
    Jordán+07/Villegas+10 find sigma = 1.1-1.4 mag for Virgo/Fornax ACSVCS
    galaxies).  Pass m_complete (50% completeness magnitude) to enable that
    anchored refit; the returned popt keeps the same (m_to, sigma, amp) shape.
    """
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

    # completeness-hidden turnover -> anchored-width refit (Jordán+07 practice)
    # The free fit is degenerate when the turnover hides behind the
    # completeness roll-off (width and turnover trade off against the
    # completeness correction); the anchored fit is the literature-standard
    # resolution and is used as the primary result whenever it triggers.
    if m_complete is not None and (popt[0] > m_complete - 0.3 or perr[0] > 0.3):
        gclf_sig_fixed = lambda mag, mt, amp: lognormal_gclf(mag, mt, GCLF_SIGMA, amp)
        try:
            p2, pc2 = curve_fit(gclf_sig_fixed, m, n,
                                p0=[popt[0], popt[2]], sigma=e,
                                absolute_sigma=True,
                                bounds=([20.0, 1.0], [27.0, np.inf]), maxfev=20000)
            perr2 = np.sqrt(np.diag(pc2))
            popt = np.array([p2[0], GCLF_SIGMA, p2[1]])
            perr = np.array([perr2[0], 0.0, perr2[1]])
        except RuntimeError:
            pass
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
    d_s = chi_s / (1.0 + z_s)
    d_ls = (chi_s - chi_l) / (1.0 + z_s)
    c_km = 299792.458
    return 4.0 * math.pi * (sigma_kms / c_km) ** 2 * (d_ls / d_s) * 206264.806


# --------------------------------------------------------------------------- #
# Part D: blind lens search (own methods, no confirmed-lens catalogue)        #
# --------------------------------------------------------------------------- #
def _tap_cached(adql, cache_csv, timeout=600.0):
    """Run a TAP query once and cache the raw CSV result next to the outputs.

    If the archive is unreachable (or the query fails), fall back to the
    committed catalogue of the same name shipped with this example, so the
    figures can still be produced offline from the published results.
    """
    if cache_csv.exists() and cache_csv.stat().st_size > 10:
        return list(csv.DictReader(open(cache_csv)))
    rows = None
    if OFFLINE:
        log("  --no-download: skipping the TAP query")
    else:
        try:
            rows = wb._tap_sync_csv(adql, timeout=timeout)
        except Exception as exc:
            log(f"  WARNING: TAP query failed ({exc})")
    if rows:
        with open(cache_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return rows
    fallback = HERE / cache_csv.name
    if fallback.exists() and fallback.stat().st_size > 10:
        log(f"  WARNING: archive unavailable -- using the committed "
            f"catalogue {fallback.name}")
        return list(csv.DictReader(open(fallback)))
    cache_csv.write_text("")
    return []


def _dedupe_spe(rows):
    """Collapse the per-dither multiplicity of the SPE candidate tables."""
    best = {}
    for r in rows:
        oid = r["object_id"]
        if oid not in best or float(r.get("spe_cont_snr") or 0) > float(best[oid].get("spe_cont_snr") or 0):
            best[oid] = r
    return list(best.values())


def _uJy_to_mag(f_ujy):
    """AB magnitude from a flux in microJansky (m = 23.9 - 2.5 log10 f)."""
    return 23.9 - 2.5 * math.log10(max(float(f_ujy), 1e-12))


def _sep_arcsec(ra1, dec1, ra2, dec2):
    """Small-angle separation in arcsec (flat-sky; fields are < 1 deg)."""
    cd = math.cos(math.radians(0.5 * (dec1 + dec2)))
    return math.hypot((ra1 - ra2) * 3600.0 * cd, (dec1 - dec2) * 3600.0)


def close_pair_search(run_dir):
    """D1: blind galaxy-quasar close pairs in the DR1 deep field.

    Background quasar candidates (SPE rank 0, z > QSO_ZMIN) are cross-matched
    on the MER object_id against foreground galaxy candidates (rank 0,
    GAL_ZMIN < z < GAL_ZMAX, m_VIS < 21.5) and pairs with
    PAIR_SEP_LO < separation < PAIR_SEP_HI are kept.  This is the same
    geometric preselection that the ring-finder/arc-finder literature uses
    before any morphology or modelling step (More et al. 2016,
    arXiv:1509.06540; Jacobs et al. 2019, arXiv:1902.07071).
    """
    c = SEARCH_CONE
    circle = (f"CIRCLE('ICRS', {c['ra']}, {c['dec']}, {c['radius_deg']})")
    qso_adql = f"""
        SELECT q.object_id, q.spe_z, q.spe_z_err, q.spe_cont_snr, q.spe_subclass,
               m.right_ascension AS ra, m.declination AS dec
        FROM dr1.spectro_z_spe_qso_candidates_deep q
        JOIN dr1.mer_catalogue_deep_survey m ON q.object_id = m.object_id
        WHERE q.spe_rank = 0 AND q.spe_z > {QSO_ZMIN}
          AND 1=CONTAINS(POINT('ICRS', m.right_ascension, m.declination), {circle})"""
    gal_adql = f"""
        SELECT g.object_id, g.spe_z, g.spe_z_err, g.spe_cont_snr, g.spe_subclass,
               m.right_ascension AS ra, m.declination AS dec,
               m.flux_detection_total
        FROM dr1.spectro_z_spe_galaxy_candidates_deep g
        JOIN dr1.mer_catalogue_deep_survey m ON g.object_id = m.object_id
        WHERE g.spe_rank = 0 AND g.spe_z > {GAL_ZMIN} AND g.spe_z < {GAL_ZMAX}
          AND m.flux_detection_total > {GAL_FLUX_MIN}
          AND 1=CONTAINS(POINT('ICRS', m.right_ascension, m.declination), {circle})"""
    log("  D1: TAP close-pair search (cached; first run downloads the catalogues) ...")
    qso = _dedupe_spe(_tap_cached(qso_adql, run_dir / "_cache" / "search_qso_z_gt_1p5.csv",
                                  timeout=180.0))
    gal = _dedupe_spe(_tap_cached(gal_adql, run_dir / "_cache" / "search_gal_0p2_1p0_m21p5.csv",
                                  timeout=180.0))
    log(f"      {len(qso)} quasar candidates (z>{QSO_ZMIN}), {len(gal)} bright "
        f"({GAL_ZMIN}<z<{GAL_ZMAX}, m_VIS<21.5) deflectors")
    pairs = []
    for g in gal:
        for q in qso:
            if q["object_id"] == g["object_id"]:
                continue
            s = _sep_arcsec(float(g["ra"]), float(g["dec"]), float(q["ra"]), float(q["dec"]))
            if PAIR_SEP_LO < s < PAIR_SEP_HI:
                pairs.append(dict(sep_arcsec=s,
                                  gal_object_id=int(g["object_id"]), gal_z=float(g["spe_z"]),
                                  gal_ra=float(g["ra"]), gal_dec=float(g["dec"]),
                                  gal_flux_ujy=float(g["flux_detection_total"]),
                                  gal_vis_mag=_uJy_to_mag(g["flux_detection_total"]),
                                  qso_object_id=int(q["object_id"]), qso_z=float(q["spe_z"]),
                                  qso_ra=float(q["ra"]), qso_dec=float(q["dec"]),
                                  qso_snr=float(q["spe_cont_snr"] or 0)))
    if not pairs:
        # offline / archive-down fallback: the committed catalogue shipped
        # with this example reproduces the published search result
        for cand in (run_dir / "lens_search_close_pairs.csv",
                     HERE / "lens_search_close_pairs.csv"):
            if cand.exists() and cand.stat().st_size > 10:
                log(f"  WARNING: live D1 search empty -- loading the "
                    f"committed catalogue {cand.name}")
                pairs = [dict(sep_arcsec=float(r["sep_arcsec"]),
                              gal_object_id=int(r["gal_object_id"]),
                              gal_z=float(r["gal_z"]), gal_ra=float(r["gal_ra"]),
                              gal_dec=float(r["gal_dec"]),
                              gal_flux_ujy=float(r["gal_flux_ujy"]),
                              gal_vis_mag=float(r["gal_vis_mag"]),
                              qso_object_id=int(r["qso_object_id"]),
                              qso_z=float(r["qso_z"]), qso_ra=float(r["qso_ra"]),
                              qso_dec=float(r["qso_dec"]),
                              qso_snr=float(r["qso_snr"]))
                         for r in csv.DictReader(open(cand))]
                break
    pairs.sort(key=lambda p: (p["gal_vis_mag"], p["sep_arcsec"]))
    with open(run_dir / "lens_search_close_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)
    log(f"      {len(pairs)} close pairs with {PAIR_SEP_LO}\"-sep-{PAIR_SEP_HI}\"")
    return pairs


def pick_flagship_pair(pairs, min_sep=0.8):
    """Choose the showcase pair: among visually separable alignments (sep >
    min_sep, i.e. resolvable against the 0.18\" VIS PSF) take the brightest
    deflector; fall back to the full list if none qualify."""
    ok = [p for p in pairs if p["sep_arcsec"] >= min_sep]
    return (ok or pairs)[0] if pairs else None


def moments_ellipse(stamp, thresh_img):
    """Flux-weighted second moments above a threshold -> (a, b, theta_major)."""
    m = thresh_img > 0
    w = np.where(m, stamp, 0.0)
    tot = w.sum()
    if tot <= 0:
        return None
    ny, nx = stamp.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx, cy = (w * xx).sum() / tot, (w * yy).sum() / tot
    mxx = (w * (xx - cx) ** 2).sum() / tot
    myy = (w * (yy - cy) ** 2).sum() / tot
    mxy = (w * (xx - cx) * (yy - cy)).sum() / tot
    tr, det = mxx + myy, mxx * myy - mxy ** 2
    lam = 0.5 * (tr + math.sqrt(max(tr * tr - 4 * det, 0.0)))
    mu = 0.5 * (tr - math.sqrt(max(tr * tr - 4 * det, 0.0)))
    if mu <= 0:
        return None
    th = 0.5 * math.atan2(2 * mxy, mxx - myy)
    return math.sqrt(lam), math.sqrt(mu), th


def azimuthal_residual(resid, valid, cx, cy, r_max_arcsec, pix):
    """Circular (azimuthally symmetric) galaxy model by 1-px median annuli.

    The ring-finder idea in its simplest form (More et al. 2016): subtract the
    azimuthal median in annuli so an axisymmetric galaxy light profile
    vanishes, and any *asymmetric* residual (arc, companion, tidal feature)
    survives.  Returns (data - model) with invalid pixels zeroed.
    """
    ny, nx = resid.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rmap = np.hypot(xx - cx, yy - cy)
    rints = np.rint(rmap).astype(int)
    n_b = int(r_max_arcsec / pix) + 2
    prof = np.zeros(n_b)
    for bi in range(n_b):
        m = valid & (rints >= bi) & (rints < bi + 1)
        if m.sum() > 20:
            prof[bi] = np.median(resid[m])
    model = np.zeros_like(resid)
    inside = rmap < n_b
    model[inside] = prof[np.clip(rints, 0, n_b - 1)[inside]]
    return np.where(valid, resid - model, 0.0)


def arc_search_field(fp, deflector=None):
    """D3 for one cutout: azimuthal subtraction + matched-filter residual
    detection + elongation/tangential-alignment test of the residual blobs.

    Returns a dict with the deflector metadata and a list of residual-blob
    candidates (r, SNR, elongation, tangential misalignment).  The PSF
    elongation locus is measured from compact sources far from the deflector;
    if fewer than 5 such stars exist in the small cutout, the VIS PSF prior
    (nearly round, e <~ 0.15-0.2; Cropper et al. 2024) is used instead.
    """
    from scipy.ndimage import label as ndlabel
    data, hdr = read_cutout(fp)
    valid = np.isfinite(data) & (data != 0.0)
    if valid.mean() < 0.5:
        return None
    from astropy.stats import sigma_clipped_stats
    _, med, _ = sigma_clipped_stats(data[valid], sigma=3.0, maxiters=5)
    sub = np.where(valid, data - med, 0.0)
    bkg_map = block_map(sub, block=64, method="median", valid=valid)
    resid = np.where(valid, sub - bkg_map, 0.0)
    noise = local_noise_map(sub, valid=valid)
    pix = abs(hdr["CD1_1"]) * 3600.0
    xs, ys, _ = detect_sources(resid, noise)
    cat = aperture_photometry(resid, xs, ys)
    if not len(cat):
        return None
    gx, gy = cat[np.argmax(cat[:, 2]), :2]
    dres = azimuthal_residual(resid, valid, gx, gy, ARC_ANN_HI + 2.5, pix)
    # PSF elongation locus from compact detections > 4" from the deflector
    e_star = []
    ny, nx = resid.shape
    for i in range(len(cat)):
        x0i, y0i = int(cat[i, 0]), int(cat[i, 1])
        S = 6
        if not (S < x0i < nx - S and S < y0i < ny - S):
            continue
        if math.hypot(cat[i, 0] - gx, cat[i, 1] - gy) * pix < 4.0:
            continue
        if not valid[y0i - S:y0i + S, x0i - S:x0i + S].all():
            continue
        me = moments_ellipse(resid[y0i - S:y0i + S, x0i - S:x0i + S],
                             resid[y0i - S:y0i + S, x0i - S:x0i + S] > 3.0 * np.median(noise))
        if me is None:
            continue
        a, b, _ = me
        if a < 4.0:
            e_star.append(1 - b / a)
    e_star = np.array(e_star) if e_star else np.array([0.15])
    e_cut = max(float(np.percentile(e_star, 95)), 0.35)
    # connected 4-sigma residual blobs in the lensing annulus
    yy, xx = np.mgrid[0:ny, 0:nx]
    rmap = np.hypot(xx - gx, yy - gy) * pix
    sig_map = np.where(valid, dres / noise, 0.0)
    mask = ((sig_map > 4.0) & (rmap > ARC_ANN_LO) & (rmap < ARC_ANN_HI) & valid)
    lab, nlab = ndlabel(mask)
    cands = []
    for bi in range(1, nlab + 1):
        m = lab == bi
        if m.sum() < 15:
            continue
        fl = dres[m]
        tot = fl.sum()
        snr = tot / math.sqrt((noise[m] ** 2).sum())
        bx = (xx[m] * fl).sum() / tot
        by = (yy[m] * fl).sum() / tot
        me = moments_ellipse(np.where(m, dres, 0.0), m.astype(float))
        if me is None:
            continue
        a, b, th = me
        rr = math.hypot(bx - gx, by - gy) * pix
        tang_th = math.atan2(by - gy, bx - gx) + math.pi / 2
        dphi = abs((th - tang_th + math.pi / 2) % math.pi - math.pi / 2)
        cands.append(dict(r_arcsec=round(rr, 2), snr=round(float(snr), 1),
                          elongation=round(float(1 - b / a), 2),
                          a_arcsec=round(float(a) * pix, 2),
                          tangential_misalignment_deg=round(math.degrees(dphi), 1),
                          dx_arcsec=round(float((bx - gx) * pix), 2),
                          dy_arcsec=round(float((by - gy) * pix), 2)))
    out = dict(deflector=deflector or {}, pix_scale=round(pix, 3), e_cut=round(e_cut, 3),
               arc_candidates=cands)
    out["deflector"].update(dict(x=float(gx), y=float(gy)))
    return out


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
    global OFFLINE
    OFFLINE = bool(args.no_download)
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
    # NB: kept under its own name -- `gal_rows` is later reassigned to the
    # D1 deflector-search rows (different columns) in Part D.
    xmatch_gal_rows = [r for r in xmatch if r["catalog"].startswith("galaxy")]
    gal_rows = list(xmatch_gal_rows)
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
        f = get_vis_cutout(name, gal["ra"], gal["dec"], radius, attempts=8)
        if f is None:
            log(f"  WARNING: {name}: DR1 VIS imaging unavailable after "
                "retries -- this field is skipped")
            continue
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

    # GC selection: ... (guarded: skipped if either field is unavailable)
    prof_all = None          # set by the analysis below; None -> no fig 02
    n_total = None           # GC-system totals (Part B); None -> row omitted
    m_gc_tot = None
    if len(results) == 2:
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
        m50 = float(np.interp(0.5, comp[::-1], mag_grid[::-1]))
        popt, perr = fit_gclf(centres, corr, corr_err, GCLF_FIT_LO, GCLF_FIT_HI,
                              m_complete=m50)
        m_to, sig_m, amp = popt
        anchored = perr[1] == 0.0
        log(f"    GCLF fit over {GCLF_FIT_LO}-{GCLF_FIT_HI} mag: "
            f"m_VIS(TO) = {m_to:.2f} +/- {perr[0]:.2f} (AB), "
            + (f"sigma anchored at {sig_m:.2f} mag (Jordán+07: 1.1-1.4; turnover hidden "
               f"behind the m50={m50:.2f} completeness roll-off)"
               if anchored else f"sigma = {sig_m:.2f} +/- {perr[1]:.2f} mag"))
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

    else:
        log("  WARNING: Part B analysis skipped (one or both VIS fields unavailable); figures 02 and the D2 search cannot run")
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
    log("Part D -- blind lens search with our own methods")
    log("=" * 70)

    # --- D1: galaxy-quasar close pairs in the DR1 deep field ------------ #
    pairs = close_pair_search(run_dir)
    summary["n_close_pairs"] = len(pairs)
    summary["n_qso_deep_cone"] = None
    flagship_pair = pick_flagship_pair(pairs)
    fp_pair = None
    spec_pair = {}
    pair_iau = ""
    pair_theta_e_sis = float("nan")
    if flagship_pair is None:
        log("  WARNING: close-pair search returned no pairs -- figures 04/05 "
            "will be skipped (check the archive/TAP)")
    else:
        fp_pair = get_vis_cutout("pairlens", flagship_pair["gal_ra"],
                                 flagship_pair["gal_dec"], 150.0, min_radius=75.0)
        if fp_pair is not None:
            qc_showcase_cutout(fp_pair, flagship_pair["gal_ra"], flagship_pair["gal_dec"],
                               "pairlens (fig 04)")
        spec_pair = {}
        for role in ("gal", "qso"):
            try:
                spec_pair[role] = get_spectrum(flagship_pair[f"{role}_object_id"])
            except RuntimeError as exc:
                log(f"      WARNING: no {role} spectrum: {exc}")
        pair_iau = wb.iau_style_designation(flagship_pair["gal_ra"], flagship_pair["gal_dec"])
        # lensing scale of the deflector: theta_E of an SIS with sigma = 220 km/s
        # (an L* elliptical; the honest expectation for this m=18.2 galaxy)
        pair_theta_e_sis = theta_e_sis_arcsec(220.0, flagship_pair["gal_z"], flagship_pair["qso_z"])
        log(f"  D1 flagship pair: deflector OBJ {flagship_pair['gal_object_id']} "
            f"(z={flagship_pair['gal_z']:.3f}, m={flagship_pair['gal_vis_mag']:.2f}) + "
            f"quasar candidate OBJ {flagship_pair['qso_object_id']} "
            f"(z={flagship_pair['qso_z']:.3f}, S/N={flagship_pair['qso_snr']:.0f}) "
            f"at {flagship_pair['sep_arcsec']:.2f}\"")
        log(f"      SIS theta_E (sigma=220 km/s) = {pair_theta_e_sis:.2f}\": the compact "
            f"source sits OUTSIDE this radius, so the pair is consistent with either "
            f"a chance alignment / physical companion or a wider-image lensing "
            f"configuration -- confirmation needs deeper spectroscopy")
        summary["pairlens_sep"] = flagship_pair["sep_arcsec"]
        summary["pairlens_theta_e_sis220"] = pair_theta_e_sis

    # --- D2: lensing statistics across the full blind GC sample ---------- #
    # He+18 (arXiv:1707.01849) method: every blind GC candidate gets a mass and
    # a point-mass theta_E, the GC x extended-source alignments are tested
    # against a local-background chance null, and the perturber surface density
    # at the Einstein radius is compared with the He+18 Virgo measurements.
    from astropy.wcs import WCS as _WCS
    gc_alignments = []
    gc_lens = None
    gc_sample = None                       # per-GC rows for the statistics figure
    summary["n_gc_ext_alignments"] = 0
    if "ngc1399" in results and "ngc1404" in results:
        resB = results["ngc1399"]
        wcsB = _WCS(resB["hdr"])
        catB, magsB = resB["cat"], resB["mags"]
        concB = catB[:, 3]
        is_gc = gc_sel["ngc1399"]
        is_ext = (~((concB > resB["c_lo"]) & (concB < resB["c_hi"]))) & (concB > resB["c_hi"])
        # extended = concentration above the PSF locus (galaxy-like)
        gc_idx = np.nonzero(is_gc)[0]
        ext_idx = np.nonzero(is_ext)[0]

        # per-GC lensing catalogue: mass + point-mass theta_E for EVERY
        # candidate in both blind fields (the sample, not a single showcase)
        gc_sample = []
        for name_ in ("ngc1399", "ngc1404"):
            r_ = results[name_]
            wcs_ = _WCS(r_["hdr"])
            rad_ = np.hypot(r_["cat"][gc_sel[name_], 0] - r_["cx"],
                            r_["cat"][gc_sel[name_], 1] - r_["cy"]) * r_["pix"]
            for i_ in np.nonzero(gc_sel[name_])[0][rad_ < r_["r_safe"]]:
                x_, y_ = r_["cat"][i_, :2]
                ra_, dec_ = (float(v) for v in wcs_.wcs_pix2world(x_, y_, 0))
                mv_ = float(r_["mags"][i_]) - FORNAX_DM
                m_ = MEAN_GC_MASS * 10 ** (-0.4 * (mv_ - MV_TO))
                gc_sample.append(dict(ra=ra_, dec=dec_, m_vis=float(r_["mags"][i_]),
                                      mv=mv_, mass=m_,
                                      theta_e=theta_e_point_mass_z(m_, z_l_fornax, z_s_fornax),
                                      host=name_))
        with open(run_dir / "gc_lensing_catalogue.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["ra_deg", "dec_deg", "vis_ab_mag", "M_V", "mass_msun",
                        "theta_e_arcsec_zs1", "host_field"])
            for g_ in gc_sample:
                w.writerow([f"{g_['ra']:.6f}", f"{g_['dec']:.6f}", f"{g_['m_vis']:.2f}",
                            f"{g_['mv']:+.2f}", f"{g_['mass']:.2e}",
                            f"{g_['theta_e']:.5f}", g_["host"]])
        gm_ = np.array([g_["mass"] for g_ in gc_sample])
        gt_ = np.array([g_["theta_e"] for g_ in gc_sample])
        summary["n_gc_lensing_sample"] = len(gc_sample)
        summary["gc_theta_e_max"] = float(gt_.max()) if len(gc_sample) else None
        summary["gc_theta_e_mean"] = float(gt_.mean()) if len(gc_sample) else None
        log(f"  D2: per-GC lensing catalogue for {len(gc_sample)} blind GC candidates "
            f"(both fields) -> gc_lensing_catalogue.csv")
        log(f"      mass {gm_.min():.1e}-{gm_.max():.1e} Msun (median "
            f"{np.median(gm_):.1e}); point-mass theta_E (z_s={z_s_fornax:.1f}) "
            f"{gt_.min() * 1000:.1f}-{gt_.max() * 1000:.1f} mas -- ALL far below the "
            f"~180 mas VIS PSF (He+18: GC lenses are a VLBI-scale effect)")
        log(f"      {int(np.sum(gm_ > 1e6))}/{len(gc_sample)} candidates more massive "
            f"than 1e6 Msun")

        # GC x extended-source alignments within the methodological window
        gc_world = wcsB.pixel_to_world(catB[gc_idx, 0], catB[gc_idx, 1])
        ext_world = wcsB.pixel_to_world(catB[ext_idx, 0], catB[ext_idx, 1])
        for i, cw in zip(gc_idx, gc_world):
            d = ext_world.separation(cw).arcsec
            for j, dd in zip(ext_idx, d):
                if GC_EXT_SEP_LO < dd < GC_EXT_SEP_HI:
                    gc_alignments.append(dict(gc_mag=float(magsB[i]), ext_mag=float(magsB[j]),
                                              sep=round(float(dd), 2), idx_gc=i, idx_ext=j))
        gc_alignments.sort(key=lambda a: (a["gc_mag"], a["sep"]))
        summary["n_gc_ext_alignments"] = len(gc_alignments)
        log(f"  D2: {len(gc_alignments)} GC x extended-source alignments in "
            f"{GC_EXT_SEP_LO}\"-{GC_EXT_SEP_HI}\" from the {len(gc_idx)} NGC 1399 "
            f"GC candidates")

        # chance null from the LOCAL background: count extended sources in a
        # 2-10" annulus around each GC (a global density would miss the
        # galaxy-centred clustering of the ext population)
        ext_xy = catB[ext_idx, :2].astype(float)
        n_exp = 0.0
        for gi in gc_idx:
            gx_, gy_ = catB[gi, 0], catB[gi, 1]
            d_ = np.hypot(ext_xy[:, 0] - gx_, ext_xy[:, 1] - gy_) * resB["pix"]
            ring = (d_ > GC_EXT_SEP_HI) & (d_ < 10.0)
            area_ring = math.pi * (10.0 ** 2 - GC_EXT_SEP_HI ** 2)
            if ring.sum() and area_ring > 0:
                n_exp += (ring.sum() / area_ring) * math.pi * \
                    (GC_EXT_SEP_HI ** 2 - GC_EXT_SEP_LO ** 2)
        n_exp = float(n_exp)
        # PRIMARY chance null: position-angle randomisation. Rotating each GC
        # position about the cluster centre by a random angle preserves both
        # radial profiles (GC system and field population) and therefore
        # accounts for the inward surface-density gradient that makes the
        # annulus estimator (above) a lower bound on the chance rate.
        rng_ = np.random.default_rng(20774)          # deterministic null
        cx_, cy_ = resB["cx"], resB["cy"]
        gxy_ = catB[gc_idx, :2].astype(float)
        exy_ = catB[ext_idx, :2].astype(float)
        rg_ = np.hypot(gxy_[:, 0] - cx_, gxy_[:, 1] - cy_)
        pg_ = np.arctan2(gxy_[:, 1] - cy_, gxy_[:, 0] - cx_)
        n_null = np.empty(200)
        h_, w_ = resB["valid"].shape
        for k_ in range(len(n_null)):
            pa_ = pg_ + rng_.uniform(0.0, 2.0 * np.pi, size=len(pg_))
            gx_ = cx_ + rg_ * np.cos(pa_)
            gy_ = cy_ + rg_ * np.sin(pa_)
            # coverage weighting: rotated GCs that land outside the validated
            # area are dropped and the pair count rescaled to the full sample
            xi_ = np.clip(np.round(gx_).astype(int), 0, w_ - 1)
            yi_ = np.clip(np.round(gy_).astype(int), 0, h_ - 1)
            keep_ = resB["valid"][yi_, xi_]
            dd_ = np.hypot(gx_[keep_][:, None] - exy_[None, :, 0],
                           gy_[keep_][:, None] - exy_[None, :, 1]) * resB["pix"]
            n_pairs_ = int(np.sum((dd_ > GC_EXT_SEP_LO) & (dd_ < GC_EXT_SEP_HI)))
            # rescale to the full sample size (kept / total)
            n_null[k_] = n_pairs_ * (len(gx_) / max(int(keep_.sum()), 1))
        null_mean, null_std = float(n_null.mean()), float(n_null.std(ddof=1))
        p_rot = float((np.sum(n_null >= len(gc_alignments)) + 1) / (len(n_null) + 1))
        # expected number of alignments actually produced by lensing:
        # per GC the lensing cross-section is pi*theta_E^2 (mas^2 scale)
        xsec_l = float(np.sum(math.pi * gt_ ** 2))          # arcsec^2, whole sample
        dens_ext = len(ext_idx) / (math.pi * resB["r_safe"] ** 2)
        n_lens_exp = xsec_l * dens_ext
        summary["gc_align_obs"] = len(gc_alignments)
        summary["gc_align_chance_exp"] = n_exp              # annulus cross-check
        summary["gc_align_null_mean"] = null_mean
        summary["gc_align_null_std"] = null_std
        summary["gc_align_p_rot"] = p_rot
        summary["gc_align_lensing_exp"] = float(n_lens_exp)
        np.save(run_dir / "_cache" / "gc_align_null.npy", n_null)
        log(f"      chance null (PA randomisation, 200 draws): "
            f"{null_mean:.1f} +/- {null_std:.1f} expected vs "
            f"{len(gc_alignments)} observed (p = {p_rot:.3f})")
        log(f"      annulus cross-check (local 2-10\" density, gradient-free): "
            f"{n_exp:.1f} expected")
        log(f"      alignments actually expected from lensing: {n_lens_exp:.1e} -- "
            f"chance superpositions outnumber lensing events by ~"
            f"{math.pi * GC_EXT_SEP_HI ** 2 / max(np.mean(math.pi * gt_ ** 2), 1e-12):.0f}x "
            f"at VIS resolution (the excess over chance, if significant, is "
            f"physical GC clustering with galaxy light/substructure -- still "
            f"~10^4x above the lensing expectation)")

        # flagship of the alignment list (kept for the statistics figure and
        # the comparison table; no VIS cutout is fetched for it)
        gca = gc_alignments[0] if gc_alignments else None
        if gca is not None:
            gx_, gy_ = catB[gca["idx_gc"], :2]
            gc_ra, gc_dec = (float(v) for v in wcsB.wcs_pix2world(gx_, gy_, 0))
            mv = gca["gc_mag"] - FORNAX_DM
            gc_mass = MEAN_GC_MASS * 10 ** (-0.4 * (mv - MV_TO))
            gc_theta_e = theta_e_point_mass_z(gc_mass, z_l_fornax, z_s_fornax)
            gc_lens = dict(gc_mag=gca["gc_mag"], ext_mag=gca["ext_mag"], sep=gca["sep"],
                           ra=gc_ra, dec=gc_dec, mv=mv, mass=gc_mass, theta_e=gc_theta_e,
                           iau=wb.iau_style_designation(gc_ra, gc_dec))
            summary["gclens_mass"] = gc_mass
            summary["gclens_theta_e"] = gc_theta_e
        with open(run_dir / "lens_search_gc_alignments.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["gc_vis_mag", "ext_source_vis_mag", "separation_arcsec",
                        "gc_ra_deg", "gc_dec_deg"])
            for a in gc_alignments[:50]:
                x_, y_ = catB[a["idx_gc"], :2]
                ra_, dec_ = (float(v) for v in wcsB.wcs_pix2world(x_, y_, 0))
                w.writerow([f"{a['gc_mag']:.2f}", f"{a['ext_mag']:.2f}", f"{a['sep']:.2f}",
                            f"{ra_:.6f}", f"{dec_:.6f}"])

    else:
        log("  WARNING: D2 skipped (Part B imaging unavailable)")
        gc_alignments = []
        gc_lens = None
        gc_sample = None

    # --- D3: massive-galaxy arc search ----------------------------------- #
    # deflectors: brightest galaxies from the cached D1 catalogue, 0.2<z<0.6
    gal_rows = _dedupe_spe(_tap_cached("", run_dir / "_cache" / "search_gal_0p2_1p0_m21p5.csv",
                                       timeout=180.0)
                           ) if (run_dir / "_cache" / "search_gal_0p2_1p0_m21p5.csv").exists() else []
    arc_sel = [g for g in gal_rows
               if ARC_ZMIN < float(g["spe_z"]) < ARC_ZMAX
               and float(g["flux_detection_total"]) > ARC_FLUX_MIN]
    arc_sel.sort(key=lambda g: -float(g["flux_detection_total"]))
    arc_sel = arc_sel[:N_ARC_FIELDS]
    log(f"  D3: arc search over the {len(arc_sel)} brightest "
        f"({ARC_ZMIN}<z<{ARC_ZMAX}, m_VIS<{ARC_MAG_MAX:g}) DR1 deep galaxies ...")
    arc_results = []
    for k, g in enumerate(arc_sel):
        label = f"arc{k:02d}"
        try:
            fp = get_vis_cutout(label, float(g["ra"]), float(g["dec"]), 15.0,
                                min_radius=15.0, attempts=3)  # annulus needs 15"
        except RuntimeError as exc:
            log(f"      {label}: cutout unavailable ({exc})")
            continue
        if fp is None:                       # archive down for this field
            log(f"      {label}: cutout unavailable, field skipped")
            continue
        try:
            r = arc_search_field(fp, deflector=dict(object_id=int(g["object_id"]),
                                                    z=float(g["spe_z"]),
                                                    ra=float(g["ra"]), dec=float(g["dec"]),
                                                    flux_ujy=float(g["flux_detection_total"]),
                                                    vis_mag=_uJy_to_mag(g["flux_detection_total"])))
        except Exception as exc:       # one pathological field never kills the run
            log(f"      {label}: arc search failed ({exc})")
            continue
        if r is not None:
            arc_results.append(r)
            for c in r["arc_candidates"]:
                log(f"      {label}: blob r={c['r_arcsec']}\" SNR={c['snr']} "
                    f"e={c['elongation']} tangential misalignment="
                    f"{c['tangential_misalignment_deg']:.1f} deg")
    # rank: tangential alignment (small misalignment) + high SNR + elongated
    best_arc = None
    for r in arc_results:
        for c in r["arc_candidates"]:
            if c["elongation"] <= r["e_cut"] or c["snr"] < 8.0:
                continue
            score = c["snr"] * math.cos(math.radians(c["tangential_misalignment_deg"])) \
                * (c["elongation"] - r["e_cut"] + 0.1)
            if best_arc is None or score > best_arc[0]:
                best_arc = (score, r, c)
    arc_showcase = None
    if best_arc is not None:
        _, r, c = best_arc
        d = r["deflector"]
        # SIS velocity dispersion implied if the blob radius ~ theta_E
        z_l_, z_s_ = d["z"], 1.5
        chi_l, chi_s = cosmos_distances(z_l_), cosmos_distances(z_s_)
        d_s = chi_s / (1 + z_s_)
        d_ls = (chi_s - chi_l) / (1 + z_s_)
        sig_imp = 299792.458 * math.sqrt(c["r_arcsec"] / (4 * math.pi * 206264.806) * d_s / d_ls)
        arc_showcase = dict(deflector=d, cand=c, sigma_implied=sig_imp,
                            iau=wb.iau_style_designation(d["ra"], d["dec"]))
        log(f"      flagship arc: OBJ {d['object_id']} (z={d['z']:.3f}, "
            f"m={d['vis_mag']:.2f}, {arc_showcase['iau']}): tangential blob at "
            f"r={c['r_arcsec']}\", SNR={c['snr']}, e={c['elongation']}, "
            f"misalignment {c['tangential_misalignment_deg']:.1f} deg; "
            f"sigma_SIS implied ~{sig_imp:.0f} km/s if the blob radius ~ theta_E")
        summary["arc_r"] = c["r_arcsec"]
        summary["arc_sigma_implied"] = sig_imp
        # residual diagnostic figure (skip gracefully if the archive is down)
        fshow = get_vis_cutout("arcshow", d["ra"], d["dec"], 15.0)
        if fshow is None:
            log("      WARNING: no showcase field for the flagship arc; "
                "figure 06 will be skipped")
            arc_showcase = None
        else:
            data_a, hdr_a = read_cutout(fshow)
            valid_a = np.isfinite(data_a) & (data_a != 0.0)
            _, med_a, _ = sigma_clipped_stats(data_a[valid_a], sigma=3.0, maxiters=5)
            sub_a = np.where(valid_a, data_a - med_a, 0.0)
            bkg_a = block_map(sub_a, block=64, method="median", valid=valid_a)
            resid_a = np.where(valid_a, sub_a - bkg_a, 0.0)
            dres_a = azimuthal_residual(resid_a, valid_a, r["deflector"]["x"],
                                        r["deflector"]["y"], ARC_ANN_HI + 2.5,
                                        abs(hdr_a["CD1_1"]) * 3600.0)
            np.save(run_dir / "_cache" / "arcshow_residual.npy", dres_a)
            np.save(run_dir / "_cache" / "arcshow_resid_raw.npy", resid_a)
            np.save(run_dir / "_cache" / "arcshow_hdr.npy", np.array([abs(hdr_a["CD1_1"]) * 3600.0]))
    with open(run_dir / "lens_search_arc_candidates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["field_object_id", "deflector_z", "deflector_vis_mag",
                    "blob_r_arcsec", "blob_snr", "blob_elongation",
                    "tangential_misalignment_deg"])
        for r in arc_results:
            for c in r["arc_candidates"]:
                w.writerow([r["deflector"].get("object_id", ""), f"{r['deflector'].get('z', 0):.3f}",
                            f"{r['deflector'].get('vis_mag', 0):.2f}", c["r_arcsec"], c["snr"],
                            c["elongation"], c["tangential_misalignment_deg"]])
    summary["n_arc_fields"] = len(arc_results)
    summary["n_arc_candidates"] = sum(len(r["arc_candidates"]) for r in arc_results)

    # ------------------------------------------------------------------ #
    log("=" * 70)
    log("Figures")
    log("=" * 70)
    # remove stale figure outputs first: a figure that gets skipped this run
    # (e.g. its cutout fetch failed) must never leave an outdated PNG behind
    for old in sorted(run_dir.glob("[0-9][0-9]_*.png")):
        old.unlink()
        log(f"  removed stale output {old.name}")

    # house plot style (same palette/conventions as examples/04_snr_survey)
    C_DATA, C_LIT, C_GREY, C_MODEL = "#c62828", "#1565c0", "#9e9e9e", "#212121"
    C_ACC, C_ALT = "#2ca02c", "#ff7f0e"

    def panel_label(ax, letter, color="#212121"):
        """(a)/(b)/(c) panel tag, top-left; use white on dark sky panels."""
        ax.text(0.012, 0.985, f"({letter})", transform=ax.transAxes,
                fontsize=13, fontweight="bold", va="top", ha="left",
                color=color)

    def footnote(fig, text, x=0.055, y=0.012):
        """Small grey caption line at the figure foot (repo convention)."""
        fig.text(x, y, text, fontsize=8, color="#555555", va="bottom")

    # --- Figure 01: unobstructed DR1 VIS field of NGC 1399 --------------- #
    f1399 = get_vis_cutout("ngc1399", NGC1399["ra"], NGC1399["dec"], 260.0)
    if f1399 is not None:
        qc_showcase_cutout(f1399, NGC1399["ra"], NGC1399["dec"], "ngc1399 (fig 01)")
        try:
            wb.render_image_cutout(f1399, NGC1399["ra"], NGC1399["dec"],
                                   run_dir / "01_ngc1399_vis_field.png",
                                   "NGC 1399 and its globular-cluster system (Fornax)",
                                   mark_target=False, stretch="mtf", style="showcase",
                                   mtf_mean=0.30, mtf_clip=99.9, denoise=True)
        except Exception as exc:
            log(f"  WARNING: figure 01 rendering failed ({exc})")
    else:
        log("  WARNING: skipping figure 01 (no imaging)")

    if prof_all is not None:            # needs the Part B photometry
        # --- Figure 02: GC population (house style, cf. examples/04) --------- #
        fig = plt.figure(figsize=(17.5, 6.2))
        gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 0.8, 1.1], wspace=0.27,
                              left=0.055, right=0.985, top=0.78, bottom=0.185)
        axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
        ax = axs[0]
        err_d = np.sqrt(np.maximum(prof_all[:, 2], 1.0)) / prof_all[:, 3]
        ax.errorbar(r_mid, prof_all[:, 1], yerr=err_d, fmt="o-", color=C_DATA,
                    ms=5, elinewidth=1.1, capsize=2, zorder=3,
                    label="GC candidates (raw)")
        ax.plot(r_mid[okp], dens[okp], "s--", color=C_LIT, ms=5, zorder=4,
                label="background-subtracted")
        ax.axhline(bkg, color="0.35", ls="--", lw=1.0,
                   label=f"control field {bkg:.1f} arcmin$^{{-2}}$")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(0.8 * r_mid.min(), 1.3 * r_mid.max())
        ax.set_ylim(0.3, 2.2 * np.nanmax(prof_all[:, 1] + err_d))
        ax.set_xlabel(r"radius from NGC 1399 [$''$]")
        ax.set_ylabel(r"surface density [arcmin$^{-2}$]")
        ax.set_title("Radial profile", fontsize=12)
        ax.grid(alpha=0.2, which="both", lw=0.4)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        panel_label(ax, "a")

        ax = axs[1]
        ax.plot(mag_grid, comp, "o-", ms=4, color=C_ACC)
        ax.axhline(0.5, color="0.6", ls=":")
        ax.set_xlabel("VIS AB magnitude of injected point source")
        ax.set_ylabel("recovered fraction")
        ax.set_title("Injection completeness", fontsize=12)
        ax.set_xlim(mag_grid.min() - 0.2, mag_grid.max() + 0.2)
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.2)
        # completeness decreases with magnitude: interpolate on the reversed arrays
        order = np.argsort(comp)
        m50 = float(np.interp(0.5, comp[order], mag_grid[order]))
        ax.annotate(f"50% at m = {m50:.2f}", xy=(m50, 0.5),
                    xytext=(m50 - 2.4, 0.22), fontsize=9,
                    arrowprops=dict(arrowstyle="->", lw=0.8))
        panel_label(ax, "b")
        summary["completeness_m50"] = m50

        ax = axs[2]
        ax.errorbar(centres, corr, yerr=corr_err, fmt="o", color=C_DATA, ms=5,
                    elinewidth=1.1, capsize=2, zorder=3,
                    label="background- & completeness-corrected")
        mm = np.linspace(21.5, 26.6, 200)
        ax.plot(mm, lognormal_gclf(mm, *popt), "-", color=C_LIT, lw=1.6,
                label="log-normal GCLF fit")
        ax.axvline(expected_to, color="0.35", ls="--",
                   label=f"expected turnover (Jord\u00e1n+07) {expected_to:.2f}")
        ax.axvline(m50, color=C_ACC, ls=":", label=f"50% completeness {m50:.2f}")
        ax.set_xlabel("VIS AB magnitude")
        ax.set_ylabel("N per 0.25 mag bin (8\u2013235\u2033)")
        ax.set_title("Globular-cluster luminosity function", fontsize=12)
        ax.set_xlim(21.5, 26.6)
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_ylim(-2, 2.2 * np.nanmax(corr + corr_err))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.text(0.97, 0.60,
                f"$m_\\mathrm{{TO}} = {m_to:.2f} \\pm {perr[0]:.2f}$\n"
                f"$\\sigma = {sig_m:.2f} \\pm {perr[1]:.2f}$\n"
                f"$N_\\mathrm{{GC}}(88'') \\approx {n_in:.0f}$",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="#999999", alpha=0.9))
        panel_label(ax, "c")
        fig.suptitle("The globular-cluster system of NGC 1399, measured blind "
                     "in DR1 VIS", fontsize=13, y=0.97)
        fig.text(0.055, 0.015,
                 "Blind PSF-matched photometry; control field NGC 1404. "
                 "References: Dirsch+03 (arXiv:astro-ph/0301223); "
                 "Jord\u00e1n+07 (ApJS 169, 213); Bertin & Arnouts 1996 "
                 "(A&AS 117, 393).",
                 fontsize=8, color="#555555")
        fig.savefig(run_dir / "02_gc_population.png", dpi=180)
        plt.close(fig)
    else:
        log("  WARNING: skipping figure 02 (Part B photometry unavailable)")

    # GC candidate catalogue CSV (needs the Part B photometry)
    if "ngc1399" in results and "ngc1399" in gc_sel:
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

    # --- Figure 03: GC lensing statistics (the whole blind sample) ------- #
    # Cosmological-GC-paper panels (cf. Dirsch+03 GCLF/profiling, Jordán+07,
    # He+18 perturber statistics) -- computed from the Part B photometry and
    # literature anchors, no archive imaging needed.
    if gc_sample is not None and len(gc_sample) > 10:
        gm = np.array([g["mass"] for g in gc_sample])
        gt = np.array([g["theta_e"] for g in gc_sample])
        gmags = np.array([g["m_vis"] for g in gc_sample])
        fig = plt.figure(figsize=(17.5, 12.4))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.0],
                              wspace=0.24, hspace=0.30,
                              left=0.06, right=0.945, top=0.885, bottom=0.115)
        axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
        fig.suptitle("Globular clusters as strong lenses: the DR1 blind Fornax sample",
                     fontsize=13, y=0.965)

        # (a) GC mass function dN/dlogM (raw counts; the mass scale comes from
        # the GCLF calibration.  The completeness roll-off is marked: only the
        # massive tail is fully sampled, the fainter bins are lower limits.)
        bins_m = np.logspace(4.3, 6.8, 13)
        hist_m, edges_m = np.histogram(gm, bins=bins_m)
        cent_m = 0.5 * (edges_m[:-1] + edges_m[1:])
        m50_ = float(np.interp(0.5, comp[::-1], mag_grid[::-1]))
        width_m = np.diff(edges_m)
        dn = hist_m / width_m
        dn_err = np.sqrt(hist_m) / width_m
        okm = hist_m > 0
        axa.errorbar(cent_m[okm], dn[okm], yerr=dn_err[okm], fmt="o", color=C_DATA,
                     ms=5, elinewidth=1.1, capsize=2, zorder=3,
                     label="blind DR1 VIS sample (both fields)")
        axa.axvline(10 ** (0.4 * (m50_ - (FORNAX_DM + MV_TO))) * MEAN_GC_MASS,
                    color=C_ACC, ls=":", lw=1.4,
                    label=f"50% completeness (m_VIS={m50_:.2f}) -- "
                          "fainter bins are lower limits")
        axa.axvline(MEAN_GC_MASS, color=C_LIT, ls="--", lw=1.2,
                    label=r"classic mean GC mass $2{-}3\times10^5$ M$_\odot$ "
                          "(Harris 1991; McLaughlin & van der Marel 2005)")
        axa.set_xscale("log"); axa.set_yscale("log")
        axa.set_xlim(0.6 * bins_m[0], 1.6 * bins_m[-1])
        axa.set_ylim(0.4 * float(np.nanmin(dn[okm])),
                     2.4 * max(float(np.nanmax(dn[okm])), float(np.nanmax(dn_err[okm]))))
        axa.set_xlabel(r"GC mass [M$_\odot$]")
        axa.set_ylabel(r"dN/dlogM [M$_\odot^{-1}$]")
        axa.set_title("Mass function of the blind GC sample", fontsize=12)
        axa.legend(fontsize=8.5, loc="lower left", frameon=False)
        panel_label(axa, "a")

        # (b) theta_E vs mass for every GC: all mas-scale
        mm = np.logspace(4.3, 6.9, 200)
        axb.plot(mm, [theta_e_point_mass_z(m_, z_l_fornax, z_s_fornax) for m_ in mm],
                 "-", color=C_MODEL, lw=1.3,
                 label=f"point mass, $z_l$={z_l_fornax:.4f}, $z_s$={z_s_fornax:.1f}")
        axb.plot(gm, gt, "o", color=C_DATA, ms=3.5, alpha=0.55, zorder=2,
                 label=f"{len(gc_sample)} blind GC candidates")
        axb.axhline(0.18, color=C_ACC, ls=":", lw=1.3,
                    label="VIS PSF FWHM ~ 0.18\"")
        axb.set_xscale("log"); axb.set_yscale("log")
        axb.set_xlim(0.6 * mm[0], 1.6 * mm[-1])
        axb.set_ylim(2e-4, 2e-1)
        axb.set_xlabel(r"GC mass [M$_\odot$]")
        axb.set_ylabel(r"$\theta_E$ [$''$]")
        axb.set_title(r"Every GC is a mas-scale lens ($\theta_E \ll$ PSF)", fontsize=12)
        axb.legend(fontsize=8.5, loc="lower right", frameon=False)
        panel_label(axb, "b")

        # (c) chance-alignment null: the PA-randomisation distribution of the
        # GC x extended-source pair count, with the observed count marked --
        # the standard randomisation-test presentation (He+18)
        n_obs = summary.get("gc_align_obs", len(gc_alignments))
        n_ch = summary.get("gc_align_null_mean", summary.get("gc_align_chance_exp", float("nan")))
        s_ch = summary.get("gc_align_null_std", 0.0)
        n_le = summary.get("gc_align_lensing_exp", float("nan"))
        p_ch = summary.get("gc_align_p_rot", float("nan"))
        null_path = run_dir / "_cache" / "gc_align_null.npy"
        if null_path.exists():
            n_null_f = np.load(null_path)
            axc.hist(n_null_f, bins=25, color=C_GREY, alpha=0.9, zorder=2,
                     label=f"PA-randomised null ({len(n_null_f)} draws)")
            axc.axvline(float(n_ch), color=C_MODEL, ls="--", lw=1.2, zorder=3)
            axc.axvline(float(n_obs), color=C_DATA, lw=1.8, zorder=4,
                        label=f"observed pairs ({n_obs:.0f})")
            xmax = max(float(n_obs), float(np.max(n_null_f)))
            axc.set_xlim(0.0, 1.12 * xmax)
            axc.set_ylim(0, 1.25 * float(np.max(np.histogram(n_null_f, bins=25)[0])))
            axc.text(n_obs, 1.02, f"  p = {p_ch:.3f}", color=C_DATA,
                     fontsize=9, ha="left", va="bottom", transform=axc.get_xaxis_transform())
            axc.legend(fontsize=8.5, loc="upper right", frameon=False)
            axc.text(0.03, 0.95,
                     f"null: {n_ch:.0f} $\\pm$ {s_ch:.0f};  lensing expectation "
                     f"{n_le:.1e} pairs",
                     transform=axc.transAxes, ha="left", va="top", fontsize=8,
                     color="0.25")
        else:
            # cache missing (e.g. --no-download rerun): fall back to the
            # summary moments of the same deterministic null
            axc.errorbar([n_ch], [0.5], xerr=[[2 * s_ch], [2 * s_ch]],
                         fmt="o", color=C_GREY, ms=7, elinewidth=1.2, capsize=4,
                         zorder=3, label="PA-randomised null $\\pm$ 2$\\sigma$")
            axc.errorbar([n_obs], [0.5], fmt="o", color=C_DATA, ms=7,
                         zorder=4, label=f"observed pairs ({n_obs:.0f})")
            axc.set_xlim(0, 1.25 * max(n_obs, n_ch + 2 * s_ch))
            axc.set_ylim(0, 1)
            axc.set_yticks([])
            axc.legend(fontsize=8.5, loc="upper right", frameon=False)
        axc.set_xlabel("GC $\\times$ extended-source pairs within 0.3$''$--2.5$''$")
        axc.set_ylabel("draws")
        axc.set_title("Alignment test vs PA-randomised null", fontsize=12)
        panel_label(axc, "c")

        # (d) the redshift bridge to the repo's quasar cosmology (examples/04)
        zl_grid = np.linspace(0.005, 1.2, 200)
        th_gc_z = [theta_e_point_mass_z(1e6, zl_, 1.5) for zl_ in zl_grid]
        axd.plot(zl_grid, np.array(th_gc_z) * 1000.0, "-", color="#212121", lw=1.4,
                 label=r"$10^6$ M$_\odot$ compact lens, $z_s=1.5$")
        # DR1 quasar candidate redshift distribution (example 4 cosmology demo)
        # shown as a normalised marginal strip along the bottom -- no twin axis
        qcos = HERE.parent / "04_snr_survey" / "quasar_cosmology_counts.csv"
        if qcos.exists():
            with open(qcos) as fh_:
                qrows = [r for r in csv.DictReader(fh_)]
            qz = np.array([float(r["z_mid"]) for r in qrows])
            qn = np.array([float(r["dN/dz_per_deg2"]) for r in qrows])
            axins = axd.inset_axes([0.09, 0.13, 0.46, 0.09])
            axins.fill_between(qz, 0, qn / qn.max(), color=C_LIT, alpha=0.40, lw=0)
            axins.set_xticks([]); axins.set_yticks([])
            for sp in axins.spines.values():
                sp.set_color("#9e9e9e"); sp.set_linewidth(0.7)
            axins.text(0.99, 1.35, "DR1 quasar $z$ distribution (example 4)",
                       transform=axins.transAxes, ha="right", va="bottom",
                       fontsize=7.5, color=C_LIT)
        axd.axhline(1.87, color=C_DATA, ls="--", lw=1.3,
                    label="quasar halo $\\theta_E$ ~ 1.9$''$ (repo D1 flagship)")
        axd.axvline(z_l_fornax, color=C_ACC, ls=":", lw=1.3,
                    label=f"Fornax $z$={z_l_fornax:.4f}")
        axd.set_yscale("log")
        axd.set_xlim(0, 1.2)
        axd.set_ylim(3e-3, 30)
        axd.set_xlabel("lens redshift $z_l$")
        axd.set_ylabel(r"$\theta_E$ [mas]")
        axd.set_title("Why GC lenses stay mas-scale at any plausible $z_l$",
                      fontsize=12)
        axd.legend(fontsize=8.5, loc="upper left", frameon=False)
        panel_label(axd, "d")

        footnote(fig, "GC masses from m_VIS via the GCLF (Jordán+07/Villegas+10, "
                      "arXiv:1004.2883); null test after He+18 (arXiv:1707.01849); "
                      "point-mass $\\theta_E$.",
                 y=0.012)
        fig.savefig(run_dir / "03_gc_lensing_statistics.png", dpi=180)
        plt.close(fig)
        summary["figures_note_03"] = "statistical GC lensing figure (no VIS cutout)"

    else:
        log("  WARNING: skipping figure 03 (blind GC photometry unavailable)")

    # --- Figure 04: the galaxy-quasar close pair, unobstructed ------------ #
    # --- Figure 04: the galaxy-quasar close pair, unobstructed ------------ #
    if fp_pair is not None:
        try:
            # journal presentation of a lens candidate (two panels): the wide
            # context field with the deflector centred, and a zoom on the pair
            # itself.  The z ~ 6 quasar is a VIS dropout, so its position is
            # marked with a thin dashed circle in otherwise empty sky --
            # nothing is drawn over the deflector or any detected feature.
            from astropy.wcs import WCS as _WCSp
            from astropy.coordinates import SkyCoord as _SCp
            data_p, hdr_p = read_cutout(fp_pair)
            _w = _WCSp(hdr_p)
            _pxg, _pyg = _w.world_to_pixel(_SCp(flagship_pair["gal_ra"],
                                                flagship_pair["gal_dec"], unit="deg"))
            _pxq, _pyq = _w.world_to_pixel(_SCp(flagship_pair["qso_ra"],
                                                flagship_pair["qso_dec"], unit="deg"))
            _pxg, _pyg = (float(np.asarray(_pxg).reshape(-1)[0]),
                          float(np.asarray(_pyg).reshape(-1)[0]))
            _pxq, _pyq = (float(np.asarray(_pxq).reshape(-1)[0]),
                          float(np.asarray(_pyq).reshape(-1)[0]))
            try:
                from astropy.wcs.utils import proj_plane_pixel_scales as _pps
                pix_p = float(np.mean(np.abs(_pps(_w)))) * 3600.0
            except Exception:
                pix_p = abs(float(hdr_p.get("CD1_1", 0.1))) * 3600.0 or 0.1
            # wide panel: MTF stretch solved on the full field, with the
            # brighter setting (mean 0.30, 99.9% clip) so the deflector and
            # its envelope stay plainly visible in a noise-dominated field
            # where a foreground star would otherwise set the clip
            # (display tuning only -- see caption)
            # denoise before display: noise-based sky removal + PSF-matched
            # filtering (Akhlaghi & Ichikawa 2015, arXiv:1505.01664), the same
            # calibrated kernel as the example-7 significance maps -- a display
            # and detection aid for the faint envelope, noted in the caption
            try:
                data_p = wb.denoise_vis_snr_map(
                    data_p, pix_scale=pix_p, psf_fwhm=VIS_PSF_FWHM)[0]
            except RuntimeError as _exc:
                log(f"  note: figure 04 wide panel left raw ({_exc})")
            shown_p = wb.mtf_display_scale(data_p, mean_target=0.30,
                                           clip_percentile=99.9)
            ny_p, nx_p = data_p.shape
            # zoom: ~24" square centred on the pair midpoint, clamped inside
            # the field, cropped from the RAW pixels and display-scaled
            # locally -- a global stretch solved on the whole field renders
            # a small crop almost entirely black, and a 12" crop is only
            # ~120 VIS pixels, which pixelates badly when displayed large.
            half_z = max(40, int(round(12.0 / pix_p)))
            half_z = min(half_z, (min(nx_p, ny_p) - 1) // 2)
            zx0 = min(max(int(round(0.5 * (_pxg + _pxq))) - half_z, 0), nx_p - 2 * half_z - 1)
            zy0 = min(max(int(round(0.5 * (_pyg + _pyq))) - half_z, 0), ny_p - 2 * half_z - 1)
            zoom_raw = data_p[zy0:zy0 + 2 * half_z + 1, zx0:zx0 + 2 * half_z + 1]
            # the crop is display-scaled locally (a global stretch solved on
            # the whole field renders a small crop almost entirely black); the
            # sky + PSF-matched denoising was already applied to data_p above,
            # so the zoom inherits it
            zoom_p = wb.mtf_display_scale(zoom_raw, mean_target=0.30,
                                          clip_percentile=99.5)

            fig = plt.figure(figsize=(13.4, 7.0))
            gs4 = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.12,
                                   left=0.045, right=0.985, top=0.86, bottom=0.22)
            axw = fig.add_subplot(gs4[0, 0])
            axz = fig.add_subplot(gs4[0, 1])
            axw.imshow(shown_p, origin="lower", cmap="gray", aspect="equal")
            axz.imshow(zoom_p, origin="lower", cmap="gray", aspect="equal")
            for ax_ in (axw, axz):
                ax_.set_xticks([]); ax_.set_yticks([])
                for sp in ax_.spines.values():
                    sp.set_color("#bbbbbb"); sp.set_linewidth(0.8)
            # quasar position marker: thin dashed circle on empty sky (zoom only)
            axz.add_patch(plt.Circle((_pxq - zx0, _pyq - zy0), 8, fill=False,
                                     color=C_ACC, ls="--", lw=1.1))

            def _bar4(ax_, shape_, arcsec, pix):
                bp = arcsec / pix
                xb, yb = 0.08 * shape_[1], 0.08 * shape_[0]
                ax_.plot([xb, xb + bp], [yb, yb], color="white", lw=2.2)
                ax_.text(xb + bp / 2, yb + 0.018 * shape_[0], f"{arcsec:g}\u2033",
                         color="white", ha="center", va="bottom", fontsize=10)
            _bar4(axw, data_p.shape, 10.0, pix_p)
            _bar4(axz, zoom_p.shape, 2.0, pix_p)
            wb._add_ne_compass(axw, _w, data_p.shape)
            axw.set_title(f"DR1 VIS \u2014 {nx_p * pix_p:.0f}\u2033 field, deflector centred",
                          fontsize=12)
            axz.set_title(f"{2 * half_z * pix_p:.0f}\u2033 zoom on the pair", fontsize=12)
            panel_label(axw, "a", color="white")
            panel_label(axz, "b", color="white")
            fig.suptitle(f"Quasar-lens candidate {pair_iau}", fontsize=13, y=0.95)
            fig.text(0.045, 0.155,
                     f"Deflector: OBJ {flagship_pair['gal_object_id']}, z = {flagship_pair['gal_z']:.3f}, "
                     f"m_VIS = {flagship_pair['gal_vis_mag']:.2f}; z = {flagship_pair['qso_z']:.3f} "
                     f"quasar candidate {flagship_pair['sep_arcsec']:.2f}\u2033 away (dashed circle, VIS dropout).\n"
                     f"{pix_p:.2f}\u2033/px \u00b7 MTF display stretch, solved per panel "
                     f"(arXiv:2503.15324) \u00b7 sky + PSF-matched denoised display "
                     f"(arXiv:1505.01664) \u00b7 "
                     f"RA={flagship_pair['gal_ra']:.5f}\u00b0 Dec={flagship_pair['gal_dec']:+.5f}\u00b0",
                     fontsize=8, color="#555555", va="top")
            fig.savefig(run_dir / "04_quasarlens_vis.png", dpi=180)
            plt.close(fig)
        except Exception as exc:
            log(f"  WARNING: figure 04 rendering failed ({exc})")
    else:
        log("  WARNING: skipping figure 04 (no imaging)")

    # --- Figure 05: NISP spectra of the pair ------------------------------ #
    fig, axs = plt.subplots(2, 1, figsize=(12, 8))
    for ax, role, col, letter in ((axs[0], "qso", C_DATA, "a"),
                                  (axs[1], "gal", C_LIT, "b")):
        fp_spec = spec_pair.get(role)
        if fp_spec is None:
            ax.text(0.5, 0.5, "no published RGS spectrum", transform=ax.transAxes,
                    ha="center", fontsize=10)
            continue
        with fits.open(fp_spec) as h:
            hdu = h[1]
            wl = np.asarray(hdu.data["WAVELENGTH"], float)
            fl = np.asarray(hdu.data["SIGNAL"], float) * float(hdu.header.get("FSCALE", 1e-16))
            er = np.sqrt(np.maximum(np.asarray(hdu.data["VAR"], float), 0.0)) \
                * float(hdu.header.get("FSCALE", 1e-16))
        x = wl / 1e4
        z_sp = flagship_pair[f"{role}_z"]
        role_name = "quasar candidate" if role == "qso" else "deflector galaxy"
        ax.plot(x, fl / 1e-16, lw=1.0, color=col,
                label=f"{role_name}, SPE $z = {z_sp:.3f}$")
        ax.fill_between(x, (fl - er) / 1e-16, (fl + er) / 1e-16, alpha=0.16,
                        linewidth=0, color=col, label=r"$1\sigma$ error band")
        ax.set_xlim(wl.min() / 1e4, wl.max() / 1e4)
        ax.margins(y=0.3)
        ax.set_xlabel("Observed wavelength [\u00b5m]")
        ax.set_ylabel(r"$f_\lambda$ [$10^{-16}$ erg s$^{-1}$ cm$^{-2}$ \u00c5$^{-1}$]")
        ax.set_title(f"{role_name} \u2014 OBJ_ID {flagship_pair[f'{role}_object_id']}",
                     fontsize=12)
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=9, frameon=False)
        for rest, name in ((1215.67, "Ly$\\alpha$"), (1549.06, "CIV"),
                           (1908.7, "CIII]"), (2798.75, "MgII"),
                           (6562.8, "H$\\alpha$"), (5006.8, "[OIII]")):
            wob = rest * (1 + z_sp) / 1e4
            if wl.min() / 1e4 < wob < wl.max() / 1e4:
                ax.axvline(wob, color="0.4", ls="--", lw=0.8)
                ax.text(wob, ax.get_ylim()[1] * 0.9, name, rotation=90, fontsize=7,
                        va="top", ha="right", color="0.3")
        panel_label(ax, letter)
    fig.suptitle("NISP RGS spectra of the flagship close-pair components",
                 fontsize=13, y=0.97)
    fig.text(0.05, 0.012,
             "Caveat: the RGS band (1.19\u20131.90 \u00b5m) contains no strong "
             "emission line at these SPE redshifts, so the SPE solutions are "
             "not independently verifiable in-band \u2014 stated as a limitation.\n"
             "Continuum levels: quasar candidate ~0.07, deflector galaxy ~1.16 "
             "($10^{-16}$ erg s$^{-1}$ cm$^{-2}$ \u00c5$^{-1}$).",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(run_dir / "05_quasarlens_spectra.png", dpi=180)
    plt.close(fig)

    # --- Figure 06: the massive-galaxy arc candidate ---------------------- #
    # Two panels, in the repo image style: the unobstructed VIS cutout (left)
    # and the azimuthal-symmetry residual the arc search actually works on
    # (right) -- the standard presentation of ring-finder detections
    # (More et al. 2016, arXiv:1509.06540).
    # wide-context showcase field for the display panel (the arc SEARCH
    # itself stays on its methodological 15\" field, whose residual map is
    # shown on the right); fall back to the search-sized field if the wide
    # fetch fails so the figure is still produced
    farc = None
    if arc_showcase is not None:
        d = arc_showcase["deflector"]
        farc = get_vis_cutout("arcshow_wide", d["ra"], d["dec"], 60.0)
        if farc is not None:
            qc_showcase_cutout(farc, d["ra"], d["dec"], "arcshow_wide (fig 06)")
        if farc is None:
            farc = get_vis_cutout("arcshow", d["ra"], d["dec"], 15.0)
        if farc is None:
            log("  WARNING: skipping figure 06 (no imaging)")
            arc_showcase = None              # skip the whole figure cleanly
    if arc_showcase is not None and farc is not None:
        data_g, hdr_g = read_cutout(farc)
        # centre the deflector in the wide showcase panel: archive cutouts can
        # come back mosaic-clipped and off-centre, so crop to the largest
        # deflector-centred square that fits (same rule as render_image_cutout)
        try:
            from astropy.wcs import WCS as _WCSw
            from astropy.coordinates import SkyCoord as _SCw
            _w = _WCSw(hdr_g)
            _px, _py = _w.world_to_pixel(_SCw(d["ra"], d["dec"], unit="deg"))
            _px = float(np.asarray(_px).reshape(-1)[0])
            _py = float(np.asarray(_py).reshape(-1)[0])
            _ny, _nx = data_g.shape
            if 0 <= _px < _nx and 0 <= _py < _ny:
                _half = int(min(_px, _py, _nx - 1 - _px, _ny - 1 - _py))
                if 50 <= _half < _nx // 2:
                    _cx, _cy = int(round(_px)), int(round(_py))
                    data_g = data_g[_cy - _half:_cy + _half + 1,
                                    _cx - _half:_cx + _half + 1]
                    if hdr_g.get("CRPIX1") is not None:
                        hdr_g["CRPIX1"] = float(hdr_g["CRPIX1"]) - _cx + _half
                    if hdr_g.get("CRPIX2") is not None:
                        hdr_g["CRPIX2"] = float(hdr_g["CRPIX2"]) - _cy + _half
        except Exception:
            pass
        dres_g = np.load(run_dir / "_cache" / "arcshow_residual.npy")
        pix_g = abs(hdr_g["CD1_1"]) * 3600.0
        fig, (axl, axr) = plt.subplots(1, 2, figsize=(15.5, 7.6))
        # left: SLDE MTF display scaling (arXiv:2503.15324), with the
        # brighter setting (mean 0.30, 99.9% clip) so the deflector and any
        # faint tangential feature stay plainly visible; right:
        # percentile-asinh diagnostic map of the residual (signed).
        # same denoising treatment as figure 04: sky + PSF-matched filter
        # before the MTF stretch (Akhlaghi & Ichikawa 2015, arXiv:1505.01664);
        # the residual panel on the right is computed from the raw stack
        try:
            data_g = wb.denoise_vis_snr_map(
                data_g, pix_scale=pix_g, psf_fwhm=VIS_PSF_FWHM)[0]
        except RuntimeError as _exc:
            log(f"  note: figure 06 left panel left raw ({_exc})")
        shown_l = wb.mtf_display_scale(data_g, mean_target=0.30,
                                       clip_percentile=99.9)
        axl.imshow(shown_l, origin="lower", cmap="gray", aspect="equal")
        axl.set_xticks([]); axl.set_yticks([])
        for sp in axl.spines.values():
            sp.set_color("#bbbbbb"); sp.set_linewidth(0.8)
        # compass instead of a colour bar: display scaling belongs in the
        # caption (Nature/A+A convention); the residual panel stays
        # quantitative
        v0, v1 = np.nanpercentile(dres_g[np.isfinite(dres_g)], [1.0, 99.8])
        im_r = axr.imshow(np.arcsinh(np.clip((dres_g - v0) / (v1 - v0), 0.0, None)),
                          origin="lower", cmap="gray", aspect="equal")
        cb = fig.colorbar(im_r, ax=axr, fraction=0.046, pad=0.04)
        cb.set_label("arcsinh(residual)", fontsize=9)
        for ax, img in ((axl, data_g), (axr, dres_g)):
            bar_pix = 2.0 / pix_g
            x0, y0 = 0.08 * img.shape[1], 0.08 * img.shape[0]
            ax.plot([x0, x0 + bar_pix], [y0, y0], color="white", lw=2)
            ax.text(x0 + bar_pix / 2, y0 + 0.02 * img.shape[0], "2\u2033", color="white",
                    ha="center", va="bottom", fontsize=10)
        axr.set_xlabel("x [px]")
        axr.set_ylabel("y [px]")
        try:
            from astropy.wcs import WCS as _WCS6
            wb._add_ne_compass(axl, _WCS6(hdr_g), data_g.shape)
        except Exception:
            pass
        axl.set_title(f"DR1 VIS field \u2014 {arc_showcase['iau']}", fontsize=11)
        axr.set_title("Azimuthal-symmetry residual (arc-search map)\n"
                      f"tangential blob: r = {arc_showcase['cand']['r_arcsec']:.2f}\", "
                      f"SNR = {arc_showcase['cand']['snr']:.0f}, "
                      f"misalign {arc_showcase['cand']['tangential_misalignment_deg']:.1f}\u00b0",
                      fontsize=11)
        # thin dashed circle at the blob position on the residual panel only
        # (diagnostic map, not the showcase image \u2014 standard ring-finder
        # presentation, More et al. 2016)
        bx = d["x"] + arc_showcase["cand"]["dx_arcsec"] / pix_g
        by = d["y"] + arc_showcase["cand"]["dy_arcsec"] / pix_g
        axr.add_patch(plt.Circle((bx, by), 6.0, fill=False, color=C_ACC,
                                 ls="--", lw=1.0))
        panel_label(axl, "a", color="white")
        panel_label(axr, "b", color="white")
        fig.suptitle("Massive-galaxy lens candidate: VIS field and arc-search residual",
                     fontsize=13, y=0.97)
        fig.text(0.05, 0.012,
                 f"Deflector OBJ {d['object_id']}: z = {d['z']:.3f}, m_VIS = {d['vis_mag']:.2f}; "
                 f"blob r = {arc_showcase['cand']['r_arcsec']:.2f}\" \u2248 \u03b8_E, SNR = {arc_showcase['cand']['snr']:.0f}, "
                 f"\u03c3_SIS \u2248 {arc_showcase['sigma_implied']:.0f} km/s (unconfirmed candidate).\n"
                 "Methods: Gavazzi+14 (arXiv:1404.4409); More+16 (arXiv:1509.06540); "
                 "VIS display: SLDE MTF scaling (arXiv:2503.15324); left panel "
                 "sky + PSF-matched denoised (arXiv:1505.01664), residual from the raw stack.",
                 fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0.085, 1, 0.90))
        fig.savefig(run_dir / "06_galaxylens_vis.png", dpi=180)
        plt.close(fig)

    # --- Figure 07: blind-search statistics ------------------------------- #
    fig = plt.figure(figsize=(17.5, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.0], wspace=0.30,
                          left=0.05, right=0.985, top=0.78, bottom=0.20)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax = axs[0]
    if pairs:                              # needs the D1 TAP search
        seps = np.array([p["sep_arcsec"] for p in pairs])
        gmags = np.array([p["gal_vis_mag"] for p in pairs])
        qzs = np.array([p["qso_z"] for p in pairs])
        sc = ax.scatter(seps, gmags, c=qzs, cmap="viridis", s=42,
                        edgecolor="k", linewidths=0.4, zorder=3)
        ax.plot([flagship_pair["sep_arcsec"]], [flagship_pair["gal_vis_mag"]],
                marker="*", ms=17, color=C_DATA, mec="k", mew=0.8, zorder=5,
                ls="none", label=f"flagship pair {flagship_pair['sep_arcsec']:.2f}\"")
        ax.set_xlim(0.2, 2.1)
        ax.set_ylim(np.max(gmags) + 0.4, np.min(gmags) - 0.4)  # inverted: bright up
        ax.set_xlabel("pair separation [arcsec]")
        ax.set_ylabel("deflector $m_\\mathrm{VIS}$ [mag]")
        ax.set_title(f"D1: {len(seps)} quasar $\\times$ galaxy close pairs",
                     fontsize=12)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("quasar SPE $z$", fontsize=9)
        panel_label(ax, "a")
    else:
        ax.text(0.5, 0.5, "D1 unavailable (archive/TAP)",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, color="0.35")

    ax_c = axs[1]
    # arc candidates vs the PSF elongation locus
    if arc_results:
        ecuts = [r["e_cut"] for r in arc_results]
        allc = [(c, r) for r in arc_results for c in r["arc_candidates"]]
        if allc:
            cs, rs = zip(*allc)
            sc = ax_c.scatter([c["r_arcsec"] for c in cs],
                              [c["elongation"] for c in cs],
                              c=[c["snr"] for c in cs], cmap="viridis", s=42,
                              edgecolor="k", linewidths=0.4, zorder=3)
            ax_c.axhline(float(np.mean(ecuts)), color=C_DATA, ls="--", lw=1.3,
                         label=f"PSF-locus elongation cut $\\approx$"
                               f"{np.mean(ecuts):.2f}")
            if arc_showcase is not None:
                c = arc_showcase["cand"]
                ax_c.scatter([c["r_arcsec"]], [c["elongation"]], marker="*",
                             s=260, color=C_DATA, edgecolor="k", zorder=5,
                             label="flagship arc candidate")
            ax_c.set_xlabel("distance from deflector centre [arcsec]")
            ax_c.set_ylabel("residual-blob elongation 1$-$b/a")
            ax_c.set_ylim(0, 1.05)
            ax_c.set_xlim(0.4, 3.7)
            ax_c.legend(fontsize=8, frameon=False, loc="upper left")
    ax_c.set_title("D3: residual blobs vs the PSF locus", fontsize=12)
    ax_c.grid(alpha=0.2)
    if ax_c.collections:
        cb = fig.colorbar(ax_c.collections[0], ax=ax_c, fraction=0.046, pad=0.02)
        cb.set_label("residual SNR", fontsize=9)
    panel_label(ax_c, "b")

    ax = axs[2]
    # GC x extended-source alignments: separation vs GC brightness
    if gc_alignments:
        ga_seps = np.array([a["sep"] for a in gc_alignments])
        ga_gmag = np.array([a["gc_mag"] for a in gc_alignments])
        ga_emag = np.array([a["ext_mag"] for a in gc_alignments])
        sc = ax.scatter(ga_seps, ga_gmag, c=ga_emag, cmap="viridis", s=42,
                        edgecolor="k", linewidths=0.4, zorder=3)
        if gc_lens is not None:
            ax.plot([gc_lens["sep"]], [gc_lens["gc_mag"]], marker="*", ms=17,
                    color=C_DATA, mec="k", mew=0.8, zorder=5, ls="none",
                    label=f"flagship GC alignment {gc_lens['sep']:.2f}\"")
        ax.set_xlim(0.2, 2.6)
        ax.set_ylim(np.max(ga_gmag) + 0.4, np.min(ga_gmag) - 0.4)  # bright up
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("extended source $m_\\mathrm{VIS}$", fontsize=9)
    ax.set_xlabel("GC $\\rightarrow$ extended-source separation [arcsec]")
    ax.set_ylabel("GC $m_\\mathrm{VIS}$ [mag]")
    ax.set_title("D2: GC $\\times$ background-galaxy alignments", fontsize=12)
    ax.grid(alpha=0.2)
    panel_label(ax, "c")
    fig.suptitle("Blind strong-lens search with the pipeline's own methods",
                 fontsize=13, y=0.97)
    fig.text(0.05, 0.015,
             "Methods: close pairs, More+16 (arXiv:1509.06540); arcs, Gavazzi+14 "
             "(arXiv:1404.4409); GC alignments, He+18 (arXiv:1707.01849).",
             fontsize=8, color="#555555")
    fig.savefig(run_dir / "07_lens_search_statistics.png", dpi=180)
    plt.close(fig)

    # --- Figure 08: lensing regime ---------------------------------------- #
    fig, ax = plt.subplots(figsize=(11.5, 8.0))
    ax.plot(masses, th_fornax, "-", color=C_LIT, lw=1.6,
            label="point mass at Fornax (D$_l$=19.7 Mpc, $z_s$=1)")
    ax.plot(masses, th_6505, "-", color=C_DATA, lw=1.6,
            label=(f"point mass at $z={z_d_ngc6505}$ (NGC 6505), $z_s$=0.406"))
    ax.plot(masses, th_ecl, "-", color="#9467bd", lw=1.6,
            label=(f"point mass at $z={ECLIPSE['z_deflector']}$ (DR1 deflectors)"))
    sig = 303.0
    th_sis_6505 = theta_e_sis_arcsec(sig, z_d_ngc6505, z_s_6505)
    ax.plot(masses, [th_sis_6505] * len(masses),
            "--", color=C_DATA, lw=1.2,
            label=rf"SIS, $\sigma$={sig:.0f} km/s (NGC 6505)")
    sig2 = 250.0
    th_sis_ecl = theta_e_sis_arcsec(sig2, z_d_eclipse, z_s_eclipse)
    ax.plot(masses, [th_sis_ecl] * len(masses),
            "--", color="#9467bd", lw=1.2,
            label=rf"SIS, $\sigma$={sig2:.0f} km/s (typical DR1 deflector)")
    # resolution bands: dotted lines, consistently labelled at the right edge
    for res_name, res_val, col in (("VIS PSF 0.18\u2033", VIS_PSF_FWHM, "#333333"),
                                   ("HST ~0.08\u2033", 0.08, "#777777"),
                                   ("VLBI ~1 mas (He+18)", HE2018_MAS, "#000000")):
        ax.axhline(res_val, color=col, ls=":", lw=1.4)
        ax.text(2.6e13, res_val * 1.35, res_name, fontsize=8, color=col,
                ha="right", va="bottom")
    # literature anchors
    th_gc_max = theta_e_point_mass_z(1e7, z_l_fornax, z_s_fornax)
    ax.plot([1e7], [th_gc_max], "o", color=C_LIT, ms=7)
    ax.plot([2.1e11], [NGC6505["theta_e"]], "*", color=C_DATA, ms=16)
    ax.annotate("NGC 6505 (O'Riordan+25): $\\theta_E$=2.5\u2033",
                xy=(2.1e11, NGC6505["theta_e"]), xytext=(4e8, 8.0), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.errorbar([3e11], [ECLIPSE["theta_e_median"]],
                yerr=[[ECLIPSE["theta_e_lo"]], [ECLIPSE["theta_e_hi"]]],
                fmt="s", color="#9467bd", ms=8, capsize=4)
    ax.annotate(f"DR1 ECLIPSE median (Lines+26): $\\theta_E$="
                f"{ECLIPSE['theta_e_median']}\u2033",
                xy=(3e11, ECLIPSE["theta_e_median"]), xytext=(5e8, 0.30),
                fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.9))
    # our own blind-search showcases (Part D), kept visually distinct
    z_eff = 1.48
    th_qso_halo = theta_e_point_mass_z(3.0e12, z_eff, 2.5)
    ax.plot([3e12], [th_qso_halo], "D", color=C_ACC, ms=9, mec="k", mew=0.7,
            zorder=5)
    ax.annotate("example-5 quasar halo\n(3e12 $h^{-1}$ M$_\\odot$ @ $z$=1.48)",
                xy=(3e12, th_qso_halo), xytext=(2e11, 5.5), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.9))
    if gc_lens is not None:
        ax.plot([gc_lens["mass"]], [gc_lens["theta_e"]], "o", color=C_LIT,
                ms=10, mec="k", mew=0.9, zorder=5)
        ax.annotate("star-cluster regime (mas-scale):\n"
                    f"our GC-lens candidate ({gc_lens['mass']:.0e} M$_\\odot$ "
                    f"$\\rightarrow$ {gc_lens['theta_e']:.3f}\u2033), max-mass GC "
                    f"($10^7$ $\\rightarrow$ {th_gc_max:.3f}\u2033)",
                    xy=(gc_lens["mass"], gc_lens["theta_e"]),
                    xytext=(1.2e8, 0.0045), fontsize=9,
                    arrowprops=dict(arrowstyle="->", lw=0.9))
    if arc_showcase is not None:
        ax.plot([1e11], [arc_showcase["cand"]["r_arcsec"]], "^", color=C_ALT,
                ms=11, mec="k", mew=0.9, zorder=5)
        ax.annotate(f"our arc candidate: blob r={arc_showcase['cand']['r_arcsec']}\"\n"
                    f"~ $\\theta_E$ ($\\sigma \\sim {arc_showcase['sigma_implied']:.0f}$ km/s)",
                    xy=(1e11, arc_showcase["cand"]["r_arcsec"]), xytext=(1.5e11, 0.035),
                    fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e5, 3e13)
    ax.set_ylim(1e-4, 20.0)
    ax.set_xlabel("lens mass [M$_\\odot$]")
    ax.set_ylabel(r"$\theta_E$ [arcsec]")
    ax.set_title("Einstein radius vs lens mass \u2014 star clusters lens at mas "
                 "scale, galaxies at arcseconds", fontsize=13)
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    ax.grid(alpha=0.25, which="both", lw=0.4)
    fig.text(0.06, 0.012,
             "Point-mass $\\theta_E$ with proper comoving distances; black-edged "
             "markers are this example's blind-search candidates (unconfirmed). "
             "GC perturber rates: He+18 (arXiv:1707.01849).",
             fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(run_dir / "08_lensing_regime.png", dpi=180)
    plt.close(fig)

    # --- Figure 09: literature comparison (SLDE x spectroscopy) ----------- #
    fig = plt.figure(figsize=(17.5, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.05, 1.0], wspace=0.34,
                          left=0.05, right=0.985, top=0.76, bottom=0.22)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    ax = axs[0]
    qz, qsnr = [], []
    for r in qso_rows:
        if r["spe_z"]:
            qz.append(float(r["spe_z"]))
            qsnr.append(float(r["spe_cont_snr"] or 0))
    qz = np.array(qz); qsnr = np.array(qsnr)
    ax.scatter(qz, qsnr, s=30, color=C_LIT, edgecolor="k", linewidths=0.3,
               zorder=3)
    ax.axvline(np.median(z_qso), color=C_DATA, ls="--", lw=1.4,
               label=f"median $z$ = {np.median(z_qso):.2f}")
    ax.set_xlim(0, 8)
    ax.set_yscale("log")
    ax.set_ylim(max(1.0, np.min(qsnr[qsnr > 0]) / 1.5), np.max(qsnr) * 2.5)
    ax.set_xlabel("primary SPE redshift of the quasar-classified spectrum")
    ax.set_ylabel("continuum S/N of the NISP spectrum")
    ax.set_title(f"{len(qso_rows)} of {len(lenses)} A/B lenses have a\n"
                 "quasar-classified NISP spectrum", fontsize=11)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.text(0.03, 0.42,
            f"$z>5$ tail: {int((z_qso > 5).sum())} objects",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color="0.25")
    panel_label(ax, "a")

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
                color=C_LIT, alpha=0.7)
    ax.axhline(ECLIPSE["theta_e_median"], color="#9467bd", ls="--",
               label=f"DR1 ECLIPSE median {ECLIPSE['theta_e_median']}\u2033 (Lines+26)")
    ax.plot([z_d_ngc6505], [NGC6505["theta_e"]], "*", color=C_DATA, ms=15,
            label="NGC 6505 (O'Riordan+25)")
    ax.set_xlabel("$z$ of the quasar-classified spectrum")
    ax.set_ylabel(r"modelled $\theta_E$ [$''$]")
    ax.set_title(f"modelled Einstein radii for the {len(th_vals)}\n"
                 "spectroscopically-cross-matched lenses", fontsize=11)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.margins(y=0.35)
    ax.set_yscale("log")
    panel_label(ax, "b")

    ax = axs[2]
    dz, dth, dth_err = [], [], []
    for r in xmatch_gal_rows:
        if not r["spe_z"] or float(r["spe_z"]) >= 1.0:
            continue
        t = theta_e.get(id_by_object.get(r["lens_object_id"], ""))
        if t is None:
            continue
        dz.append(float(r["spe_z"]))
        dth.append(t[0])
        dth_err.append([t[0] - t[1], t[2] - t[0]])
    dz = np.array(dz); dth = np.array(dth)
    dth_err = np.array(dth_err).T
    ax.errorbar(dz, dth, yerr=dth_err, fmt="o", ms=5, color=C_ACC,
                elinewidth=1.1, capsize=2, mec="k", mew=0.4, zorder=3)
    ax.axvline(ECLIPSE["z_deflector"], color="#9467bd", ls="--",
               label=f"ECLIPSE deflector median $z$={ECLIPSE['z_deflector']} "
                     f"(photo-z; Lines+26)")
    ax.axhline(ECLIPSE["theta_e_median"], color="#9467bd", ls=":", lw=1.2,
               label=f"ECLIPSE median $\\theta_E$={ECLIPSE['theta_e_median']}\"")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, np.max(dth + dth_err[1]) * 1.25)
    ax.set_xlabel("galaxy $z_\\mathrm{spec}$ at the deflector position ($<1$)")
    ax.set_ylabel("modelled $\\theta_E$ [$''$]")
    ax.set_title(f"{len(z_defl)} A/B lenses have a galaxy\nspectrum with "
                 f"$z_\\mathrm{{spec}} < 1$ ({len(dz)} with modelled $\\theta_E$)",
                 fontsize=11)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    panel_label(ax, "c")
    fig.suptitle("Literature benchmark: SLDE lens sample $\\times$ Euclid "
                 "spectroscopy", fontsize=13, y=0.97)
    fig.text(0.05, 0.015,
             "Part D showcases use our own methods, not this catalogue. SLDE: "
             "Walmsley+25 (arXiv:2503.15324); counts: Lines+26 (arXiv:2611.15883); "
             "first Euclid lens: O'Riordan+25 (arXiv:2502.06505).",
             fontsize=8, color="#555555")
    fig.savefig(run_dir / "09_lens_sample_statistics.png", dpi=180)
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
        if n_total is not None:
            w.writerow(["NGC 1399 GC system (total)",
                        f"{n_total:.0f} clusters ~ {m_gc_tot:.1e} Msun",
                        "n/a (system is not a single lens)", "this work / Dirsch+03"])
        w.writerow(["NGC 6505 lens galaxy (mass inside 2.1 kpc)", "~2e11 Msun",
                    f"{NGC6505['theta_e']}", "O'Riordan et al. 2025"])
        w.writerow(["DR1 ECLIPSE median lens", f"log M* = {ECLIPSE['log_mstar']}",
                    f"{ECLIPSE['theta_e_median']} +{ECLIPSE['theta_e_hi']}/-"
                    f"{ECLIPSE['theta_e_lo']}", "Lines et al. 2026"])
        w.writerow([f"example-5 quasar halo (z={z_eff})", "~3e12 h^-1 Msun (bias)",
                    f"{th_qso_halo:.2f} (point-mass upper limit)",
                    "example 05_dark_matter"])
        # our own blind-search showcases (Part D)
        if gc_lens is not None:
            w.writerow([f"our GC-lens candidate {gc_lens['iau']} (Part D2)",
                        f"~{gc_lens['mass']:.1e} Msun (from m_VIS={gc_lens['gc_mag']:.2f})",
                        f"{gc_lens['theta_e']:.3f} (point mass; mas-scale, sub-PSF)",
                        "this work, blind search (He+18 framing)"])
        w.writerow([f"our quasar-lens candidate {pair_iau} (Part D1)",
                    f"deflector z={flagship_pair['gal_z']:.3f}, m={flagship_pair['gal_vis_mag']:.2f}",
                    f"{pair_theta_e_sis:.2f} (SIS sigma=220 km/s); source at "
                    f"{flagship_pair['sep_arcsec']:.2f}\"",
                    "this work, blind close-pair search"])
        if arc_showcase is not None:
            w.writerow([f"our massive-galaxy arc candidate {arc_showcase['iau']} (Part D3)",
                        f"deflector z={arc_showcase['deflector']['z']:.3f}, "
                        f"m={arc_showcase['deflector']['vis_mag']:.2f}",
                        f"blob r={arc_showcase['cand']['r_arcsec']:.2f} ~ theta_E "
                        f"(sigma~{arc_showcase['sigma_implied']:.0f} km/s)",
                        "this work, blind azimuthal-subtraction arc search"])
    summary["theta_e_qso_halo"] = th_qso_halo
    summary["theta_e_gc_max"] = theta_e_point_mass_z(1e7, z_l_fornax, z_s_fornax)
    summary["theta_e_gc_mean"] = theta_e_point_mass_z(3e5, z_l_fornax, z_s_fornax)

    # --- summary ---------------------------------------------------------- #
    log("=" * 70)
    log("SUMMARY")
    log("=" * 70)
    for k, v in summary.items():
        log(f"  {k}: {v}")

    produced = sorted(p.name for p in run_dir.glob("[0-9][0-9]_*.png"))
    summary["figures_produced"] = produced
    log("  figures produced this run: "
        + (", ".join(produced) if produced else "NONE (see warnings above)"))
    with open(run_dir / "ex6_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    log("done.")


if __name__ == "__main__":
    main()
