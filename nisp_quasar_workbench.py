#!/usr/bin/env python3
"""A small analysis workbench for individual Euclid/NISP quasar spectra.

Reads native Euclid DpdSirCombinedSpectra FITS products (including files that
contain spectra for many objects) and writes diagnostic plots and tables.

Examples
--------
# Inspect one object in a native combined-spectra FITS file
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789

# Analyse blue and red grism products for the same object and calculate luminosity
python nisp_quasar_workbench.py blue.fits.gz red.fits.gz \
    --obj-id 123456789 --z 2.31

# Get a rough line-template redshift scan (suggestions only)
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789 --auto-z

# Classify the spectrum (quasar vs star) and fit z by full-spectrum template matching
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789 --match-templates

# Use your own template library instead of the embedded ones
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789 \
    --match-templates --template-dir my_templates/

# Batch-verify a list of known quasar OBJ_IDs against the supplied tiles
python nisp_quasar_workbench.py tile1.fits tile2.fits \
    --batch-verify verified_quasar_obj_ids.txt

# Screen one quasar for foreground absorber systems (deflector/lens candidates)
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789 \
    --match-templates --lens-screen

# Batch search for close quasar pairs = candidate strongly lensed quasars
python nisp_quasar_workbench.py tile1.fits tile2.fits --lens-pairs

# Pull the real spectra for a list of Euclid source_ids straight from the ESA
# Euclid Science Archive (public DR1 data) and search them for lensed pairs
python nisp_quasar_workbench.py --fetch-obj-ids verified_quasar_obj_ids.txt --lens-pairs
# ...or discover and fetch every source with a published spectrum in a sky cone
python nisp_quasar_workbench.py --dr1-cone 267.78 65.53 2.0 --lens-pairs

The default native Euclid scaling is applied:
  SIGNAL * 1e-16 erg s-1 cm-2 Angstrom-1
  sqrt(VAR) * 1e-16 erg s-1 cm-2 Angstrom-1

With a redshift supplied, the workbench also derives physical properties
(single-epoch black-hole mass, bolometric luminosity, Eddington ratio,
continuum slope, rough SMC-based reddening, BAL/absorption troughs,
emission-peak velocity offsets) and can render a physically-motivated
artistic image of the system with blackbody-accurate colors (--art).

This is an exploratory individual-object tool, not a replacement for the
Euclid SIR/SPE processing, contamination modelling, or catalogue-level QSO
selection. Review the quality flags, dither contamination, and fits before
using any derived measurement scientifically.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import matplotlib.pyplot as plt
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
from astropy.io import fits
import astropy.units as u
from scipy.ndimage import median_filter, percentile_filter
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter

C_KMS = 299_792.458
DEFAULT_REJECT_MASK = 1 | 4  # Euclid flags NOT_USE and EXT_PRB


@dataclass
class Spectrum:
    source_file: str
    extname: str
    wavelength: np.ndarray       # Angstrom
    flux: np.ndarray             # erg s-1 cm-2 Angstrom-1
    error: np.ndarray            # same units as flux
    variance: np.ndarray         # flux squared
    mask: np.ndarray
    quality: np.ndarray
    ndith: np.ndarray | None
    obj_id: int | None
    ra: float | None
    dec: float | None
    grism: str
    lsf_sigma: float | None      # Angstrom, when supplied in extension header
    n_dithers: int | None
    contaminants: tuple[int, ...]
    quality_min: float = 0.5
    reject_mask_bits: int = DEFAULT_REJECT_MASK

    @property
    def label(self) -> str:
        return f"{self.grism} — {Path(self.source_file).name}"

    @property
    def good(self) -> np.ndarray:
        valid = (
            np.isfinite(self.wavelength)
            & np.isfinite(self.flux)
            & np.isfinite(self.quality)
            & (self.quality >= self.quality_min)
            & ((self.mask.astype(np.int64) & self.reject_mask_bits) == 0)
        )
        # A non-positive or missing variance does not invalidate the flux itself;
        # it only means that bin cannot contribute to uncertainty-weighted work.
        return valid


def _column_names(hdu: fits.BinTableHDU | fits.TableHDU) -> set[str]:
    if hdu.data is None or hdu.columns is None:
        return set()
    return {str(name).upper() for name in hdu.columns.names}


def _as_1d(data, column: str, default=None) -> np.ndarray | None:
    names = {str(n).upper(): n for n in data.names}
    if column.upper() not in names:
        return None if default is None else np.asarray(default)
    arr = np.asarray(data[names[column.upper()]])
    arr = np.squeeze(arr)
    return np.atleast_1d(arr)


def _object_prefix(extname: str) -> str | None:
    """Return the enumerative object prefix from e.g. SIR_123_META."""
    match = re.search(r"(?:^|_)(\d+)_META$", extname.upper())
    return match.group(1) if match else None


def _find_native_hdu(hdul: fits.HDUList, obj_id: int | None, hdu_selector: str | None):
    if hdu_selector is not None:
        if hdu_selector.isdigit():
            idx = int(hdu_selector)
            if idx < 0 or idx >= len(hdul):
                raise ValueError(f"HDU index {idx} is outside this FITS file")
            candidate = hdul[idx]
            if not {"WAVELENGTH", "SIGNAL"}.issubset(_column_names(candidate)):
                raise ValueError(f"HDU {idx} does not contain WAVELENGTH and SIGNAL columns")
            return candidate, None, None
        for candidate in hdul:
            if candidate.header.get("EXTNAME", "").upper() == hdu_selector.upper():
                if not {"WAVELENGTH", "SIGNAL"}.issubset(_column_names(candidate)):
                    raise ValueError(f"HDU {hdu_selector!r} is not a spectrum table")
                return candidate, None, None
        raise ValueError(f"No HDU named {hdu_selector!r} was found")

    meta_hdu = None
    object_prefix = None
    if obj_id is not None:
        has_obj_id_headers = False
        for candidate in hdul:
            if candidate.header.get("OBJ_ID") is not None:
                has_obj_id_headers = True
                try:
                    if int(candidate.header["OBJ_ID"]) == int(obj_id):
                        meta_hdu = candidate
                        object_prefix = _object_prefix(candidate.header.get("EXTNAME", ""))
                        break
                except (TypeError, ValueError):
                    pass
        if meta_hdu is None and not has_obj_id_headers:
            singles = [
                h for h in hdul
                if {"WAVELENGTH", "SIGNAL"}.issubset(_column_names(h))
            ]
            if len(singles) == 1:
                return singles[0], None, None
        if meta_hdu is None:
            raise ValueError(
                f"OBJ_ID {obj_id} was not found in the META HDUs of this file. "
                "Check that this is the correct tile/grism product."
            )
        if object_prefix is None:
            raise ValueError(
                "Found the requested OBJ_ID, but could not read its enumerative "
                "HDU prefix from the META extension name. Pass --hdu with the "
                "combined-spectrum extension name instead."
            )

        for candidate in hdul:
            name = candidate.header.get("EXTNAME", "").upper()
            if (
                object_prefix in name.split("_")
                and "COMBINED1D_SIGNAL" in name
                and {"WAVELENGTH", "SIGNAL"}.issubset(_column_names(candidate))
            ):
                return candidate, meta_hdu, object_prefix
        raise ValueError(
            f"Found OBJ_ID {obj_id}, but no matching {object_prefix}_COMBINED1D_SIGNAL HDU"
        )

    candidates = [
        h for h in hdul
        if "COMBINED1D_SIGNAL" in h.header.get("EXTNAME", "").upper()
        and {"WAVELENGTH", "SIGNAL"}.issubset(_column_names(h))
    ]
    if len(candidates) == 1:
        return candidates[0], None, None
    if len(candidates) > 1:
        raise ValueError(
            f"This file contains {len(candidates)} combined spectra. Use --obj-id "
            "to select a source, or --hdu to select a spectrum extension."
        )

    # Fallback for a simple one-spectrum FITS table made outside the Euclid pipeline.
    candidates = [
        h for h in hdul
        if {"WAVELENGTH", "SIGNAL"}.issubset(_column_names(h))
    ]
    if len(candidates) == 1:
        return candidates[0], None, None
    if not candidates:
        raise ValueError("No binary-table HDU with WAVELENGTH and SIGNAL columns was found")
    raise ValueError("Multiple spectrum tables found; choose one with --hdu")


def read_euclid_spectrum(
    filename: str,
    obj_id: int | None = None,
    hdu_selector: str | None = None,
    flux_scale: float = 1e-16,
    quality_min: float = 0.5,
    reject_mask_bits: int = DEFAULT_REJECT_MASK,
) -> Spectrum:
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(path)

    with fits.open(path, memmap=False) as hdul:
        spec_hdu, meta_hdu, prefix = _find_native_hdu(hdul, obj_id, hdu_selector)
        data = spec_hdu.data
        names = {str(n).upper(): n for n in data.names}

        wave = _as_1d(data, "WAVELENGTH").astype(float)
        raw_flux = _as_1d(data, "SIGNAL").astype(float)
        raw_var = _as_1d(data, "VAR")
        raw_mask = _as_1d(data, "MASK")
        raw_quality = _as_1d(data, "QUALITY")
        raw_ndith = _as_1d(data, "NDITH")

        if raw_var is None:
            variance = np.full_like(raw_flux, np.nan, dtype=float)
        else:
            variance = raw_var.astype(float) * flux_scale**2
        error = np.sqrt(np.where(variance >= 0, variance, np.nan))
        flux = raw_flux * flux_scale
        mask = np.zeros_like(raw_flux, dtype=np.int64) if raw_mask is None else raw_mask.astype(np.int64)
        quality = np.ones_like(raw_flux, dtype=float) if raw_quality is None else raw_quality.astype(float)
        ndith = None if raw_ndith is None else raw_ndith.astype(float)

        ext_header = spec_hdu.header
        meta_header = meta_hdu.header if meta_hdu is not None else fits.Header()
        primary = hdul[0].header
        source_id = None
        if meta_header.get("OBJ_ID") is not None:
            source_id = int(meta_header["OBJ_ID"])
        elif obj_id is not None:
            source_id = int(obj_id)

        ra = meta_header.get("RA_OBJ")
        dec = meta_header.get("DEC_OBJ")
        ra = float(ra) if ra is not None else None
        dec = float(dec) if dec is not None else None

        grism = str(ext_header.get("GWA_POS", primary.get("LRANGE", "NISP")))
        if grism in ("", "NISP"):
            grism = str(primary.get("LRANGE", "NISP"))
        lsf_sigma = ext_header.get("LSF_SIG")
        lsf_sigma = float(lsf_sigma) if lsf_sigma is not None and np.isfinite(float(lsf_sigma)) else None
        n_dithers = meta_header.get("N_DITH")
        n_dithers = int(n_dithers) if n_dithers is not None else None

        contaminants: set[int] = set()
        if prefix is not None:
            for candidate in hdul:
                name = candidate.header.get("EXTNAME", "").upper()
                if prefix in name.split("_") and "DITH1D" in name and "CONTAMINANTS" in name:
                    if candidate.data is not None and candidate.columns is not None:
                        colmap = {str(n).upper(): n for n in candidate.columns.names}
                        if "OBJ_ID" in colmap:
                            vals = np.asarray(candidate.data[colmap["OBJ_ID"]]).ravel()
                            contaminants.update(int(v) for v in vals if np.isfinite(v))

    # Sort wavelengths and discard non-finite wavelength/flux entries.
    keep = np.isfinite(wave) & np.isfinite(flux)
    wave, flux, error, variance, mask, quality = (
        arr[keep] for arr in (wave, flux, error, variance, mask, quality)
    )
    if ndith is not None:
        ndith = ndith[keep]
    order = np.argsort(wave)
    wave, flux, error, variance, mask, quality = (
        arr[order] for arr in (wave, flux, error, variance, mask, quality)
    )
    if ndith is not None:
        ndith = ndith[order]

    if wave.size < 5:
        raise ValueError(f"Only {wave.size} usable wavelength bins found in {filename}")

    return Spectrum(
        source_file=str(path),
        extname=str(spec_hdu.header.get("EXTNAME", "SPECTRUM")),
        wavelength=wave,
        flux=flux,
        error=error,
        variance=variance,
        mask=mask,
        quality=quality,
        ndith=ndith,
        obj_id=source_id,
        ra=ra,
        dec=dec,
        grism=grism,
        lsf_sigma=lsf_sigma,
        n_dithers=n_dithers,
        contaminants=tuple(sorted(contaminants)),
        quality_min=quality_min,
        reject_mask_bits=reject_mask_bits,
    )


# Rest wavelengths are in Angstrom. This compact list targets conspicuous
# quasar features discussed in Euclid/NISP Q1 spectroscopy work.
LINE_LIST = [
    ("Mg II", 2798.0, "broad-line blend"),
    ("Hγ", 4340.47, "Balmer"),
    ("Hβ", 4861.33, "Balmer"),
    ("[O III] 4959", 4958.91, "forbidden"),
    ("[O III] 5007", 5006.84, "forbidden"),
    ("Hα", 6562.80, "Balmer"),
    ("[S III] 9069", 9068.60, "NIR"),
    ("Paδ", 10049.4, "Paschen"),
    ("He I + Paγ blend", 10884.0, "blended complex; do not interpret as a single isolated transition"),
    ("Paβ", 12818.1, "Paschen"),
]


def _valid_with_uncertainty(spec: Spectrum) -> np.ndarray:
    return spec.good & np.isfinite(spec.error) & (spec.error > 0)


def _continuum_and_snr(spec: Spectrum) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth baseline and per-bin residual S/N for exploratory peak finding."""
    good = spec.good
    x = spec.wavelength
    y = spec.flux
    if good.sum() < 9:
        raise ValueError("Too few good wavelength bins for continuum/peak diagnostics")

    # Fill flagged gaps for the smooth baseline only; flagged points remain masked
    # in the returned S/N array.
    y_interp = np.interp(x, x[good], y[good])
    window = min(81, len(y_interp) if len(y_interp) % 2 else len(y_interp) - 1)
    window = max(7, window)
    if window >= len(y_interp):
        window = len(y_interp) - 1 if len(y_interp) % 2 == 0 else len(y_interp)
    if window < 5:
        baseline = median_filter(y_interp, size=3, mode="nearest")
    else:
        baseline = savgol_filter(y_interp, window_length=window, polyorder=2, mode="interp")

    residual = y - baseline
    err = spec.error.copy()
    usable_err = good & np.isfinite(err) & (err > 0)
    if usable_err.sum() >= 5:
        fallback_noise = np.nanmedian(err[usable_err])
    else:
        r = residual[good]
        med = np.nanmedian(r)
        fallback_noise = 1.4826 * np.nanmedian(np.abs(r - med))
    if not np.isfinite(fallback_noise) or fallback_noise <= 0:
        diffs = np.diff(y[good])
        fallback_noise = 1.4826 * np.nanmedian(np.abs(diffs - np.nanmedian(diffs))) / np.sqrt(2)
    if not np.isfinite(fallback_noise) or fallback_noise <= 0:
        fallback_noise = np.nanstd(residual[good])
    err[~usable_err] = fallback_noise
    snr = residual / err
    snr[~good] = np.nan
    return baseline, residual, snr


def detect_candidate_peaks(spec: Spectrum, threshold: float = 3.0) -> list[dict]:
    baseline, residual, snr = _continuum_and_snr(spec)
    results = []
    valid = spec.good & np.isfinite(snr)
    indices = np.flatnonzero(valid)
    if indices.size == 0:
        return results
    # Find peaks independently in contiguous good-data segments. Replacing bad
    # bins with a very negative sentinel would create artificially huge peak
    # prominences immediately beside gaps.
    segments = np.split(indices, np.where(np.diff(indices) > 1)[0] + 1)
    for segment in segments:
        if segment.size < 3:
            continue
        local_peaks, props = find_peaks(
            snr[segment], height=threshold,
            prominence=max(1.5, threshold * 0.5), distance=2
        )
        for i, local_idx in enumerate(local_peaks):
            idx = int(segment[local_idx])
            results.append({
                "source": spec.label,
                "wavelength_obs_A": float(spec.wavelength[idx]),
                "wavelength_obs_um": float(spec.wavelength[idx] / 1e4),
                "residual_snr": float(snr[idx]),
                "residual_flux": float(residual[idx]),
                "flux_density": float(spec.flux[idx]),
                "prominence_snr": float(props.get("prominences", np.full(len(local_peaks), np.nan))[i]),
            })
    return sorted(results, key=lambda row: row["residual_snr"], reverse=True)


def scan_redshift(specs: list[Spectrum], z_min: float = 0.0, z_max: float = 5.0, dz: float = 0.002,
                  tolerance_kms: float = 2500.0) -> list[dict]:
    """Rough line-pattern scan; produces candidate redshifts, not a formal z posterior."""
    prepared = []
    for spec in specs:
        _, _, snr = _continuum_and_snr(spec)
        prepared.append((spec, snr))

    # The He I + Pa-gamma complex is treated as one blended feature.
    scan_lines = [(name, rest) for name, rest, _ in LINE_LIST]
    z_values = np.arange(z_min, z_max + dz / 2, dz)
    rows = []
    for z in z_values:
        line_scores = []
        visible = 0
        for spec, snr in prepared:
            lo, hi = np.nanmin(spec.wavelength), np.nanmax(spec.wavelength)
            for _, rest in scan_lines:
                center = rest * (1.0 + z)
                if center < lo or center > hi:
                    continue
                visible += 1
                half_width = center * tolerance_kms / C_KMS
                use = (spec.wavelength >= center - half_width) & (spec.wavelength <= center + half_width)
                values = snr[use]
                values = values[np.isfinite(values)]
                if values.size:
                    line_scores.append(max(float(np.nanmax(values)), 0.0))
                else:
                    line_scores.append(0.0)
        if visible >= 2:
            scores = np.asarray(line_scores, dtype=float)
            significant = int(np.sum(scores >= 3.0))
            # Rewards multiple independent features, while avoiding a score driven
            # entirely by one exceptional pixel.
            score = float(np.sum(np.clip(scores - 1.5, 0, None)) / np.sqrt(visible)
                          + 0.8 * significant)
            rows.append({
                "redshift": float(z),
                "template_score": score,
                "visible_template_features": int(visible),
                "features_with_peak_snr_ge_3": significant,
                "best_feature_snr": float(np.max(scores)) if scores.size else 0.0,
            })
    rows.sort(key=lambda row: row["template_score"], reverse=True)
    # Collapse adjacent grid points into distinct candidate peaks.
    collapsed = []
    for row in rows:
        if all(abs(row["redshift"] - old["redshift"]) > 0.02 for old in collapsed):
            collapsed.append(row)
        if len(collapsed) >= 10:
            break
    return collapsed


# ---------------------------------------------------------------------------
# Template matching: star/quasar classification and redshift estimation
# ---------------------------------------------------------------------------

# Embedded rest-frame quasar composite: f_lambda continuum ~ lambda^-1.56
# (f_nu ~ nu^-0.44) plus the broad/narrow emission lines typical of
# optically selected quasars. Amplitudes are in units of the local continuum.
_QSO_EMISSION_LINES = (
    ("O VI", 1033.7, 0.40, 3200.0),
    ("Ly-beta", 1025.7, 0.15, 3000.0),
    ("Ly-alpha", 1215.67, 2.00, 3000.0),
    ("N V", 1240.5, 0.60, 3000.0),
    ("Fe II uv", 1300.0, 0.25, 5000.0),
    ("Si IV", 1399.8, 0.50, 3200.0),
    ("C IV", 1549.06, 1.30, 2900.0),
    ("He II 1640", 1640.4, 0.20, 2400.0),
    ("C III]", 1908.73, 0.90, 2400.0),
    ("Fe II 2400", 2400.0, 0.45, 5500.0),
    ("Mg II", 2798.75, 1.40, 3200.0),
    ("Fe II 2900", 2900.0, 0.30, 6000.0),
    ("[Ne V]", 3425.9, 0.12, 600.0),
    ("[O II]", 3727.1, 0.20, 500.0),
    ("H-delta", 4101.7, 0.12, 4000.0),
    ("H-gamma", 4340.47, 0.20, 4000.0),
    ("He II 4686", 4685.7, 0.06, 3000.0),
    ("H-beta", 4861.33, 0.35, 4200.0),
    ("[O III] 4959", 4958.91, 0.10, 500.0),
    ("[O III] 5007", 5006.84, 0.30, 500.0),
    ("H-alpha", 6562.80, 0.90, 3800.0),
    ("[S III] 9069", 9068.60, 0.12, 500.0),
    ("[S III] 9531", 9530.60, 0.15, 500.0),
    ("He I 10830", 10830.0, 0.25, 2500.0),
    ("Pa-delta", 10049.4, 0.08, 4000.0),
    ("Pa-gamma", 10941.0, 0.10, 4000.0),
    ("[Fe II] 12567", 12567.0, 0.08, 500.0),
    ("Pa-beta", 12818.0, 0.15, 4000.0),
)

_STAR_TEMPLATES = (
    ("O-star 30000K", 30000.0),
    ("B-star 20000K", 20000.0),
    ("A-star 10500K", 10500.0),
    ("F-star 7500K", 7500.0),
    ("G-star 6200K", 6200.0),
    ("K-star 4800K", 4800.0),
    ("M-star 3500K", 3500.0),
)

_TEMPLATE_CACHE: dict = {}


def _qso_local_continuum(rest: float | np.ndarray) -> float | np.ndarray:
    """Quasar continuum in f_lambda: optical slope f_nu ~ nu^-0.44 above
    1200 A rest, flattening far-UV below (Telfer et al. 2002 HST composite,
    f_nu ~ nu^-1.57), stitched continuously at 1200 A."""
    cont = (np.asarray(rest, dtype=float) / 1450.0) ** -1.56
    uv = np.asarray(rest, dtype=float) < 1200.0
    cont_uv = (1200.0 / 1450.0) ** -1.56 * (np.asarray(rest, dtype=float) / 1200.0) ** -0.43
    return np.where(uv, cont_uv, cont)


def _qso_rest_template() -> tuple[np.ndarray, np.ndarray]:
    if "qso" in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE["qso"]
    wl = np.geomspace(800.0, 18000.0, 2600)
    flux = np.asarray(_qso_local_continuum(wl), dtype=float)
    for _, rest, amp, fwhm in _QSO_EMISSION_LINES:
        cont = float(_qso_local_continuum(rest))
        sigma_a = rest * fwhm / C_KMS / 2.35482
        flux = flux + amp * cont * np.exp(-0.5 * ((wl - rest) / sigma_a) ** 2)
    flux = flux / np.median(flux)
    _TEMPLATE_CACHE["qso"] = (wl, flux)
    return _TEMPLATE_CACHE["qso"]


def _igm_transmission(rest_wl: np.ndarray, z: float) -> np.ndarray:
    """Simplified Madau (1995)-style intergalactic attenuation, normalized so
    that the flux just below Lyman-alpha is ~0.9 at z=2.5, ~0.45 at z=5.5 and
    ~0.1 at z=7.5, with near-complete absorption below the Lyman limit at
    z >~ 5. Only rest-frame wavelengths below 1215.67 A are affected."""
    t = np.ones_like(rest_wl, dtype=float)
    below = rest_wl < 1215.67
    if not np.any(below):
        return t
    lam = rest_wl[below]
    tau0 = 0.2 * ((1.0 + z) / 4.5) ** 3.5
    tau = tau0 * (1215.67 / lam) ** 2
    limit = lam < 911.75
    tau[limit] = tau[limit] + 2.5 * ((1.0 + z) / 5.0) ** 2
    t[below] = np.exp(-tau)
    return t


def _star_templates() -> list[tuple[str, np.ndarray, np.ndarray]]:
    if "stars" in _TEMPLATE_CACHE:
        return _TEMPLATE_CACHE["stars"]
    wl = np.geomspace(950.0, 25000.0, 2400)
    out = []
    for label, teff in _STAR_TEMPLATES:
        b = _planck_b_lambda(wl * 1e-10, np.array([teff]))[0]
        b = b / np.median(b)
        out.append((label, wl, b))
    _TEMPLATE_CACHE["stars"] = out
    return out


def embedded_templates() -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    qw, qf = _qso_rest_template()
    return {"quasar": [("embedded-qso-composite", qw, qf)],
            "star": list(_star_templates())}


def _template_class_from_name(name: str) -> str | None:
    lowered = name.lower()
    if any(tag in lowered for tag in ("qso", "quasar", "agn")):
        return "quasar"
    if any(tag in lowered for tag in ("star", "stellar", "dwarf", "giant")):
        return "star"
    return None


def _clean_template(wl: np.ndarray, fl: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    ok = np.isfinite(wl) & np.isfinite(fl) & (wl > 0)
    wl, fl = wl[ok], fl[ok]
    if wl.size < 50:
        return None
    order = np.argsort(wl)
    wl, fl = wl[order], fl[order]
    keep = np.concatenate(([True], np.diff(wl) > 0))
    wl, fl = wl[keep], fl[keep]
    norm = np.median(fl)
    if not np.isfinite(norm) or norm == 0:
        return None
    return wl, fl / norm


def _read_template_fits(path: Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    with fits.open(path) as hdul:
        for hdu in hdul:
            names = _column_names(hdu)
            if "WAVELENGTH" not in names:
                continue
            flux_col = next((c for c in ("SIGNAL", "FLUX") if c in names), None)
            if flux_col is None:
                continue
            wl = np.squeeze(np.asarray(hdu.data[names.intersection({"WAVELENGTH"}).pop()], float))
            fl = np.squeeze(np.asarray(hdu.data[flux_col], float))
            cleaned = _clean_template(wl, fl)
            if cleaned is not None:
                out.append((f"{path.stem}#{hdu.name}", cleaned[0], cleaned[1]))
    return out


def load_external_templates(template_dir: Path) -> dict[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    classes: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {"quasar": [], "star": []}
    suffixes = {".txt", ".dat", ".csv", ".fits"}
    for path in sorted(template_dir.iterdir()):
        if not path.is_file():
            continue
        if not (path.suffix.lower() in suffixes or path.name.lower().endswith(".fits.gz")):
            continue
        cls = _template_class_from_name(path.stem)
        entries: list[tuple[str, np.ndarray, np.ndarray]] = []
        try:
            if path.suffix.lower() == ".fits" or path.name.lower().endswith(".fits.gz"):
                entries = _read_template_fits(path)
            else:
                table = np.genfromtxt(path, comments="#")
                table = np.atleast_2d(table)
                if table.shape[1] < 2:
                    raise ValueError("need at least two columns (wavelength, flux)")
                cleaned = _clean_template(table[:, 0], table[:, 1])
                if cleaned is not None:
                    entries = [(path.stem, cleaned[0], cleaned[1])]
        except Exception as exc:
            print(f"WARNING: could not read template {path.name}: {exc}", file=sys.stderr)
            continue
        if not entries:
            print(f"WARNING: no usable template data in {path.name}", file=sys.stderr)
            continue
        if cls is None:
            print(f"WARNING: skipping {path.name}: name needs 'qso'/'quasar'/'agn' or "
                  "'star'/'stellar'/'dwarf'/'giant' to assign a class", file=sys.stderr)
            continue
        classes[cls].extend(entries)
    return classes


def _weighted_scale_template_fit(t: np.ndarray, y: np.ndarray,
                                 sigma: np.ndarray,
                                 absorb_cap: float = 5.0) -> tuple[float, float, float]:
    """Weighted scale-only model y ~ a*t with an absorption-tolerant score.

    Fitting only the amplitude (no free offset) keeps the test sensitive to the
    continuum SHAPE, which is what separates a quasar power-law plus emission
    lines from a stellar continuum. The score caps absorption-like (negative)
    residuals at absorb_cap sigma: emission mismatches always count fully, but
    BAL troughs, host-galaxy ISM absorption, or intervening absorbers cannot
    dominate the classification."""
    w = 1.0 / sigma ** 2
    stt = float((w * t * t).sum())
    if not np.isfinite(stt) or stt <= 0:
        return float("inf"), 0.0, 0.0
    a = float((w * t * y).sum()) / stt
    resid = y - a * t
    cap = absorb_cap * sigma
    w2 = np.where(resid < 0, w * np.minimum(1.0, (cap / np.abs(resid)) ** 2), w)
    stt2 = float((w2 * t * t).sum())
    if not np.isfinite(stt2) or stt2 <= 0:
        return float("inf"), 0.0, 0.0
    a = float((w2 * t * y).sum()) / stt2
    resid = y - a * t
    r = resid / sigma
    loss = np.where(resid >= 0, r * r, np.minimum(r * r, absorb_cap ** 2))
    return float(loss.sum()), float(a), 0.0


def _match_prepare_spec(spec: Spectrum) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    good = spec.good
    wl = spec.wavelength[good]
    fl = spec.flux[good]
    if wl.size < 30:
        return None
    norm = np.median(fl)
    if not np.isfinite(norm) or norm <= 0:
        return None
    err = np.where(np.isfinite(spec.error[good]) & (spec.error[good] > 0),
                   spec.error[good], 0.0)
    floor = 0.05 * norm
    sigma = np.sqrt(err ** 2 + floor ** 2) / norm
    return wl, fl / norm, sigma


def _z_confidence_window(curve: np.ndarray, z_values: np.ndarray,
                         imin: int) -> tuple[float, float]:
    level = curve[imin] + 1.0
    lo = imin
    while lo > 0 and curve[lo - 1] <= level:
        lo -= 1
    hi = imin
    while hi < curve.size - 1 and curve[hi + 1] <= level:
        hi += 1
    return float(z_values[lo]), float(z_values[hi])


def match_templates(specs: list[Spectrum], z_min: float = 0.0, z_max: float = 9.0,
                    dz: float = 0.005, templates: dict | None = None,
                    chi2_red_limit: float = 100.0,
                    delta_chi2_threshold: float = 5.0) -> tuple[list[dict], dict]:
    """Classify a spectrum (quasar vs star) and fit a redshift by matching the
    full continuum+line shape against templates. Returns (rows, summary)."""
    if templates is None:
        templates = embedded_templates()

    prepared = []
    for spec in specs:
        p = _match_prepare_spec(spec)
        if p is not None:
            prepared.append(p)
    if not prepared:
        raise ValueError("no usable spectrum bins for template matching")
    n_good_total = sum(p[0].size for p in prepared)

    rows: list[dict] = []
    curves: dict[str, np.ndarray] = {}
    best = {"quasar": None, "star": None}
    z_values = np.arange(z_min, z_max + dz / 2, dz)

    for label, twl, tfl in templates["quasar"]:
        chi2_curve = np.full(z_values.size, np.inf)
        cov_curve = np.zeros(z_values.size)
        for iz, z in enumerate(z_values):
            total = 0.0
            used = 0
            ok = True
            for wl, fl, sig in prepared:
                rest = wl / (1.0 + z)
                inrange = (rest >= twl[0]) & (rest <= twl[-1])
                n_in = int(inrange.sum())
                if n_in < 30:
                    ok = False
                    break
                t = np.interp(rest[inrange], twl, tfl)
                t = t * _igm_transmission(rest[inrange], z)
                c2, _, _ = _weighted_scale_template_fit(t, fl[inrange], sig[inrange])
                total += c2
                used += n_in
            if ok and np.isfinite(total):
                dof = max(used - len(prepared), 1)
                chi2_curve[iz] = total / dof
                cov_curve[iz] = used / n_good_total
        chi2_curve[cov_curve < 0.9] = np.inf
        if not np.isfinite(chi2_curve).any():
            continue
        imin = int(np.argmin(chi2_curve))
        z_lo, z_hi = _z_confidence_window(chi2_curve, z_values, imin)
        row = {"class": "quasar", "template": label,
               "redshift": float(z_values[imin]), "z_err_low": z_lo, "z_err_high": z_hi,
               "chi2_reduced": float(chi2_curve[imin]), "coverage": float(cov_curve[imin])}
        rows.append(row)
        curves[label] = chi2_curve
        if best["quasar"] is None or row["chi2_reduced"] < best["quasar"]["chi2_reduced"]:
            best["quasar"] = row

    for label, swl, sfl in templates["star"]:
        total = 0.0
        used = 0
        ok = True
        for wl, fl, sig in prepared:
            inrange = (wl >= swl[0]) & (wl <= swl[-1])
            n_in = int(inrange.sum())
            if n_in < 30:
                ok = False
                break
            t = np.interp(wl[inrange], swl, sfl)
            c2, _, _ = _weighted_scale_template_fit(t, fl[inrange], sig[inrange])
            total += c2
            used += n_in
        if not ok or not np.isfinite(total) or used / n_good_total < 0.9:
            continue
        dof = max(used - len(prepared), 1)
        row = {"class": "star", "template": label, "redshift": 0.0,
               "z_err_low": 0.0, "z_err_high": 0.0,
               "chi2_reduced": total / dof, "coverage": used / n_good_total}
        rows.append(row)
        if best["star"] is None or row["chi2_reduced"] < best["star"]["chi2_reduced"]:
            best["star"] = row

    q, s = best["quasar"], best["star"]
    if q is None and s is None:
        classification = "NO_USABLE_TEMPLATE"
        delta = float("nan")
    elif q is None:
        delta = float("nan")
        classification = "STAR" if s["chi2_reduced"] <= chi2_red_limit else "POOR_FIT"
    elif s is None:
        delta = float("nan")
        classification = "QUASAR" if q["chi2_reduced"] <= chi2_red_limit else "POOR_FIT"
    else:
        delta = s["chi2_reduced"] - q["chi2_reduced"]
        if min(q["chi2_reduced"], s["chi2_reduced"]) > chi2_red_limit:
            classification = "POOR_FIT"
        elif delta >= delta_chi2_threshold:
            classification = "QUASAR"
        elif delta <= -delta_chi2_threshold:
            classification = "STAR"
        else:
            classification = "AMBIGUOUS"

    curve_z = None
    curve = None
    if q is not None and q["template"] in curves:
        curve_z = z_values
        curve = curves[q["template"]]

    alternatives: list[dict] = []
    if curve is not None and q is not None:
        minima = []
        for i in range(1, curve.size - 1):
            if not (np.isfinite(curve[i]) and curve[i] <= curve[i - 1]
                    and curve[i] <= curve[i + 1]):
                continue
            zi = float(z_values[i])
            if abs(zi - q["redshift"]) <= 0.02:
                continue
            if curve[i] <= q["chi2_reduced"] + 25.0:
                minima.append((float(curve[i]), zi))
        minima.sort()
        alternatives = [{"redshift": zi, "chi2_reduced": c2} for c2, zi in minima[:3]]

    match_warnings: list[str] = []
    if q is not None and q["redshift"] > 5.0:
        match_warnings.append(
            f"best-fit z={q['redshift']:.4f} is above 5: the template validation "
            "never covered z>5, so treat this solution as unvalidated")
    if curve is not None and q is not None:
        for i in range(1, curve.size - 1):
            if not (np.isfinite(curve[i]) and curve[i] <= curve[i - 1]
                    and curve[i] <= curve[i + 1]):
                continue
            zi = float(z_values[i])
            if abs(zi - q["redshift"]) <= 0.02:
                continue
            if curve[i] <= q["chi2_reduced"] + delta_chi2_threshold \
                    and (zi > 5.0) != (q["redshift"] > 5.0):
                match_warnings.append(
                    f"alternative solution at z={zi:.4f} ({'above' if zi > 5.0 else 'below'} 5) "
                    f"is close to the best fit (chi2_red={curve[i]:.2f} vs "
                    f"{q['chi2_reduced']:.2f}); inspect before trusting either redshift")

    all_sig = np.concatenate([p[2] for p in prepared])
    positive = all_sig[all_sig > 0]
    median_snr = float(np.median(1.0 / positive)) if positive.size else float("nan")
    summary = {
        "classification": classification,
        "delta_chi2_reduced": delta,
        "best_quasar": q,
        "best_star": s,
        "chi2_curve_z": curve_z,
        "chi2_curve": curve,
        "warnings": match_warnings,
        "alternative_redshifts": alternatives,
        "n_bins": n_good_total,
        "n_spectra": len(prepared),
        "median_snr": median_snr,
    }
    return rows, summary


def print_template_match_summary(summary: dict) -> None:
    print("\nTemplate-match classification:")
    q, s = summary["best_quasar"], summary["best_star"]
    if q is not None:
        print(f"  best quasar : {q['template']:<24s} z={q['redshift']:.4f} "
              f"(+{q['z_err_high'] - q['redshift']:.4f}/-{q['redshift'] - q['z_err_low']:.4f})  "
              f"chi2_red={q['chi2_reduced']:.2f}  coverage={q['coverage']:.0%}")
    else:
        print("  best quasar : none usable")
    if s is not None:
        print(f"  best star   : {s['template']:<24s} chi2_red={s['chi2_reduced']:.2f}  "
              f"coverage={s['coverage']:.0%}")
    else:
        print("  best star   : none usable")
    if np.isfinite(summary["delta_chi2_reduced"]):
        print(f"  delta chi2_red (star - quasar) = {summary['delta_chi2_reduced']:.2f} "
              f"(>= +5 favours QUASAR, <= -5 favours STAR)")
    print(f"  classification: {summary['classification']}  "
          f"({summary['n_bins']} good bins in {summary['n_spectra']} spectrum(s))")
    median_snr = summary.get("median_snr", float("nan"))
    if np.isfinite(median_snr):
        print(f"  median per-bin S/N = {median_snr:.2f}", end="")
        if median_snr < 5.0:
            print("  (< ~5: secure quasar identifications decline sharply at this "
                  "depth, Fu et al. 2026)")
        else:
            print()
    if q is not None:
        zq = q["redshift"]
        if 0.89 <= zq <= 1.83:
            print("  NOTE: H alpha falls inside the NISP red-grism window at this z; "
                  "redshifts here are the most robust (Fu et al. 2026; Lusso et al. 2024)")
        elif 1.83 < zq < 6.9:
            print("  CAUTION: no strong emission line falls in the red grism at this z "
                  "(H alpha out of range); the match is continuum-driven - the Q1 SPE "
                  "team advises caution for red-grism data outside the H alpha window")
        elif zq >= 6.9:
            print("  NOTE: at this z the match relies on the Ly-alpha/Lyman-break region; "
                  "the principal contaminants are MLT dwarfs and z~1-2 elliptical galaxies "
                  "(Euclid preparation V), so confirm with NIR colours before claiming "
                  "a high-redshift quasar")
    for warning in summary.get("warnings", ()):
        print(f"  WARNING: {warning}")
    if summary.get("alternative_redshifts"):
        print("  alternative redshift solutions (multiple systems in one spectrum "
              "can indicate a lensed/superposed source):")
        for alt in summary["alternative_redshifts"]:
            print(f"    z={alt['redshift']:.4f}  chi2_red={alt['chi2_reduced']:.2f}")


def make_template_match_plot(specs: list[Spectrum], summary: dict, output_path: Path,
                             z_min: float, z_max: float, templates: dict | None = None) -> None:
    if templates is None:
        templates = embedded_templates()
    q, s = summary["best_quasar"], summary["best_star"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    if summary["chi2_curve"] is not None:
        ax1.plot(summary["chi2_curve_z"], summary["chi2_curve"], color="#1f77b4", lw=1.2)
        ax1.set_yscale("log")
        ax1.set_xlim(z_min, z_max)
        ax1.set_xlabel("trial redshift")
        ax1.set_ylabel("reduced chi2 (quasar template)")
        ax1.set_title("Template-match chi2 vs redshift")
        if q is not None:
            ax1.axvspan(q["z_err_low"], q["z_err_high"], color="#ff7f0e", alpha=0.25,
                        label=f"z = {q['redshift']:.4f} (delta-chi2 = 1 window)")
            ax1.axvline(q["redshift"], color="#ff7f0e", lw=1.0)
        if s is not None:
            ax1.axhline(s["chi2_reduced"], color="#2ca02c", ls="--", lw=1.0,
                        label=f"best star: {s['template']} ({s['chi2_reduced']:.2f})")
        ax1.legend(fontsize=8)
    else:
        ax1.text(0.5, 0.5, "no quasar-template chi2 curve", ha="center", va="center",
                 transform=ax1.transAxes)

    shown = 0
    for spec in specs:
        if shown >= 3:
            break
        p = _match_prepare_spec(spec)
        if p is None:
            continue
        wl, fl, sig = p
        ax2.plot(wl, fl, color="#555555", lw=0.6, label=f"{spec.label} (normalized)")
        if q is not None:
            twl, tfl = next(t[1:] for t in templates["quasar"] if t[0] == q["template"])
            rest = wl / (1.0 + q["redshift"])
            inrange = (rest >= twl[0]) & (rest <= twl[-1])
            if inrange.any():
                t = np.interp(rest[inrange], twl, tfl)
                _, a, _ = _weighted_scale_template_fit(t, fl[inrange], sig[inrange])
                ax2.plot(wl[inrange], a * t, color="#d62728", lw=1.0,
                         label=f"quasar fit z={q['redshift']:.4f}")
        if s is not None:
            swl, sfl = next(t[1:] for t in templates["star"] if t[0] == s["template"])
            inrange = (wl >= swl[0]) & (wl <= swl[-1])
            if inrange.any():
                t = np.interp(wl[inrange], swl, sfl)
                _, a, _ = _weighted_scale_template_fit(t, fl[inrange], sig[inrange])
                ax2.plot(wl[inrange], a * t, color="#2ca02c", ls="--", lw=1.0,
                         label=f"star fit: {s['template']}")
        shown += 1
    ax2.set_xlabel("observed wavelength (Angstrom)")
    ax2.set_ylabel("median-normalized flux")
    ax2.set_title(f"Best-fit templates (classification: {summary['classification']})")
    if shown:
        ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def index_obj_ids(fits_files: list[str]) -> dict[int, str]:
    index: dict[int, str] = {}
    for filename in fits_files:
        found = False
        try:
            with fits.open(filename, memmap=True) as hdul:
                for hdu in hdul:
                    val = hdu.header.get("OBJ_ID")
                    if val is None:
                        continue
                    try:
                        oid = int(str(val).strip())
                    except ValueError:
                        continue
                    index.setdefault(oid, filename)
                    found = True
        except Exception as exc:
            print(f"WARNING: could not index {filename}: {exc}", file=sys.stderr)
        if not found:
            oid = _fetch_oid_from_filename(filename)
            if oid is not None:
                index.setdefault(oid, filename)
    return index


# --------------------------------------------------------------------------- #
# Real Euclid data from the ESA Science Archive (PDR): TAP + DataLink spectra
#
# Spectra are retrieved with a form POST to  <archive>/sas-dd/data  with
# ID=<source_id>, RELEASE=<release>, RETRIEVAL_TYPE=SPECTRA_RGS (NISP red
# grism; SPECTRA_BGS is the blue grism, empty in Q1/DR1), USE_ZIP_ALWAYS.
# Catalogue metadata (positions) comes from IVOA TAP at <archive>/tap-server
# on the table <release>.spectra_source (dr1.spectra_source for DR1).
# EUCLID_ARCHIVE_URL overrides the archive host (default https://eas.esac.esa.int).
# --------------------------------------------------------------------------- #

EUCLID_ARCHIVE_URL = os.environ.get("EUCLID_ARCHIVE_URL", "https://eas.esac.esa.int")


def _tap_sync_csv(adql: str, timeout: float = 180.0) -> list[dict]:
    url = (f"{EUCLID_ARCHIVE_URL}/tap-server/tap/sync?"
           + urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL",
                                     "FORMAT": "csv", "QUERY": adql}))
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read(300).decode(errors="replace")
        raise RuntimeError(f"archive TAP query failed (HTTP {exc.code}): {detail[:200]}") from exc
    return list(csv.DictReader(io.StringIO(text)))


def dr1_cone_sources(ra_deg: float, dec_deg: float, radius_arcmin: float,
                     release: str = "dr1") -> list[dict]:
    """Sources with published combined spectra inside a cone, via TAP."""
    adql = (f"SELECT source_id, ra_obj, dec_obj, file_name, hdu_index "
            f"FROM {release}.spectra_source "
            f"WHERE DISTANCE({float(ra_deg)!r}, {float(dec_deg)!r}, ra_obj, dec_obj) "
            f"< {float(radius_arcmin) / 60.0!r}")
    return _tap_sync_csv(adql)


def dr1_source_coords(obj_ids: Iterable[int], release: str = "dr1") -> dict[int, dict]:
    """RA/Dec for source_ids from the <release>.spectra_source TAP table."""
    ids = sorted({int(i) for i in obj_ids})
    coords: dict[int, dict] = {}
    for k in range(0, len(ids), 200):
        chunk = ids[k:k + 200]
        adql = (f"SELECT source_id, ra_obj, dec_obj FROM {release}.spectra_source "
                f"WHERE source_id IN ({','.join(str(i) for i in chunk)})")
        for row in _tap_sync_csv(adql):
            try:
                oid = int(str(row["source_id"]).strip())
            except (KeyError, ValueError, TypeError):
                continue
            ra, dec = row.get("ra_obj"), row.get("dec_obj")
            coords[oid] = {
                "ra": float(ra) if ra not in ("", None) else None,
                "dec": float(dec) if dec not in ("", None) else None,
            }
    return coords


def fetch_dr1_spectra(obj_ids: Iterable[int], download_dir: Path,
                      release: str = "dr1",
                      retrieval_type: str = "SPECTRA_RGS") -> dict[int, Path]:
    """Download the archive-served per-source spectra (zip -> one-spectrum FITS).

    Returns {source_id: local FITS path}. Already-downloaded files are reused.
    Sources without a published spectrum in this release are reported and skipped.
    """
    download_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(i) for i in obj_ids})
    fetched: dict[int, Path] = {}
    for n, oid in enumerate(ids, 1):
        target = download_dir / f"{oid}_{retrieval_type}.fits"
        if target.exists():
            fetched[oid] = target
            print(f"  [{n}/{len(ids)}] source_id {oid}: cached ({target.name})")
            continue
        params = {"ID": str(oid), "RELEASE": release,
                  "RETRIEVAL_TYPE": retrieval_type,
                  "USE_ZIP_ALWAYS": "true", "TAPCLIENT": "ASTROQUERY"}
        req = urllib.request.Request(
            f"{EUCLID_ARCHIVE_URL}/sas-dd/data",
            data=urllib.parse.urlencode(params).encode(),
            headers={"User-Agent": "nisp-quasar-workbench/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                blob = resp.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read(300).decode(errors="replace")
            print(f"  [{n}/{len(ids)}] source_id {oid}: HTTP {exc.code} from the "
                  f"archive; skipped ({detail.strip()[:120]})", file=sys.stderr)
            continue
        except Exception as exc:
            print(f"  [{n}/{len(ids)}] source_id {oid}: download failed: {exc}",
                  file=sys.stderr)
            continue
        try:
            zf = zipfile.ZipFile(io.BytesIO(blob))
            members = [m for m in zf.namelist() if m.lower().endswith(".fits")]
        except zipfile.BadZipFile:
            print(f"  [{n}/{len(ids)}] source_id {oid}: archive returned a non-zip "
                  f"payload ({len(blob)} bytes); skipped", file=sys.stderr)
            continue
        if not members:
            print(f"  [{n}/{len(ids)}] source_id {oid}: no {retrieval_type} spectrum "
                  f"published in release {release}; skipped")
            continue
        target.write_bytes(zf.read(members[0]))
        fetched[oid] = target
        print(f"  [{n}/{len(ids)}] source_id {oid}: saved {target.name} "
              f"({target.stat().st_size} bytes)")
    return fetched


def _fetch_oid_from_filename(path: str | Path) -> int | None:
    match = re.search(r"^(-?\d+)_SPECTRA", Path(path).name)
    return int(match.group(1)) if match else None


def _apply_fetch_metadata(spec: Spectrum, obj_id: int | None,
                          fetched_coords: dict[int, dict] | None) -> None:
    """Fill identity/position for archive-fetched spectra (they carry no META HDU)."""
    if obj_id is None:
        obj_id = _fetch_oid_from_filename(spec.source_file)
    if obj_id is None:
        return
    if spec.obj_id is None:
        spec.obj_id = obj_id
    meta = (fetched_coords or {}).get(obj_id)
    if meta:
        if spec.ra is None:
            spec.ra = meta.get("ra")
        if spec.dec is None:
            spec.dec = meta.get("dec")


def find_covering_mosaic(ra_deg: float, dec_deg: float, release: str = "dr1",
                         instrument: str = "VIS") -> dict | None:
    """Find an <release>.mosaic_product image whose footprint covers the position."""
    adql = (f"SELECT TOP 5 file_name, file_path, filter_name, instrument_name "
            f"FROM {release}.mosaic_product "
            f"WHERE instrument_name='{instrument}' "
            f"AND INTERSECTS(CIRCLE({float(ra_deg)!r}, {float(dec_deg)!r}, 0.05), fov)=1")
    rows = _tap_sync_csv(adql)
    return rows[0] if rows else None


def fetch_image_cutout(ra_deg: float, dec_deg: float, radius_arcsec: float,
                       mosaic: dict, collection: str, out_fits: Path) -> Path:
    """Download a SIA-style cutout from the archive cutout service as plain FITS."""
    params = {
        "filepath": f"{mosaic['file_path']}/{mosaic['file_name']}",
        "collection": collection,
        "POS": f"CIRCLE,{float(ra_deg)!r},{float(dec_deg)!r},{radius_arcsec / 3600.0!r}",
    }
    url = f"{EUCLID_ARCHIVE_URL}/sas-cutout/cutout?" + urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url, timeout=300) as resp:
            payload = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(300).decode(errors="replace")
        raise RuntimeError(f"cutout service failed (HTTP {exc.code}): {detail[:200]}") from exc
    if payload[:6] == b"PK\x03\x04":
        raise RuntimeError("cutout service returned a zip; expected a plain FITS cutout")
    if payload[:6] != b"SIMPLE":
        raise RuntimeError(f"cutout service returned non-FITS content ({payload[:20]!r})")
    out_fits.write_bytes(payload)
    return out_fits


def render_image_cutout(fits_path: Path, ra_deg: float, dec_deg: float,
                        out_png: Path, label: str, collection: str = "VIS") -> None:
    """Render a FITS cutout as a PNG with an asinh stretch, target marker and scale bar."""
    from astropy.wcs import WCS
    with fits.open(fits_path) as hdul:
        hdu = next((h for h in hdul if h.data is not None and getattr(h.data, "ndim", 0) == 2), None)
        if hdu is None:
            raise RuntimeError("cutout FITS contains no 2-D image HDU")
        data = np.asarray(hdu.data, dtype=float)
        header = hdu.header.copy()
    finite = np.isfinite(data)
    if finite.sum() < 10:
        raise RuntimeError("cutout image is empty (no finite pixels at this position)")
    vmin, vmax = np.nanpercentile(data[finite], [1.0, 99.5])
    if not np.isfinite(vmin) or vmax <= vmin:
        vmin, vmax = float(np.nanmin(data)), float(np.nanmax(data))
    if vmax <= vmin:
        raise RuntimeError("cutout image has no usable contrast")
    stretched = np.arcsinh(np.clip((data - vmin) / (vmax - vmin), 0.0, None))

    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    im = ax.imshow(stretched, origin="lower", cmap="gray", aspect="equal")
    wcs = WCS(header)
    pix_scale = None
    for key in ("CD1_1", "CDELT1"):
        val = header.get(key)
        if val:
            pix_scale = abs(float(val)) * 3600.0
            break
    try:
        px, py = wcs.world_to_pixel(SkyCoord(ra_deg, dec_deg, unit="deg"))
        if np.isfinite(px) and np.isfinite(py):
            ax.plot(px, py, marker="o", markersize=14, markerfacecolor="none",
                    markeredgecolor="#33ff88", markeredgewidth=1.4)
            ax.plot([px], [py], marker="+", color="#33ff88", markersize=6, markeredgewidth=1.2)
    except Exception as exc:
        print(f"WARNING: could not overlay target position: {exc}", file=sys.stderr)
    if pix_scale and pix_scale > 0:
        bar_arcsec = 2.0
        bar_pix = bar_arcsec / pix_scale
        x0 = 0.08 * data.shape[1]
        y0 = 0.08 * data.shape[0]
        ax.plot([x0, x0 + bar_pix], [y0, y0], color="white", lw=2.0)
        ax.text(x0 + bar_pix / 2.0, y0 + 0.02 * data.shape[0], f"{bar_arcsec:.0f}\u2033",
                color="white", ha="center", va="bottom", fontsize=10)
        ax.text(0.98, 0.04, f"{pix_scale:.2f}\u2033/px", color="white", ha="right", va="bottom",
                fontsize=8, transform=ax.transAxes)
    ax.set_title(f"{collection} cutout \u2014 {label}\n"
                 f"RA={ra_deg:.6f}\u00b0 Dec={dec_deg:+.6f}\u00b0 (asinh stretch)", fontsize=9)
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="arcsinh(flux)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def run_image_cutout(spec: Spectrum, output_dir: Path, release: str,
                     size_arcsec: float, instrument: str, obj_label: str) -> Path | None:
    """End-to-end: find the mosaic, fetch the cutout, render the PNG.

    Returns the PNG path, or None with a printed reason when no image covers
    the position (spectroscopy can exist without imaging coverage in a release).
    """
    if spec.ra is None or spec.dec is None:
        if spec.obj_id is not None:
            try:
                meta = dr1_source_coords([spec.obj_id], release=release).get(spec.obj_id)
                if meta and meta.get("ra") is not None:
                    spec.ra, spec.dec = meta["ra"], meta["dec"]
                    print(f"  coordinates resolved from the archive: "
                          f"RA={spec.ra:.6f} Dec={spec.dec:+.6f}")
            except RuntimeError as exc:
                print(f"  WARNING: coordinate lookup failed: {exc}", file=sys.stderr)
        if spec.ra is None or spec.dec is None:
            print("WARNING: --vis-cutout needs coordinates; none found in the file header "
                  "or the archive. Re-run with --obj-id (or --fetch-obj-ids) so the position "
                  "can be resolved, or use a file with RA/DEC in its META HDU.", file=sys.stderr)
            return None
    print(f"\nImage cutout ({instrument}, {size_arcsec:.0f}\u2033 around "
          f"RA={spec.ra:.6f} Dec={spec.dec:+.6f}):")
    print("  searching the archive for a covering mosaic...")
    try:
        mosaic = find_covering_mosaic(spec.ra, spec.dec, release=release, instrument=instrument)
    except RuntimeError as exc:
        print(f"  WARNING: mosaic lookup failed: {exc}", file=sys.stderr)
        return None
    if mosaic is None:
        print(f"  WARNING: no {instrument} mosaic in release '{release}' covers this position; "
              f"the spectrum has no co-registered published image there.", file=sys.stderr)
        return None
    print(f"  mosaic: {mosaic['file_name']}")
    out_fits = output_dir / f"vis_cutout.fits" if instrument == "VIS" else output_dir / f"{instrument.lower()}_cutout.fits"
    out_png = output_dir / f"vis_cutout.png" if instrument == "VIS" else output_dir / f"{instrument.lower()}_cutout.png"
    try:
        fetch_image_cutout(spec.ra, spec.dec, size_arcsec, mosaic, instrument, out_fits)
        render_image_cutout(out_fits, spec.ra, spec.dec, out_png, obj_label, collection=instrument)
    except (RuntimeError, OSError) as exc:
        print(f"  WARNING: cutout retrieval/render failed: {exc}", file=sys.stderr)
        return None
    print(f"  cutout written: {out_png.name} (+ {out_fits.name})")
    return out_png

# --------------------------------------------------------------------------- #
# Galactic-bulge lensing survey helpers (Euclid Q2 EGBS footprint + Gaia DR3)  #
# Grounded in: Beaulieu et al. 2026 (Euclid Q2 - The Euclid Galactic Bulge     #
# Survey, arXiv 2606.25883: nine VIS fields, 4.8 deg2, -1<l<2, -3.2<b<0,       #
# obsids 067068/067070/067071); Hunt & Reffert 2023 (A&A 673, A114,            #
# arXiv 2303.13424: blind HDBSCAN cluster search in 5D Gaia astrometry);       #
# O'Riordan et al. 2025 (A&A 694, A145, arXiv 2502.06505: NGC 6505 lens).      #
#                                                                              #
# NOTE ON Q2 AVAILABILITY (probed empirically): the ESDC Euclid TAP server     #
# serves schemas q1 and dr1 only; `q2.*` tables do not resolve and             #
# ivoa.obscore lists no Q2 release rows, so the per-dither EGBS catalogues     #
# (EUC_VIS_SWL-CAT-<obsid>-<dither>-<expnum>__*.fits) must currently be        #
# fetched through the ESA Cosmos Q2 data-access portal. The EGBS field         #
# centres below hard-code the published footprint so this analysis can be      #
# re-run unchanged on the Q2 catalogues when they reach the TAP.               #
# --------------------------------------------------------------------------- #

# Beaulieu et al. 2026, Table 1 (RA/Dec J2000 of the nine EGBS field centres).
EGBS_FIELDS = {
    1: (267.425, -30.019), 2: (267.441, -29.259), 3: (267.456, -28.499),
    4: (268.248, -28.610), 5: (268.237, -29.369), 6: (268.227, -30.129),
    7: (269.030, -30.236), 8: (269.036, -29.476), 9: (269.041, -28.716),
}

GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_DATALINK_URL = "https://gea.esac.esa.int/data-server/data"


def gaia_tap_query(adql: str, timeout: float = 300.0,
                   retries: int = 5, wait_s: float = 60.0) -> str:
    """Run a sync ADQL query against the Gaia archive, returning CSV text.

    The Gaia archive has regular maintenance windows during which it serves an
    HTML 'Temporarily unavailable' page; that is detected and retried so a
    transient outage does not silently produce an empty dataset.
    """
    import time
    url = GAIA_TAP_URL + "?" + urllib.parse.urlencode(
        {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql})
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            if "<!doctype html" in text[:200].lower() or \
                    "temporarily unavailable" in text[:4000].lower():
                raise RuntimeError("Gaia archive is temporarily unavailable")
            return text
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                print(f"  Gaia TAP attempt {attempt + 1}/{retries + 1} failed "
                      f"({str(exc)[:100]}); retrying in {wait_s:.0f}s ...",
                      file=sys.stderr)
                time.sleep(wait_s)
    raise RuntimeError(f"Gaia TAP query failed after {retries + 1} attempts: "
                       f"{last_exc}")


def gaia_tap_rows(adql: str, timeout: float = 300.0,
                  retries: int = 5, wait_s: float = 60.0) -> list[dict]:
    text = gaia_tap_query(adql, timeout=timeout, retries=retries, wait_s=wait_s)
    return list(csv.DictReader(io.StringIO(text)))


def gaia_cone_astrometry(ra_deg: float, dec_deg: float, radius_deg: float,
                         g_max: float = 18.5,
                         extra_where: str = "") -> list[dict]:
    """Gaia DR3 astrometry+photometry in a cone, quality-cut for clustering.

    Cuts follow common bulge-cluster practice: positive parallax with S/N>3,
    proper-motion errors < 1 mas/yr and ruwe < 1.4 (astrometrically clean).
    In the crowded inner bulge Gaia is incomplete below G~19 anyway
    (Beaulieu et al. 2026 discuss the analogous EGBS crowding limits).
    """
    adql = (
        "SELECT source_id, ra, dec, parallax, parallax_error, parallax_over_error, "
        "pmra, pmra_error, pmdec, pmdec_error, phot_g_mean_mag, phot_bp_mean_mag, "
        "phot_rp_mean_mag, ruwe, astrometric_n_good_obs_al "
        "FROM gaiadr3.gaia_source "
        "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        "CIRCLE('ICRS', {ra}, {dec}, {rad})) "
        "AND phot_g_mean_mag < {gmax} "
        "AND parallax IS NOT NULL AND parallax_over_error > 3 "
        "AND pmra IS NOT NULL AND pmdec IS NOT NULL "
        "AND pmra_error < 1.0 AND pmdec_error < 1.0 AND ruwe < 1.4"
        + (f" {extra_where}" if extra_where else "")
    ).format(ra=repr(float(ra_deg)), dec=repr(float(dec_deg)),
             rad=repr(float(radius_deg)), gmax=repr(float(g_max)))
    return gaia_tap_rows(adql, timeout=600)


def gaia_xp_sampled_spectra(source_ids: Iterable[int], cache_dir: Path,
                            chunk: int = 200) -> dict[int, dict]:
    """Gaia DR3 BP/RP *sampled* mean spectra via the DataLink batch service.

    Returns {source_id: {"wl_nm": array, "flux": array, "flux_err": array}}.
    Uses the data-server XP_SAMPLED product (343 samples, 336-1020 nm) -- no
    array-indexing ADQL tricks, and results are cached per chunk of ids.
    """
    import time
    from astropy.io.votable import parse as vo_parse
    cache_dir.mkdir(parents=True, exist_ok=True)
    ids = sorted({int(i) for i in source_ids})
    out: dict[int, dict] = {}
    for k in range(0, len(ids), chunk):
        part = ids[k:k + chunk]
        cache = cache_dir / f"xp_sampled_{part[0]}_{part[-1]}.xml"
        if not cache.exists():
            data = urllib.parse.urlencode({
                "IDS": ",".join(str(i) for i in part),
                "RETRIEVAL_TYPE": "XP_SAMPLED",
                "DATA_RELEASE": "Gaia DR3", "FORMAT": "votable",
                "VALID_DATA": "true"}).encode()
            req = urllib.request.Request(GAIA_DATALINK_URL, data=data,
                                         headers={"User-Agent":
                                                  "nisp-quasar-workbench/1.0"})
            blob = b""
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        blob = resp.read()
                    break
                except Exception as exc:
                    if attempt == 3:
                        print(f"  XP spectra chunk {k // chunk}: failed "
                              f"({str(exc)[:100]}); skipped", file=sys.stderr)
                    time.sleep(20 * (attempt + 1))
            if not blob:
                continue
            cache.write_bytes(blob)
        try:
            vot = vo_parse(cache)
        except Exception as exc:
            print(f"  WARNING: could not parse XP sample {cache.name}: {exc}",
                  file=sys.stderr)
            continue
        for row in vot.get_first_table().to_table(use_names_over_ids=True):
            try:
                sid = int(row["source_id"])
                wl = np.asarray(row["wavelength"], dtype=float)   # nm
                fl = np.asarray(row["flux"], dtype=float)
                fe = np.asarray(row["fluxError"], dtype=float)
            except Exception:
                continue
            if wl.size and np.isfinite(fl).any():
                out[sid] = {"wl_nm": wl, "flux": fl, "flux_err": fe}
    return out


def stellar_cluster_search(ra_deg: np.ndarray, dec_deg: np.ndarray,
                           pmra: np.ndarray, pmdec: np.ndarray,
                           parallax: np.ndarray,
                           scales: tuple[float, float, float] = (0.05, 1.2, 0.4),
                           k_nn: int = 5, min_members: int = 12,
                           cut_percentiles: tuple[float, ...] =
                           (85.0, 90.0, 93.0, 96.0, 98.0),
                           persistence_levels: int = 3,
                           coherence_min: float = 4.0,
                           compact_max_deg: float = 0.3,
                           rng_seed: int = 12345,
                           verbose: bool = False
                           ) -> tuple[np.ndarray, list[dict]]:
    """Blind star-cluster search in 5D astrometric space, in the spirit of
    Hunt & Reffert (2023, A&A 673, A114) but *deliberately simplified* so the
    pipeline needs no new dependencies (they use HDBSCAN proper):

    1. A plane is fitted to and subtracted from (pmra*, pmdec) against sky
       position -- essential towards the bulge, where the systematic PM field
       (reflex motion + Galactic rotation) varies by ~mas/yr per degree.
    2. Sources are embedded in a scaled 5D space (ra*cos(dec), dec, pmra*,
       pmdec, parallax); the scales (`scales`) are set to typical cluster
       extents (angular sigma ~3', PM sigma ~1 mas/yr, sigma_plx ~0.4 mas).
    3. Density clustering via **mutual reachability** (Campello et al. 2013,
       the core of HDBSCAN): mreach(a,b) = max(d_k(a), d_k(b), d(a,b)) with
       d_k the distance to the `k_nn`-th neighbour. The minimum spanning tree
       of the mutual-reachability graph is cut at each percentile in
       `cut_percentiles` of its edge weights -- density-adaptive, so the
       linking survives the huge smooth bulge background that defeats
       fixed-radius linkage. A candidate group is kept only if it **persists**
       (same members to Jaccard > 0.7) across at least `persistence_levels`
       consecutive cut levels -- the simplified equivalent of the HDBSCAN
       cluster-persistence criterion; single-cut fragments of the smooth
       background do not survive this test.
    4. Significance gate: each surviving group must have a proper-motion
       coherence > `coherence_min` sigma of the field and an rms radius
       < `compact_max_deg`. After step 1 the *field* has zero mean motion, so
       spatial overdensity fragments have |<PM>| ~ field_scatter/sqrt(N) and
       fail the coherence gate, while genuine co-moving groups pass it.

    Returns (labels array [-1 = field], list of per-candidate diagnostic
    dicts with keys: members, n, null_max_group, pm_coherence_sigma,
    accepted).
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(rng_seed)
    ra = np.asarray(ra_deg, float)
    dec = np.asarray(dec_deg, float)
    pmra = np.asarray(pmra, float)
    pmdec = np.asarray(pmdec, float)
    plx = np.asarray(parallax, float)
    n = ra.size
    labels = np.full(n, -1, dtype=int)
    if n < min_members:
        return labels, []

    # --- 1. detrend the proper-motion field against sky position -----------
    xs = (ra - ra.mean()) * np.cos(np.radians(dec.mean()))
    ys = dec - dec.mean()
    A = np.column_stack([np.ones(n), xs, ys])
    pmra_star = pmra * np.cos(np.radians(dec))
    pmra_t = pmra_star - A @ np.linalg.lstsq(A, pmra_star, rcond=None)[0]
    pmdec_t = pmdec - A @ np.linalg.lstsq(A, pmdec, rcond=None)[0]

    # --- 2. scaled 5D space -------------------------------------------------
    s_pos, s_pm, s_plx = scales
    feats = np.column_stack([xs / s_pos, ys / s_pos,
                             pmra_t / s_pm, pmdec_t / s_pm, plx / s_plx])

    def mutual_reach_mst(f5: np.ndarray) -> tuple[np.ndarray, np.ndarray,
                                                  np.ndarray]:
        """MST of the kNN mutual-reachability graph (vectorised). The graph
        keeps each point's k nearest neighbours; mreach is symmetric by
        construction (max of the two core distances and the pair distance)."""
        nn = min(k_nn + 1, len(f5))
        d_knn, i_knn = cKDTree(f5).query(f5, k=nn)
        d_core = d_knn[:, -1]                      # distance to k-th neighbour
        a_all = np.repeat(np.arange(len(f5)), nn - 1)
        b_all = i_knn[:, 1:].ravel()
        ok = b_all != a_all
        a_all, b_all = a_all[ok], b_all[ok]
        d_pair = d_knn[:, 1:].ravel()[ok]
        mreach = np.maximum(d_pair, np.maximum(d_core[a_all], d_core[b_all]))
        graph = coo_matrix((mreach, (a_all, b_all)),
                           shape=(len(f5), len(f5))).tocsr()
        mst = minimum_spanning_tree(graph)
        r, c = mst.nonzero()
        w = np.asarray(mst[r, c]).ravel()
        return r, c, w

    def components_below(r: np.ndarray, c: np.ndarray, w: np.ndarray,
                         cut: float) -> list[np.ndarray]:
        """Connected components of the MST edges with weight <= cut."""
        keep = w <= cut
        parent = np.arange(n_pts[0])
        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for a, b in zip(r[keep], c[keep]):
            pa_, pb_ = find(a), find(b)
            if pa_ != pb_:
                parent[pa_] = pb_
        comps: dict[int, list[int]] = {}
        for i in range(n_pts[0]):
            comps.setdefault(find(i), []).append(i)
        return [np.array(v) for v in comps.values()]

    r_mst, c_mst, w_mst = mutual_reach_mst(feats)
    n_pts = [feats.shape[0]]

    # --- 3. persistence across cut levels (mini-EOM) --------------------------
    comp_maps: list[dict[int, frozenset]] = []
    for pct in cut_percentiles:
        if w_mst.size == 0:
            comps_i = [np.arange(len(feats))]
        else:
            comps_i = components_below(r_mst, c_mst, w_mst,
                                       float(np.percentile(w_mst, pct)))
        comp_maps.append({int(c_[0]): frozenset(c_.tolist()) for c_ in comps_i
                          if len(c_) >= min_members})
    # grow stable groups: at each level, a group persists if a same-seed
    # component overlaps it with Jaccard > 0.7
    stable: dict[int, dict[int, frozenset]] = {}
    for lvl, cmap in enumerate(comp_maps):
        for seed, comp in cmap.items():
            if lvl == 0:
                stable[seed] = {lvl: comp}
                continue
            prev = stable.get(seed)
            if prev is None:
                # try to attach to a group that existed one level earlier
                for s0, lv in list(stable.items()):
                    if lvl - 1 in lv:
                        pv = lv[lvl - 1]
                        inter = len(pv & comp)
                        if inter / max(1, len(pv | comp)) > 0.7:
                            stable[s0][lvl] = comp
                            prev = lv
                            break
                if prev is None:
                    stable[seed] = {lvl: comp}
            else:
                inter = len(prev[lvl - 1] & comp)
                if inter / max(1, len(prev[lvl - 1] | comp)) > 0.7:
                    prev[lvl] = comp
                else:
                    stable[seed] = {lvl: comp}
    # candidates = groups persisting across >= persistence_levels levels
    comps = []
    for seed, lv in stable.items():
        if len(lv) >= persistence_levels:
            comps.append(np.array(sorted(lv[max(lv)])))
    if verbose:
        sizes = sorted((len(c) for c in comps), reverse=True)[:8]
        print(f"  [search] {n} sources -> {len(comps)} persistent groups; "
              f"top sizes: {sizes}")

    # --- 4. significance gate: PM coherence + sky compactness ----------------
    pm_field_scale = max(0.5, float(np.hypot(np.std(pmra_t), np.std(pmdec_t))))
    diag: list[dict] = []
    for members in comps:
        m = len(members)
        if m < min_members:
            continue
        idx = np.asarray(members)
        g_pm = np.array([pmra_t[idx].mean(), pmdec_t[idx].mean()])
        coh = float(np.hypot(g_pm[0], g_pm[1]) /
                    (pm_field_scale / np.sqrt(m) + 1e-9))
        rms_rad = float(np.sqrt(np.mean((xs[idx] - xs[idx].mean()) ** 2 +
                                        (ys[idx] - ys[idx].mean()) ** 2)))
        ok = bool(coh >= coherence_min and rms_rad <= compact_max_deg)
        if ok:
            labels[idx] = len(diag)
        diag.append({"members": idx, "n": int(m),
                     "pm_coherence_sigma": coh, "rms_radius_deg": rms_rad,
                     "accepted": ok})
    diag.sort(key=lambda d: -d["n"])
    if verbose:
        ncand = sum(1 for d in diag if d["n"] >= min_members)
        nacc = sum(1 for d in diag if d["accepted"])
        print(f"  [search] {ncand} candidates >= {min_members} members, "
              f"{nacc} passed the gate")
    return labels, diag

def cluster_einstein_radius_arcsec(mass_solar: float, d_lens_kpc: float,
                                   d_source_kpc: float = float("inf")) -> float:
    """Einstein radius of a point-mass lens in arcseconds.

    theta_E = sqrt( (4GM/c^2) * D_ls / (D_l * D_s) ); 4GM/c^2 = 5.906 km per
    solar mass. d_source_kpc=inf (far background) gives the sqrt(4GM/(c^2 D_l))
    limit. This single formula spans the whole comparison chain of example 6:
    ~10^6 Msun star clusters at ~8 kpc, the 2.5" NGC 6505 lens at 178 Mpc, and
    the ~10^12 Msun quasar-host haloes of example 5 at z~1.5.
    """
    four_gm_over_c2_km = 5.906 * float(mass_solar)            # km
    d_l_km = float(d_lens_kpc) * 3.0856776e16                  # kpc -> km
    if not np.isfinite(d_source_kpc):
        return float(np.degrees(np.sqrt(four_gm_over_c2_km / d_l_km)) * 3600.0)
    d_s_km = float(d_source_kpc) * 3.0856776e16
    d_ls_km = d_s_km - d_l_km
    if d_ls_km <= 0:
        return 0.0
    theta_rad = np.sqrt(four_gm_over_c2_km * d_ls_km / (d_l_km * d_s_km))
    return float(np.degrees(theta_rad) * 3600.0)


def iau_style_designation(ra_deg: float, dec_deg: float,
                          prefix: str = "NQO") -> str:
    """Provisional designation in IAU style: <prefix> JHHMMSS.s+DDMMSS.

    The 'NQO' prefix stands for the NISP-Quasar-Observatory examples; per IAU
    conventions a designation only becomes official after registration with
    the IAU, so these are explicitly *provisional* catalogue names.
    """
    ra_h = ra_deg / 15.0
    h = int(ra_h)
    m = int((ra_h - h) * 60)
    s = (ra_h - h - m / 60.0) * 3600.0
    dec_d = int(abs(dec_deg))
    dec_m = int((abs(dec_deg) - dec_d) * 60)
    dec_s = (abs(dec_deg) - dec_d - dec_m / 60.0) * 3600.0
    sign = "+" if dec_deg >= 0 else "-"
    return (f"{prefix} J{h:02d}{m:02d}{s:04.1f}"
            f"{sign}{dec_d:02d}{dec_m:02d}{dec_s:02.0f}")


# --------------------------------------------------------------------------- #
# SNR(z) population survey + instrument-limits guide (--snr-survey)            #

# Grounded in: Euclid Q1 SPE (Le Brun et al. 2025, arXiv 2503.15308;           #
# red grism 1206-1892 nm, R~500, H_E<22.5 extraction, Halpha flux limit        #
# 2e-16 erg/s/cm2, 89% success in 0.9<z<1.8); Gabarra et al. 2023 (A&A 676,    #
# A34: 3.5-sigma continuum limits H=19.5 Wide / 20.8 Deep for 0.4" disks);     #
# Fu et al. 2026 (A&A 711, A285: J_E<=21.5/H_E<=21.3 Q1 QSO depth);            #
# Euclid QSO physical properties Q1 paper (arXiv 2609.20947: S/N 47..4).       #
# --------------------------------------------------------------------------- #

SNR_SURVEY_Z_BINS = [(0.0, 0.9), (0.9, 1.8), (1.8, 2.5), (2.5, 3.5),
                     (3.5, 5.0), (5.0, 7.0), (7.0, 9.5)]
SNR_SURVEY_GRISMS = {
    "RGS": (1.206, 1.892, "red grism (Q1 + DR1 wide/deep)"),
    "BGS": (0.92, 1.27, "blue grism (deep fields, future releases)"),
}
SNR_SURVEY_LINES = [
    ("Ly\u03b1 1216", 0.1216), ("C IV 1549", 0.1549), ("C III] 1909", 0.1909),
    ("Mg II 2799", 0.2799), ("[Ne V] 3426", 0.3426), ("[O II] 3727", 0.3727),
    ("H\u03b2 4861", 0.4861), ("[O III] 5007", 0.5007), ("H\u03b1 6563", 0.6563),
]


def _primary_spe_line(z: float) -> str:
    """The defining broad/quasar line falling in the NISP red grism at z."""
    if z < 0.84:
        return "none in RGS"
    if z <= 1.88:
        return "H\u03b1"
    if z <= 2.23:
        return "weak/none"
    if z <= 2.78:
        return "[O III]"
    if z <= 3.31:
        return "[O II]"
    if z <= 5.76:
        return "Mg II"
    if z <= 8.92:
        return "C III]"
    return "none in RGS"


def _snr_survey_population(release: str, per_bin: int = 2500) -> list[dict]:
    """Stratified sample of rank-1 QSO candidates with extracted spectra."""
    rows: list[dict] = []
    for lo, hi in SNR_SURVEY_Z_BINS:
        adql = (f"SELECT TOP {int(per_bin)} q.object_id, q.spe_z, q.spe_z_err, "
                f"q.spe_cont_snr, q.spe_z_rel "
                f"FROM {release}.spectro_zcatalog_spe_qso_candidates AS q "
                f"INNER JOIN {release}.spectra_source AS s ON q.object_id = s.source_id "
                f"WHERE q.spe_rank=1 AND q.spe_z>={lo} AND q.spe_z<{hi} "
                f"AND q.spe_cont_snr IS NOT NULL ORDER BY q.object_id")
        rows.extend(_tap_sync_csv(adql, timeout=300))
    return rows


def _snr_survey_h_mags(obj_ids: list[int], release: str,
                       chunk: int = 25) -> dict[int, float]:
    """H_E (AB) from {release}.mer_catalogue flux_h_templfit (uJy -> AB)."""
    out: dict[int, float] = {}
    ids = [str(int(i)) for i in obj_ids]
    for k in range(0, len(ids), chunk):
        part = ",".join(ids[k:k + chunk])
        adql = (f"SELECT object_id, flux_h_templfit FROM {release}.mer_catalogue "
                f"WHERE object_id IN ({part}) AND flux_h_templfit > 0")
        try:
            for r in _tap_sync_csv(adql, timeout=180):
                f = float(r["flux_h_templfit"])
                if f > 0:
                    out[int(r["object_id"])] = 23.9 - 2.5 * math.log10(f)
        except Exception as exc:
            print(f"  WARNING: H_E magnitude lookup failed for a chunk: {exc}",
                  file=sys.stderr)
    return out


def _snr_survey_pick_subsample(pop: list[dict], n_sub: int,
                               seed: int = 11) -> list[dict]:
    """Stratified selection across the z bins, preferring reliable redshifts."""
    rng = np.random.default_rng(seed)
    per_bin = max(2, int(math.ceil(n_sub / len(SNR_SURVEY_Z_BINS))))
    chosen: list[dict] = []
    for lo, hi in SNR_SURVEY_Z_BINS:
        rows = [r for r in pop if lo <= float(r["spe_z"]) < hi]
        if not rows:
            continue

        def rel_key(r: dict) -> float:
            v = r.get("spe_z_rel")
            try:
                return float(v) if v not in (None, "") else 0.0
            except (TypeError, ValueError):
                return 0.0

        rows.sort(key=lambda r: (-rel_key(r), float(r["spe_cont_snr"])))
        head = rows[:per_bin * 3]
        rng.shuffle(head)
        chosen.extend(head[:per_bin])
    return chosen


def _snr_survey_measure(paths: dict[int, Path]) -> list[dict]:
    """Run the workbench's own per-bin S/N measure on downloaded spectra.
    Spectra whose median flux is <= 0 (continuum below the noise) are kept as
    explicit non-detections rather than dropped."""
    measured: list[dict] = []
    for oid, path in sorted(paths.items()):
        try:
            spec = read_euclid_spectrum(str(path), oid, None, 1.0)
            prep = _match_prepare_spec(spec)
            good = spec.good
            med_flux = float(np.median(spec.flux[good])) if good.sum() else float("nan")
            if prep is not None:
                snr = float(np.median(1.0 / prep[2]))
                nbins = int(prep[0].size)
            else:
                snr, nbins = float("nan"), 0
            measured.append({
                "object_id": oid,
                "grism": spec.grism,
                "n_good_bins": nbins,
                "pipeline_median_bin_snr": snr,
                "median_flux_10-16_erg_s_cm2": med_flux,
                "continuum_detected": prep is not None,
            })
        except Exception as exc:
            print(f"  WARNING: measurement failed for {oid}: {exc}", file=sys.stderr)
    return measured


def _plot_snr_limits_guide(pop: list[dict], measured: list[dict],
                           h_mags: dict[int, float], out_png: Path,
                           release: str) -> None:
    z = np.array([float(r["spe_z"]) for r in pop])
    snr = np.array([float(r["spe_cont_snr"]) for r in pop])
    ok = np.isfinite(z) & np.isfinite(snr) & (snr > 0)
    z, snr = z[ok], snr[ok]
    use = z.size

    fig, (axA, axB, axC) = plt.subplots(3, 1, figsize=(12.5, 15.0))
    fig.suptitle(f"Euclid {release.upper()} NISP quasar spectroscopy: "
                 "how far can we go? (population + instrument limits)",
                 fontsize=13, fontweight="bold")

    # Panel A: the measured population SNR(z).
    axA.scatter(z, snr, s=3, alpha=0.18, color="#4878b0", edgecolors="none")
    if use:
        axA.set_yscale("log")
        edges = np.arange(0.0, 9.6, 0.25)
        mids, meds, p16, p84 = [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (z >= lo) & (z < hi)
            if sel.sum() >= 25:
                mids.append(0.5 * (lo + hi))
                meds.append(np.median(snr[sel]))
                p16.append(np.percentile(snr[sel], 16))
                p84.append(np.percentile(snr[sel], 84))
        if mids:
            mids, meds = np.array(mids), np.array(meds)
            p16, p84 = np.array(p16), np.array(p84)
            axA.fill_between(mids, p16, p84, color="#4878b0", alpha=0.18,
                             label="16-84% of the population")
            axA.plot(mids, meds, color="#123a6b", lw=2.0,
                     label="median (binned)")
    axA.axvspan(0.9, 1.8, color="#2e8b57", alpha=0.10)
    axA.text(1.35, axA.get_ylim()[1] * 0.6 if use else 100,
             "H\u03b1 target range\n0.9<z<1.8 (89% success)", ha="center",
             fontsize=8, color="#1f5c3d")
    axA.axvspan(1.88, 3.31, color="#b0563c", alpha=0.08)
    axA.text(2.6, axA.get_ylim()[1] * 0.02 if use else 2,
             "red-grism line desert\n(H\u03b1 out, Mg II in at z=3.3)",
             ha="center", fontsize=8, color="#7a3a26")
    if measured:
        mz = [m["z"] for m in measured if np.isfinite(m.get("pipeline_median_bin_snr", np.nan))]
        ms = [m["pipeline_median_bin_snr"] for m in measured
              if np.isfinite(m.get("pipeline_median_bin_snr", np.nan))]
        axA.scatter(mz, ms, marker="D", s=42, color="#d9772a", zorder=5,
                    edgecolors="k", linewidths=0.4,
                    label="this workbench, re-measured subsample")
    axA.set_xlabel("spectroscopic redshift z (SPE rank-1 QSO candidates)")
    axA.set_ylabel("ESA SPE continuum S/N")
    axA.set_xlim(0, 9.5)
    axA.legend(fontsize=8, loc="upper right")
    axA.grid(alpha=0.2)

    # Panel B: where the defining quasar lines land. The grisms are horizontal
    # wavelength bands; a line is visible where its track crosses the band.
    axB.axhspan(*SNR_SURVEY_GRISMS["RGS"][:2], color="#d9772a", alpha=0.12)
    axB.axhspan(*SNR_SURVEY_GRISMS["BGS"][:2], color="#7a5fb5", alpha=0.12)
    axB.text(0.15, 1.10, "BGS 0.92-1.27 \u03bcm\n(deep fields; not in the\nQ1/DR1 SPE release)",
             fontsize=7.5, color="#4a3380", va="center")
    axB.text(0.15, 1.30, "RGS 1.206-1.892 \u03bcm, R\u2248500 (Q1/DR1)",
             fontsize=8.5, color="#8a4a1e", va="center")
    for k, (name, lam) in enumerate(SNR_SURVEY_LINES):
        zlo, zhi = SNR_SURVEY_GRISMS["RGS"][0] / lam - 1.0, \
            SNR_SURVEY_GRISMS["RGS"][1] / lam - 1.0
        if zlo < 9.5 and zhi > 0:
            zz = np.linspace(max(zlo, 0.0), min(zhi, 9.5), 8)
            axB.plot(zz, [lam * (1 + t) for t in zz], lw=1.6, color="#123a6b")
            z_end = min(zhi, 9.4)
            dy = 0.09 * (1 if k % 2 == 0 else -1)
            axB.text(z_end + 0.08, lam * (1 + z_end) + dy, name,
                     fontsize=7.5, color="#123a6b", va="center")
    axB.set_xlabel("redshift z")
    axB.set_ylabel("observed wavelength [\u03bcm]")
    axB.set_xlim(0, 9.5)
    axB.set_ylim(0.6, 2.05)
    axB.grid(alpha=0.2)

    # Panel C: continuum sensitivity ladder.
    hmag = np.linspace(15.5, 24.8, 200)
    for label, h_lim, color in [
            ("Wide-survey exposure: 3.5\u03c3 continuum at H=19.5\n"
             "(0.4\u2033 disk galaxies; Gabarra et al. 2023)", 19.5, "#b0563c"),
            ("Deep exposure: 3.5\u03c3 at H=20.8 (same ref)", 20.8, "#7a5fb5")]:
        snr_curve = 3.5 * 10 ** (-0.4 * (hmag - h_lim))
        axC.plot(hmag, snr_curve, lw=1.8, color=color, label=label)
    axC.axvline(22.5, color="k", ls="--", lw=1.2)
    axC.text(22.55, 30, "H_E=22.5\nQ1 SPE extraction cut", fontsize=8)
    axC.axvline(21.5, color="#2e8b57", ls=":", lw=1.4)
    axC.text(21.55, 8, "J_E\u224821.5 / H_E\u224821.3\nQ1 QSO depth (Fu et al. 2026)",
             fontsize=8, color="#1f5c3d")
    axC.axvline(24.4, color="0.5", ls=":", lw=1.2)
    axC.text(24.45, 8, "NISP 5\u03c3\nphotometry\n(EWS)", fontsize=7.5, color="0.4")
    pts = [(h_mags[m["object_id"]], m["pipeline_median_bin_snr"])
           for m in measured
           if m["object_id"] in h_mags
           and np.isfinite(m.get("pipeline_median_bin_snr", np.nan))]
    if pts:
        axC.scatter([p[0] for p in pts], [p[1] for p in pts], marker="D",
                    s=22, color="#d9772a", edgecolors="k", linewidths=0.3,
                    alpha=0.85, zorder=5,
                    label=f"re-measured quasars (point sources, n={len(pts)}; "
                          "overlapping markers stack)")
        n_faint = sum(1 for x_h, y_h in pts if 21.4 <= x_h <= 22.6 and y_h < 1.0)
        axC.text(0.985, 0.72,
                 f"{n_faint}/{len(pts)} detections crowd into H=21.5-22.5 at "
                 "S/N<1\n(several stack at the same point: MER templfit\n"
                 "magnitudes pile up at the extraction limit)",
                 transform=axC.transAxes, ha="right", va="top", fontsize=7.5,
                 color="#7a3a26",
                 bbox=dict(boxstyle="round", fc="#fff5ee", ec="#b0563c",
                           alpha=0.9))
    axC.set_yscale("log")
    axC.set_xlim(15.5, 24.8)
    axC.set_xlabel("H_E (AB) — MER flux_h_templfit for the subsample")
    axC.set_ylabel("continuum S/N per bin")
    axC.legend(fontsize=8, loc="lower left")
    axC.grid(alpha=0.2)
    n_undet = sum(1 for m in measured if not m.get("continuum_detected", True))
    n_meas = len(measured)
    axC.text(0.985, 0.97,
             "point-like quasars beat the 0.4\u2033-disk continuum limit;\n"
             "H\u03b1 flux limit ~2e-16 erg/s/cm2 (Q1 SPE);\n"
             f"{n_undet}/{n_meas} subsample spectra: continuum undetected\n"
             "(lines yes, continuum no)\u2014 the faint end where the limit bites;\n"
             "published Q1 quasar spectra span S/N\u22484-47 (arXiv 2609.20947)",
             transform=axC.transAxes, ha="right", va="top", fontsize=7.5,
             bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.9))

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def run_snr_survey(args, output_dir: Path) -> int:
    """Population SNR(z) from the SPE QSO catalogue + re-measured subsample,
    with the defining-line map and the continuum sensitivity ladder."""
    release = args.release
    n_sub = int(args.snr_survey or 42)
    print(f"\nSNR survey ({release}): querying the SPE QSO candidate catalogue "
          "for the population sample...")
    try:
        pop = _snr_survey_population(release)
    except Exception as exc:
        print(f"ERROR: population query failed: {exc}", file=sys.stderr)
        return 2
    if not pop:
        print("ERROR: population query returned no rows.", file=sys.stderr)
        return 2
    for r in pop:
        r["primary_line"] = _primary_spe_line(float(r["spe_z"]))
    _write_csv(output_dir / "snr_survey_catalogue.csv", pop)
    print(f"  population sample: {len(pop)} rank-1 QSO candidates with extracted "
          f"spectra (stratified across z bins; snr_survey_catalogue.csv)")

    z = np.array([float(r["spe_z"]) for r in pop])
    snr = np.array([float(r["spe_cont_snr"]) for r in pop])
    ok = snr > 0
    print("  bin             n      median S/N    16-84%")
    for lo, hi in SNR_SURVEY_Z_BINS:
        sel = ok & (z >= lo) & (z < hi)
        if sel.sum():
            print(f"  {lo:>3.1f}-{hi:<3.1f}   {sel.sum():>6d}   "
                  f"{np.median(snr[sel]):>10.1f}   "
                  f"{np.percentile(snr[sel], 16):.1f}-{np.percentile(snr[sel], 84):.1f}")

    print(f"\n  selecting a stratified subsample (~{n_sub}) and downloading "
          "spectra from the archive...")
    picks = _snr_survey_pick_subsample(pop, n_sub)
    ids = [int(r["object_id"]) for r in picks]
    paths = fetch_dr1_spectra(ids, output_dir / f"euclid_{release}_snr_survey",
                              release=release)
    if not paths:
        print("ERROR: no spectra could be downloaded for the subsample.",
              file=sys.stderr)
        return 2
    print(f"  {len(paths)}/{len(ids)} spectra downloaded; re-measuring with the "
          "workbench pipeline...")
    z_by_id = {int(r["object_id"]): float(r["spe_z"]) for r in pop}
    measured = _snr_survey_measure(paths)
    for m in measured:
        m["z"] = z_by_id.get(m["object_id"], float("nan"))
        m["spe_cont_snr"] = next((float(r["spe_cont_snr"]) for r in pop
                                  if int(r["object_id"]) == m["object_id"]), np.nan)
        m["primary_line"] = _primary_spe_line(m["z"])
    h_mags = _snr_survey_h_mags([m["object_id"] for m in measured], release)
    for m in measured:
        m["h_e_ab"] = h_mags.get(m["object_id"], np.nan)
    _write_csv(output_dir / "snr_survey_objects.csv", measured)
    ok_meas = [m for m in measured if np.isfinite(m.get("pipeline_median_bin_snr", np.nan))]
    undet = [m for m in measured if not m.get("continuum_detected", True)]
    if undet:
        print(f"  NOTE: {len(undet)}/{len(measured)} subsample spectra have their "
              "continuum below the noise (median flux <= 0; the red grism sees "
              "their emission lines, not their continuum) — these are the faint "
              "end where the instrument limit bites.")
    if ok_meas:
        agree = [m["pipeline_median_bin_snr"] / m["spe_cont_snr"]
                 for m in ok_meas if m["spe_cont_snr"] > 0]
        med_ratio = float(np.median(agree)) if agree else float("nan")
        print(f"  measured {len(ok_meas)} spectra; median "
              f"(workbench S/N) / (SPE S/N) = {med_ratio:.2f}")

    guide = output_dir / "snr_limits_guide.png"
    try:
        _plot_snr_limits_guide(pop, measured, h_mags, guide, release)
    except Exception as exc:
        print(f"ERROR: guide plot failed: {exc}", file=sys.stderr)
        return 3
    print("\nCreated:")
    print("  snr_limits_guide.png  (population SNR(z) + defining-line map + "
          "sensitivity ladder)")
    print("  snr_survey_catalogue.csv / snr_survey_objects.csv")
    print("\nReading guide: panel A shows what the archive actually delivers "
          "per redshift (the rise to z~2.5-4 is selection, not sensitivity: "
          "flux-limited samples pick the bright tip of the luminosity "
          "function); panel B shows which quasar line is the workhorse at "
          "each z; panel C is the hard instrument limit the data sit on.")
    return 0



def run_batch_verification(args, output_dir: Path) -> int:
    """Batch mode: classify every listed OBJ_ID and report quasar recovery
    accuracy against the provided list of known quasars."""
    list_path = Path(args.batch_verify)
    ids: list[int] = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            ids.append(int(line.split(",")[0].split()[0]))
        except ValueError:
            print(f"WARNING: skipping non-numeric list entry: {line!r}", file=sys.stderr)
    if not ids:
        print("ERROR: no usable OBJ_IDs in the verification list.", file=sys.stderr)
        return 2

    templates = embedded_templates()
    if args.template_dir:
        ext = load_external_templates(Path(args.template_dir))
        for cls in ("quasar", "star"):
            if ext.get(cls):
                templates[cls] = ext[cls]

    print(f"Indexing {len(args.fits_files)} FITS file(s)...")
    index = dict(getattr(args, "fetched_files", None)
                 or index_obj_ids(args.fits_files))
    print(f"Indexed {len(index)} unique OBJ_IDs.\n")

    rows = []
    recovered = 0
    found = 0
    for oid in ids:
        fname = index.get(oid)
        row = {"obj_id": oid,
               "source_file": Path(fname).name if fname else "",
               "status": "", "classification": "", "best_redshift": "",
               "chi2_reduced_quasar": "", "chi2_reduced_star": "",
               "delta_chi2_reduced": "", "recovered_as_quasar": 0}
        if fname is None:
            row["status"] = "NOT_IN_PROVIDED_DATA"
            rows.append(row)
            continue
        found += 1
        try:
            spec = read_euclid_spectrum(
                fname, oid, None, args.flux_scale,
                quality_min=args.quality_min, reject_mask_bits=args.reject_mask_bits
            )
            _apply_fetch_metadata(spec, oid, getattr(args, "fetched_coords", None))
            _, summary = match_templates([spec], args.z_min, args.z_max,
                                         args.match_z_step, templates=templates)
            q, s = summary["best_quasar"], summary["best_star"]
            row["classification"] = summary["classification"]
            row["best_redshift"] = q["redshift"] if q else ""
            row["chi2_reduced_quasar"] = q["chi2_reduced"] if q else ""
            row["chi2_reduced_star"] = s["chi2_reduced"] if s else ""
            row["delta_chi2_reduced"] = summary["delta_chi2_reduced"]
            if summary["classification"] == "QUASAR":
                recovered += 1
                row["recovered_as_quasar"] = 1
        except Exception as exc:
            row["status"] = f"ERROR: {exc}"
        rows.append(row)

    _write_csv(output_dir / "batch_template_verification.csv", rows)
    print("Batch template-match verification of known quasars:")
    print(f"  requested: {len(ids)}   found in data: {found}   "
          f"recovered as QUASAR: {recovered}")
    if found:
        print(f"  quasar recovery accuracy: {recovered / found:.1%} "
              f"({recovered}/{found} of the objects present in the data)")
    misses = [r["obj_id"] for r in rows if r["source_file"] and not r["recovered_as_quasar"]]
    if misses:
        preview = ", ".join(str(m) for m in misses[:20])
        more = " ..." if len(misses) > 20 else ""
        print(f"  not recovered ({len(misses)}): {preview}{more}")
    print(f"\nPer-object results written to {output_dir / 'batch_template_verification.csv'}")
    return 0


# ---------------------------------------------------------------------------
# Gravitational-lens screening: foreground absorbers and close quasar pairs
# ---------------------------------------------------------------------------

# Narrow absorption systems typical of intervening/deflector galaxies, with
# (rest wavelength, relative weight). Weights follow the oscillator-strength
# driven doublet ratios.
_LENS_ABSORBERS = (
    ("Mg II", ((2796.35, 2.0), (2803.53, 1.0))),
    ("Fe II", ((2586.65, 1.0), (2600.17, 1.2))),
    ("Mg I", ((2852.96, 1.0),)),
    ("Ca II H&K", ((3934.78, 2.0), (3969.59, 1.0))),
    ("Na D", ((5889.95, 1.0), (5895.92, 0.7))),
)

# Reliability prior per system, used to order candidates when the same
# observed absorption line could belong to several systems (e.g. the classic
# Mg II <-> Na D doublet-separation alias).
_SYSTEM_PRIOR = {"Mg II": 3.0, "Fe II": 2.5, "Ca II H&K": 2.5,
                 "Mg I": 1.2, "Na D": 1.0}

_ARCSEC_PER_RAD = 206264.806247


def einstein_radius_arcsec(z_lens: float, z_source: float | None,
                           sigma_kms: float) -> float | None:
    """Singular-isothermal-sphere Einstein radius (arcsec) for a deflector of
    velocity dispersion sigma_kms lensing a source at z_source."""
    if z_source is None or not (z_source > z_lens > 0.0):
        return None
    d_s = Planck18.angular_diameter_distance(z_source).value
    d_ls = Planck18.angular_diameter_distance_z1z2(z_lens, z_source).value
    if not (d_s > 0 and np.isfinite(d_ls)):
        return None
    return 4.0 * math.pi * (sigma_kms / C_KMS) ** 2 * (d_ls / d_s) * _ARCSEC_PER_RAD


def detect_foreground_absorbers(spec: Spectrum, z_qso: float | None,
                                min_snr: float = 6.0,
                                core_min_sigma: float = 3.0) -> list[dict]:
    """Matched-filter search for narrow foreground absorption systems
    (Mg II, Fe II, Mg I, Ca II H&K, Na D) at z_abs < z_qso: the spectroscopic
    signature of a possible intervening deflector galaxy along the sightline.

    The core depth is the mean of the three deepest bins in each component
    window (narrow absorbers are unresolved at R~600, so a window MEAN would
    dilute them). Candidates whose bluest component coincides with an already
    accepted, higher-priority system are rejected as aliases (one observed
    line, one explanation)."""
    p = _match_prepare_spec(spec)
    if p is None:
        return []
    wl, fl, sig = p
    kernel = min(201, (wl.size // 2) * 2 + 1)
    cont = median_filter(fl, size=kernel, mode="nearest")
    depth = (cont - fl) / sig
    usable = (cont > 0.05) & np.isfinite(depth)
    lam_lo, lam_hi = float(wl.min()), float(wl.max())
    z_ceil = (z_qso - 0.03) if z_qso is not None else 9.0

    candidates = []
    for system, comps in _LENS_ABSORBERS:
        rest_max = max(r for r, _ in comps)
        rest_min = min(r for r, _ in comps)
        z_lo = max(0.01, lam_lo / rest_max - 1.0)
        z_hi = min(z_ceil, lam_hi / rest_min - 1.0)
        if z_hi <= z_lo:
            continue
        best = None
        for z_abs in np.arange(z_lo, z_hi, 0.001):
            depths = []
            weights = []
            ok = True
            for rest, weight in comps:
                center = rest * (1.0 + z_abs)
                half = center * 700.0 / C_KMS
                use = usable & (wl >= center - half) & (wl <= center + half)
                if int(use.sum()) < 3:
                    ok = False
                    break
                top3 = np.sort(depth[use])[::-1][:3]
                depths.append(float(np.mean(top3)))
                weights.append(weight)
            if not ok:
                continue
            blue = depths[0]
            if blue < core_min_sigma:
                continue
            if len(depths) > 1 and min(depths[1:]) < 0.25 * blue:
                continue
            flank = 0.0
            c0 = comps[0][0] * (1.0 + z_abs)
            for shift in (-2000.0, 2000.0):
                c = c0 * (1.0 + shift / C_KMS)
                use = usable & (wl >= c - c0 * 400.0 / C_KMS) \
                    & (wl <= c + c0 * 400.0 / C_KMS)
                if int(use.sum()) >= 2:
                    flank = max(flank, float(np.mean(depth[use])))
            if blue < flank + 1.0:
                continue
            snr = float(sum(w * d for w, d in zip(weights, depths))
                        / math.sqrt(sum(w * w for w in weights) / 3.0))
            if snr < min_snr:
                continue
            if best is None or snr > best["snr"]:
                best = {"system": system, "z_abs": float(z_abs), "snr": snr,
                        "core_depth_sigma": blue, "n_components": len(comps)}
        if best is not None:
            best["priority"] = best["snr"] * _SYSTEM_PRIOR.get(system, 1.0)
            best["blue_obs_a"] = comps[0][0] * (1.0 + best["z_abs"])
            candidates.append(best)

    kept = []
    for cand in sorted(candidates, key=lambda r: r["priority"], reverse=True):
        alias = False
        for other in kept:
            dv = C_KMS * abs(cand["blue_obs_a"] - other["blue_obs_a"]) \
                / (0.5 * (cand["blue_obs_a"] + other["blue_obs_a"]))
            if dv < 800.0:
                alias = True
                break
        if not alias:
            kept.append(cand)

    for row in kept:
        for sigma in (180.0, 230.0, 280.0):
            t = einstein_radius_arcsec(row["z_abs"], z_qso, sigma)
            key = f"theta_e_{int(sigma)}kms_arcsec"
            row[key] = t if t is not None else ""
    return kept


def print_lens_screen(rows: list[dict], z_qso: float, obj_id: int | None) -> None:
    name = f"OBJ_ID {obj_id}" if obj_id is not None else "object"
    print(f"\nForeground-absorber lens screen ({name}, z_qso = {z_qso:.4f}):")
    if not rows:
        print("  no significant narrow absorption systems found (S/N >= 6, "
              "z_abs < z_qso); no absorption-selected lens candidate")
        return
    for row in rows:
        print(f"  {row['system']:<10s} z_abs={row['z_abs']:.4f}  "
              f"S/N={row['snr']:.1f}  depth={row['core_depth_sigma']:.1f} sigma")
        agreeing = [r for r in rows
                    if r is not row
                    and C_KMS * abs(r["z_abs"] - row["z_abs"])
                    / (1.0 + 0.5 * (r["z_abs"] + row["z_abs"])) < 800.0]
        if agreeing:
            names = ", ".join(sorted(r["system"] for r in agreeing))
            print(f"    -> consistent with {names} at the same redshift: "
                  "multi-line foreground system")
        for sigma in (180.0, 230.0, 280.0):
            t = einstein_radius_arcsec(row["z_abs"], z_qso, sigma)
            if t is not None:
                print(f"    -> if this is the deflector: expected theta_E = {t:.2f}\" "
                      f"(SIS, sigma_v={sigma:.0f} km/s, z_s={z_qso:.3f})")
    print("  LENS CANDIDATE (absorption-selected): check VIS/NIR imaging at this "
          "position for multiple images or an arc, and cross-match with the Euclid "
          "DR1 strong-lens catalogues (ECLIPSE; lensed-quasar pair searches).")


def _line_contrast(p: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    wl, fl, _ = p
    kernel = min(201, (wl.size // 2) * 2 + 1)
    cont = median_filter(fl, size=kernel, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        c = fl / cont
    c = np.where(np.isfinite(c), np.clip(c, 0.0, 10.0), 1.0)
    return wl, c


def _pair_spectrum_correlation(spec_a: Spectrum, spec_b: Spectrum) -> float | None:
    """Pearson correlation of the continuum-normalized (line-contrast) spectra
    of two quasars: high for two images of the same lensed source."""
    pa, pb = _match_prepare_spec(spec_a), _match_prepare_spec(spec_b)
    if pa is None or pb is None:
        return None
    wla, ca = _line_contrast(pa)
    wlb, cb = _line_contrast(pb)
    if wlb[0] > wla[-1] or wlb[-1] < wla[0]:
        return None
    cb_on_a = np.interp(wla, wlb, cb)
    use = (wla >= max(wla[0], wlb[0])) & (wla <= min(wla[-1], wlb[-1]))
    if int(use.sum()) < 100:
        return None
    x, y = ca[use], cb_on_a[use]
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def make_lens_pair_plot(entry_a: dict, entry_b: dict, pair: dict,
                        output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for entry, color in ((entry_a, "#1f77b4"), (entry_b, "#d62728")):
        p = _match_prepare_spec(entry["spec"])
        if p is None:
            continue
        wl, contrast = _line_contrast(p)
        ax.plot(wl, contrast, color=color, lw=0.8, alpha=0.85,
                label=f"{entry['obj_id']} (z={entry['z']:.4f})")
    ax.set_ylim(0.0, 4.0)
    ax.set_xlabel("observed wavelength (Angstrom)")
    ax.set_ylabel("flux / continuum")
    corr = pair["spectral_correlation"]
    corr_txt = f"{corr:.3f}" if corr != "" else "n/a"
    ax.set_title(f"Candidate lensed quasar pair: sep={pair['separation_arcsec']:.2f}\", "
                 f"dv={pair['delta_v_km_s']:.0f} km/s, spectral r={corr_txt}")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_lens_pair_search(args, output_dir: Path) -> int:
    """Batch mode mirroring the Euclid DR1-Foundation lensed-quasar search:
    template-match every OBJ_ID in the tiles, then flag close pairs
    (0.1-4 arcsec, consistent redshifts, matching spectra) as candidate
    strongly lensed quasars whose images can be compared spectrum-to-spectrum."""
    index = dict(getattr(args, "fetched_files", None)
                 or index_obj_ids(args.fits_files))
    print(f"Indexed {len(index)} unique OBJ_IDs; template-matching each spectrum...")
    entries = []
    for n, (oid, fname) in enumerate(sorted(index.items()), 1):
        try:
            spec = read_euclid_spectrum(
                fname, oid, None, args.flux_scale,
                quality_min=args.quality_min, reject_mask_bits=args.reject_mask_bits)
            _apply_fetch_metadata(spec, oid, getattr(args, "fetched_coords", None))
            _, summary = match_templates([spec], args.z_min, args.z_max,
                                         args.match_z_step)
            q, s = summary["best_quasar"], summary["best_star"]
            z = None
            if q is not None and (summary["classification"] == "QUASAR"
                                  or (summary["classification"] == "AMBIGUOUS"
                                      and (s is None or q["chi2_reduced"] < s["chi2_reduced"]))):
                z = q["redshift"]
            entries.append({"obj_id": oid, "file": Path(fname).name, "spec": spec,
                            "class": summary["classification"], "z": z})
        except Exception as exc:
            print(f"WARNING: {oid} skipped: {exc}", file=sys.stderr)
        if n % 50 == 0:
            print(f"  ...{n}/{len(index)}")
    _write_csv(output_dir / "lens_pair_objects.csv",
               [{k: v for k, v in e.items() if k != "spec"} for e in entries])

    quasars = [e for e in entries if e["z"] is not None
               and e["spec"].ra is not None and e["spec"].dec is not None]
    namb = sum(1 for e in quasars if e["class"] == "AMBIGUOUS")
    print(f"Classified {len(entries)} objects; {len(quasars)} have quasar "
          f"redshifts and usable positions"
          + (f" ({namb} borderline AMBIGUOUS, kept on quasar-favored chi2)" if namb else "")
          + ".")

    pairs = []
    for i in range(len(quasars)):
        for j in range(i + 1, len(quasars)):
            a, b = quasars[i], quasars[j]
            sep = SkyCoord(a["spec"].ra * u.deg, a["spec"].dec * u.deg).separation(
                SkyCoord(b["spec"].ra * u.deg, b["spec"].dec * u.deg)).arcsec
            if not 0.1 <= sep <= 4.0:
                continue
            dv = C_KMS * abs(a["z"] - b["z"]) / (1.0 + 0.5 * (a["z"] + b["z"]))
            if dv > 1000.0:
                continue
            corr = _pair_spectrum_correlation(a["spec"], b["spec"])
            pairs.append({
                "obj_id_1": a["obj_id"], "obj_id_2": b["obj_id"],
                "separation_arcsec": float(sep),
                "z_1": a["z"], "z_2": b["z"], "delta_v_km_s": float(dv),
                "spectral_correlation": corr if corr is not None else "",
                "status": "CANDIDATE_LENS_PAIR"
                if (corr is not None and corr >= 0.85) else "QUASAR_PAIR",
            })
    pairs.sort(key=lambda r: (r["status"] != "CANDIDATE_LENS_PAIR",
                              -(r["spectral_correlation"]
                                if r["spectral_correlation"] != "" else -1)))
    _write_csv(output_dir / "lens_pairs.csv", pairs)

    flagged = [p for p in pairs if p["status"] == "CANDIDATE_LENS_PAIR"]
    print("\nQuasar-pair lens search (0.1-4\", |dv| < 1000 km/s, r >= 0.85):")
    if not pairs:
        print("  no close quasar pairs found in this data")
    for p in pairs[:20]:
        corr_txt = (f"{p['spectral_correlation']:.3f}"
                    if p["spectral_correlation"] != "" else "n/a")
        print(f"  {p['status']}: sep={p['separation_arcsec']:.2f}\"  "
              f"z={p['z_1']:.4f}/{p['z_2']:.4f}  dv={p['delta_v_km_s']:.0f} km/s  "
              f"spec-corr={corr_txt}")
    for n, p in enumerate(flagged[:5], 1):
        ea = next(e for e in entries if e["obj_id"] == p["obj_id_1"])
        eb = next(e for e in entries if e["obj_id"] == p["obj_id_2"])
        make_lens_pair_plot(ea, eb, p, output_dir / f"07_lens_pair_{n}.png")
    if flagged:
        print("\nCURIOS SCIENCE RESULT: candidate strongly lensed quasar pair - "
              "the two spectra are consistent with two images of the same source. "
              "See 07_lens_pair_*.png for the image-to-image spectral comparison, "
              "and check the VIS imaging for the deflector galaxy between the images.")
    print(f"\nResults written to {output_dir / 'lens_pairs.csv'} "
          "and lens_pair_objects.csv")
    return 0


def _gaussian_linear(x, intercept, slope, amplitude, sigma, center):
    return intercept + slope * (x - center) + amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)



def fit_hbeta_oiii_complex(spec: Spectrum, z: float, dl_cm: float,
                           resolving_power: float) -> list[dict]:
    """Jointly fit H-beta and the [O III] doublet to avoid cross-contamination.

    The [O III] 5007/4959 amplitude ratio is fixed to 2.98 and the doublet
    shares one velocity width. H-beta has an independent, broader Gaussian.
    """
    rest = {"Hβ": 4861.33, "[O III] 4959": 4958.91, "[O III] 5007": 5006.84}
    centers = {name: value * (1.0 + z) for name, value in rest.items()}
    xlo, xhi = 4750.0 * (1.0 + z), 5080.0 * (1.0 + z)
    use = ((spec.wavelength >= xlo) & (spec.wavelength <= xhi)
           & _valid_with_uncertainty(spec))
    if use.sum() < 15:
        return []
    x, y, e = spec.wavelength[use], spec.flux[use], spec.error[use]
    order = np.argsort(x)
    x, y, e = x[order], y[order], e[order]
    dx = float(np.nanmedian(np.diff(x)))
    c_hb, c_4959, c_5007 = centers["Hβ"], centers["[O III] 4959"], centers["[O III] 5007"]
    sigma_inst = c_hb / resolving_power / 2.35482
    sigma_min = max(sigma_inst * 0.8, dx * 0.35, 1e-4)
    sigma_hb_max = c_hb * 0.02
    sigma_oiii_max = c_5007 * 0.006
    edge = max(3, int(0.12 * len(x)))
    cont0 = float(np.nanmedian(np.r_[y[:edge], y[-edge:]]))
    amp0 = max(float(np.nanmax(y) - cont0), float(np.nanmedian(e)))

    def model(xx, intercept, slope, amp_hb, sig_hb, amp_4959, sig_oiii):
        base = intercept + slope * (xx - c_hb)
        hb = amp_hb * np.exp(-0.5 * ((xx - c_hb) / sig_hb) ** 2)
        o3a = amp_4959 * np.exp(-0.5 * ((xx - c_4959) / sig_oiii) ** 2)
        o3b = (2.98 * amp_4959) * np.exp(-0.5 * ((xx - c_5007) / sig_oiii) ** 2)
        return base + hb + o3a + o3b

    try:
        start_variants = [
            [cont0, 0.0, amp0 * 0.7, max(c_hb * 2500.0 / C_KMS / 2.35482, sigma_inst),
             amp0 * 0.08, max(sigma_inst, dx)],
            [cont0, 0.0, amp0 * 0.5, sigma_inst * 2.0, amp0 * 0.15, sigma_inst * 1.3],
        ]
        best = None
        for p0 in start_variants:
            try:
                popt, pcov = curve_fit(
                    model, x, y, sigma=e, absolute_sigma=True,
                    p0=p0,
                    bounds=([-np.inf, -np.inf, 0.0, sigma_min, 0.0, sigma_min],
                            [np.inf, np.inf, np.inf, sigma_hb_max, np.inf, sigma_oiii_max]),
                    maxfev=30_000,
                )
            except (RuntimeError, ValueError, FloatingPointError):
                continue
            chi2 = float(np.sum(((model(x, *popt) - y) / e) ** 2))
            if best is None or chi2 < best[0]:
                best = (chi2, popt, pcov)
        if best is None:
            return []
        chi2_fit, popt, pcov = best
        lin = np.polyfit(x - c_hb, y, 1)
        chi2_lin = float(np.sum(((np.polyval(lin, x - c_hb) - y) / e) ** 2))
        if not np.isfinite(chi2_fit) or chi2_fit >= chi2_lin:
            return []
    except (RuntimeError, ValueError, FloatingPointError):
        return []
    if not np.all(np.isfinite(popt)):
        return []

    intercept, slope, amp_hb, sig_hb, amp_4959, sig_oiii = [float(v) for v in popt]
    cov_ok = pcov.shape == (6, 6) and np.all(np.isfinite(pcov))
    sqrt2pi = math.sqrt(2.0 * math.pi)

    def integrated_flux(amp, sigma, amp_index, sigma_index, scale=1.0):
        line_flux = scale * amp * sigma * sqrt2pi
        if not cov_ok:
            return line_flux, np.nan
        va = max(float(pcov[amp_index, amp_index]), 0.0)
        vs = max(float(pcov[sigma_index, sigma_index]), 0.0)
        cov_as = float(pcov[amp_index, sigma_index])
        var = (scale * sqrt2pi * sigma) ** 2 * va
        var += (scale * sqrt2pi * amp) ** 2 * vs
        var += 2.0 * (scale * sqrt2pi) ** 2 * amp * sigma * cov_as
        return line_flux, math.sqrt(max(var, 0.0))

    outputs = []
    for label, rest_wave, center, amp, sigma, amp_index, sigma_index, scale, note in [
        ("Hβ", rest["Hβ"], c_hb, amp_hb, sig_hb, 2, 3, 1.0, "Joint Hβ+[O III] fit"),
        ("[O III] 4959", rest["[O III] 4959"], c_4959, amp_4959, sig_oiii, 4, 5, 1.0,
         "Joint fit; [O III] 5007/4959 amplitude ratio fixed at 2.98"),
        ("[O III] 5007", rest["[O III] 5007"], c_5007, amp_4959, sig_oiii, 4, 5, 2.98,
         "Joint fit; [O III] 5007/4959 amplitude ratio fixed at 2.98"),
    ]:
        line_flux, line_flux_err = integrated_flux(amp, sigma, amp_index, sigma_index, scale)
        fwhm_obs = 2.35482 * sigma
        fwhm_inst = center / resolving_power
        fwhm_intrinsic = math.sqrt(max(fwhm_obs**2 - fwhm_inst**2, 0.0))
        cont_at_line = intercept + slope * (center - c_hb)
        ew_rest = line_flux / cont_at_line / (1.0 + z) if cont_at_line > 0 else np.nan
        line_lum = 4.0 * math.pi * dl_cm**2 * line_flux
        line_lum_err = 4.0 * math.pi * dl_cm**2 * line_flux_err if np.isfinite(line_flux_err) else np.nan
        outputs.append({
            "source": spec.label, "line": label, "rest_wavelength_A": rest_wave,
            "observed_wavelength_A": center, "redshift": z,
            "line_flux_erg_s_cm2": line_flux, "line_flux_error_erg_s_cm2": line_flux_err,
            "line_luminosity_erg_s": line_lum, "line_luminosity_error_erg_s": line_lum_err,
            "fwhm_observed_A": fwhm_obs, "fwhm_instrument_A": fwhm_inst,
            "fwhm_intrinsic_km_s": C_KMS * fwhm_intrinsic / center,
            "equivalent_width_rest_A": ew_rest, "continuum_flux_density": cont_at_line,
            "peak_amplitude_snr_approx": amp / float(np.nanmedian(e)) if np.nanmedian(e) > 0 else np.nan,
            "notes": note,
        })
    return outputs

def fit_emission_lines(specs: list[Spectrum], z: float, dl_cm: float,
                       resolving_power: float = 600.0,
                       fit_window_kms: float = 11_000.0) -> list[dict]:
    measurements: list[dict] = []
    for spec in specs:
        measurements.extend(fit_hbeta_oiii_complex(spec, z, dl_cm, resolving_power))
        for label, rest_wave, note in LINE_LIST:
            if label in {"Hβ", "[O III] 4959", "[O III] 5007"}:
                continue
            center = rest_wave * (1.0 + z)
            half_width = center * fit_window_kms / C_KMS
            in_window = np.abs(spec.wavelength - center) <= half_width
            use = in_window & _valid_with_uncertainty(spec)
            if use.sum() < 8:
                continue

            x = spec.wavelength[use]
            y = spec.flux[use]
            e = spec.error[use]
            order = np.argsort(x)
            x, y, e = x[order], y[order], e[order]

            # Estimate local baseline from window edges.
            edge = max(2, int(0.15 * len(x)))
            edge_y = np.r_[y[:edge], y[-edge:]]
            cont0 = float(np.nanmedian(edge_y))
            amp0 = max(float(np.nanmax(y) - cont0), float(np.nanmedian(e)))
            dx = float(np.nanmedian(np.diff(x))) if len(x) > 1 else center / resolving_power

            # Use the supplied resolving power for the LSF correction. The product
            # header has an LSF_SIG keyword, but its unit is not stated in the
            # public product card, so do not silently assume it is Angstrom.
            sigma_inst = center / resolving_power / 2.35482
            sigma0 = max(center * 2500.0 / C_KMS / 2.35482, sigma_inst * 1.2, dx)
            sigma_min = max(sigma_inst * 0.8, dx * 0.35, 1e-4)
            sigma_max = center * 0.02
            if sigma_min >= sigma_max:
                continue

            def model(xx, intercept, slope, amplitude, sigma):
                return _gaussian_linear(xx, intercept, slope, amplitude, sigma, center)

            best = None
            for sigma_start in (min(sigma0, sigma_max * 0.8), min(sigma_inst * 2.0, sigma_max * 0.8)):
                try:
                    popt, pcov = curve_fit(
                        model, x, y,
                        p0=[cont0, 0.0, amp0, sigma_start],
                        sigma=e,
                        absolute_sigma=True,
                        bounds=([-np.inf, -np.inf, 0.0, sigma_min],
                                [np.inf, np.inf, np.inf, sigma_max]),
                        maxfev=20_000,
                    )
                except (RuntimeError, ValueError, FloatingPointError):
                    continue
                chi2 = float(np.sum(((model(x, *popt) - y) / e) ** 2))
                if best is None or chi2 < best[0]:
                    best = (chi2, popt, pcov)
            if best is None:
                continue
            chi2_fit, popt, pcov = best
            lin = np.polyfit(x - center, y, 1)
            chi2_lin = float(np.sum(((np.polyval(lin, x - center) - y) / e) ** 2))
            if not np.isfinite(chi2_fit) or chi2_fit >= chi2_lin:
                continue

            intercept, slope, amplitude, sigma = [float(v) for v in popt]
            if not np.all(np.isfinite(popt)) or amplitude <= 0 or sigma <= 0:
                continue
            cov_ok = pcov.shape == (4, 4) and np.all(np.isfinite(pcov))
            amp_err = math.sqrt(max(float(pcov[2, 2]), 0.0)) if cov_ok else np.nan
            sigma_err = math.sqrt(max(float(pcov[3, 3]), 0.0)) if cov_ok else np.nan

            line_flux = amplitude * sigma * math.sqrt(2.0 * math.pi)
            if cov_ok:
                var_line = (math.sqrt(2.0 * math.pi) * sigma * amp_err) ** 2
                var_line += (math.sqrt(2.0 * math.pi) * amplitude * sigma_err) ** 2
                var_line += 2.0 * (2.0 * math.pi) * amplitude * sigma * float(pcov[2, 3])
                line_flux_err = math.sqrt(max(var_line, 0.0))
            else:
                line_flux_err = np.nan

            fwhm_obs = 2.35482 * sigma
            fwhm_inst = 2.35482 * sigma_inst
            fwhm_intrinsic = math.sqrt(max(fwhm_obs**2 - fwhm_inst**2, 0.0))
            fwhm_kms = C_KMS * fwhm_intrinsic / center
            cont_at_line = intercept
            ew_rest = line_flux / cont_at_line / (1.0 + z) if cont_at_line > 0 else np.nan
            line_lum = 4.0 * math.pi * dl_cm**2 * line_flux
            line_lum_err = 4.0 * math.pi * dl_cm**2 * line_flux_err if np.isfinite(line_flux_err) else np.nan
            snr_peak = amplitude / float(np.nanmedian(e)) if np.nanmedian(e) > 0 else np.nan

            measurements.append({
                "source": spec.label,
                "line": label,
                "rest_wavelength_A": rest_wave,
                "observed_wavelength_A": center,
                "redshift": z,
                "line_flux_erg_s_cm2": line_flux,
                "line_flux_error_erg_s_cm2": line_flux_err,
                "line_luminosity_erg_s": line_lum,
                "line_luminosity_error_erg_s": line_lum_err,
                "fwhm_observed_A": fwhm_obs,
                "fwhm_instrument_A": fwhm_inst,
                "fwhm_intrinsic_km_s": fwhm_kms,
                "equivalent_width_rest_A": ew_rest,
                "continuum_flux_density": cont_at_line,
                "peak_amplitude_snr_approx": snr_peak,
                "notes": note,
            })
    return measurements


def print_line_redshift_consistency(specs: list[Spectrum], z: float,
                                    resolving_power: float = 600.0,
                                    window_kms: float = 2500.0,
                                    flag_kms: float = 2000.0) -> list[dict]:
    """Independent per-line redshift check that does not reuse the fitted center.

    For each strong emission line, the flux-weighted centroid of the local
    excess above a median-filter continuum inside a +-window_kms/2 velocity
    window gives an implied redshift. A template alias or a misidentified line
    shows up as a large offset between the implied line redshift and the fitted
    redshift. Returns rows so the caller can persist them.
    """
    rows: list[dict] = []
    for spec in specs:
        good = _valid_with_uncertainty(spec)
        x = spec.wavelength
        y = spec.flux
        if good.sum() < 20:
            continue
        cont = median_filter(np.where(good, y, np.nan), size=51, mode="nearest")
        cont = np.where(np.isfinite(cont), cont, np.nanmedian(cont))
        excess = np.where(good, y - cont, np.nan)
        for label, rest_wave, _note in LINE_LIST:
            center = rest_wave * (1.0 + z)
            half = center * window_kms / C_KMS / 2.0
            in_win = good & (np.abs(x - center) <= half)
            if in_win.sum() < 5:
                continue
            w = x[in_win]
            e_ex = excess[in_win]
            finite = np.isfinite(e_ex) & (e_ex > 0)
            if finite.sum() < 3:
                continue
            w = w[finite]
            e_ex = e_ex[finite]
            centroid = float(np.sum(w * e_ex) / np.sum(e_ex))
            if not np.isfinite(centroid) or centroid <= 0:
                continue
            z_line = centroid / rest_wave - 1.0
            dv = C_KMS * (z_line - z) / (1.0 + z)
            noise = float(np.nanmedian(spec.error[in_win][np.isfinite(spec.error[in_win])])) \
                if np.any(np.isfinite(spec.error[in_win])) else np.nan
            snr = float(np.nanmax(e_ex)) / noise if (np.isfinite(noise) and noise > 0) else np.nan
            rows.append({
                "source": spec.label, "line": label, "rest_wavelength_A": rest_wave,
                "centroid_observed_A": centroid, "implied_redshift": z_line,
                "delta_v_km_s": dv, "peak_excess_snr": snr,
                "flag": "INCONSISTENT" if abs(dv) > flag_kms else "ok",
            })
    if rows:
        print("\nLine-based redshift consistency (independent centroids vs fitted z):")
        n_flagged = 0
        for r in rows:
            mark = "  <-- INCONSISTENT" if r["flag"] == "INCONSISTENT" else ""
            snr_txt = f"{r['peak_excess_snr']:.1f}" if np.isfinite(r["peak_excess_snr"]) else "--"
            print(f"  {r['source']} | {r['line']:<18s} "
                  f"z_line={r['implied_redshift']:.4f}  dv={r['delta_v_km_s']:+8.0f} km/s  "
                  f"peak S/N={snr_txt}{mark}")
            if r["flag"] == "INCONSISTENT":
                n_flagged += 1
        if n_flagged:
            print(f"  {n_flagged} line(s) deviate by more than {flag_kms:.0f} km/s from the "
                  f"fitted redshift; a mismatched strong line can mean a template alias or a "
                  f"misidentified feature - re-check the redshift before quoting it.")
        else:
            print(f"  all detected lines agree with the fitted z to within {flag_kms:.0f} km/s; "
                  f"independent support for the redshift.")
    return rows


# ---------------------------------------------------------------------------
# Derived physical properties
# ---------------------------------------------------------------------------

# Single-epoch virial black-hole mass estimators. Each entry maps the line name
# used in emission_line_measurements.csv to (intercept, FWHM power, luminosity
# term kind, luminosity power).
SMBH_SCALINGS = {
    "Mg II": {
        "reference": "Vestergaard & Osmer 2009 (apj 699, 800)",
        "intercept": 6.86,
        "fwhm_power": 2.0,
        "lum_key": "lamlam3000",
        "lum_power": 0.5,
    },
    "Hβ": {
        "reference": "Vestergaard & Peterson 2006 (apj 641, 689)",
        "intercept": 6.91,
        "fwhm_power": 2.0,
        "lum_key": "lamlam5100",
        "lum_power": 0.5,
    },
    "Hα": {
        "reference": "Greene & Ho 2005 (apj 630, 122)",
        "intercept": 6.57,
        "fwhm_power": 2.0,
        "lum_key": "l_halpha",
        "lum_power": 0.7,
    },
}

# Bolometric corrections from Richards et al. 2006 / Shen et al. 2011.
BOLOMETRIC_CORRECTIONS = {
    "lamlam1350": 9.8,
    "lamlam3000": 5.15,
    "lamlam5100": 3.81,
    "l_halpha": 130.0,
}

# Approximate SMC reddening curve, k(lambda) = E(lambda - V) / E(B - V),
# interpolated between tabulated anchors (Gordon et al. 2003-style SMC curve:
# steep far-UV rise, no 2175 A bump, R_V ~ 2.74). Qualitative use only.
_SMC_ANCHORS = np.array([
    [1000.0, 9.5], [1100.0, 8.6], [1250.0, 7.2], [1400.0, 6.1],
    [1550.0, 5.4], [1700.0, 4.9], [1800.0, 4.6], [2000.0, 4.2],
    [2175.0, 3.9], [2400.0, 3.5], [2700.0, 3.0], [3000.0, 2.5],
    [3300.0, 2.0], [3650.0, 1.6], [4000.0, 1.25], [4400.0, 1.0],
    [5000.0, 0.35], [5470.0, 0.0], [6000.0, -0.3], [7000.0, -0.6],
    [8000.0, -0.8], [9000.0, -0.95], [11000.0, -1.2], [14000.0, -1.45],
    [18000.0, -1.7], [22000.0, -1.9], [30000.0, -2.1], [50000.0, -2.3],
    [100000.0, -2.4],
])

_INTEGRATION_CONST = -1.5  # assumed intrinsic f_lambda slope for E(B-V) estimate


def _smc_k(wavelength_a: float | np.ndarray) -> float | np.ndarray:
    return np.interp(wavelength_a, _SMC_ANCHORS[:, 0], _SMC_ANCHORS[:, 1])


def _continuum_powerlaw(specs: list[Spectrum], z: float) -> dict:
    """Fit f_lambda ∝ lambda^beta over line-free rest-frame windows."""
    broad_mask_km_s = 12_000.0
    narrow_mask_km_s = 4_000.0
    all_x, all_y = [], []
    for spec in specs:
        use = spec.good & (spec.flux > 0)
        lam_obs = spec.wavelength[use]
        lam_rest = lam_obs / (1.0 + z)
        keep = np.ones(lam_obs.size, dtype=bool)
        for _, rest, kind in LINE_LIST:
            km_s = narrow_mask_km_s if kind in {"forbidden", "NIR"} else broad_mask_km_s
            center = rest * (1.0 + z)
            half = center * km_s / C_KMS
            keep &= ~((lam_obs >= center - half) & (lam_obs <= center + half))
        if not keep.any():
            continue
        rest_sel = lam_rest[keep]
        in_range = (rest_sel >= 1250.0) & (rest_sel <= 8500.0)
        if not in_range.any():
            continue
        all_x.append(np.log10(lam_obs[keep][in_range]))
        all_y.append(np.log10(spec.flux[use][keep][in_range]))
    if not all_x:
        return {"ok": False, "reason": "no usable line-free bins in rest 1250-8500 A"}
    x = np.concatenate(all_x)
    y = np.concatenate(all_y)
    if x.size < 20:
        return {"ok": False, "reason": f"only {x.size} line-free bins; continuum fit unreliable"}
    for _ in range(2):
        slope, intercept = np.polyfit(x, y, 1)
        resid = y - (slope * x + intercept)
        sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        keep2 = np.abs(resid) < max(3.0 * sigma, 0.05)
        if keep2.all() or keep2.sum() < 20:
            break
        x, y = x[keep2], y[keep2]
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "ok": True,
        "beta_f_lambda": float(slope),
        "alpha_f_nu": float(-slope - 2.0),
        "log_a_f_lambda": float(intercept),
        "n_bins": int(x.size),
        "rest_range_a": [float(10 ** (np.min(x) - np.log10(1.0 + z))),
                         float(10 ** (np.max(x) - np.log10(1.0 + z)))],
    }


def _lambda_l_lambda(cont: dict, z: float, dl_cm: float, lam0: float) -> tuple[float, bool]:
    if not cont.get("ok"):
        return float("nan"), True
    lam_obs = lam0 * (1.0 + z)
    log_f = cont["log_a_f_lambda"] + cont["beta_f_lambda"] * np.log10(lam_obs)
    f_lambda = 10.0 ** log_f
    l_lambda = 4.0 * math.pi * dl_cm ** 2 * f_lambda / (1.0 + z)
    extrapolated = not (cont["rest_range_a"][0] * (1.0 + z) <= lam_obs <= cont["rest_range_a"][1] * (1.0 + z))
    return float(lam0 * l_lambda), bool(extrapolated)


def detect_absorption_troughs(spec: Spectrum, z: float,
                              depth_threshold: float = 0.9,
                              min_width_ai_km_s: float = 1000.0,
                              min_width_bi_km_s: float = 2000.0,
                              bi_start_v_km_s: float = -2000.0) -> list[dict]:
    """Find contiguous blueshifted absorption troughs below a normalized depth.

    Normalized flux = flux / smooth baseline. Returns one row per detected
    trough per line, with a Weymann-style balnicity-like index (BI rules:
    width >= 2000 km/s, trough starting more than 2000 km/s blueward of the
    line center) and a looser AI-like index (any >= 1000 km/s deep run).
    """
    # Two-pass baseline: a percentile upper envelope first, then a median
    # filter recomputed with emission-line points masked out, so strong
    # emission lines do not inflate the continuum between lines.
    filled = np.interp(spec.wavelength, spec.wavelength[spec.good],
                       spec.flux[spec.good]) if spec.good.sum() > 1 else spec.flux.copy()
    psize = min(len(filled), max(201, int(len(filled) * 0.18) | 1))
    baseline0 = percentile_filter(filled, percentile=85, size=psize, mode="nearest")
    with np.errstate(divide="ignore", invalid="ignore"):
        norm0 = np.where(baseline0 > 0, filled / baseline0, 1.0)
    em_mask = spec.good & (norm0 > 1.05)
    refilled = filled.copy()
    if em_mask.sum() > 0 and em_mask.sum() < em_mask.size - 2:
        refilled[em_mask] = np.interp(spec.wavelength[em_mask],
                                      spec.wavelength[~em_mask], filled[~em_mask])
    baseline = median_filter(refilled, size=psize, mode="nearest")
    good = spec.good & np.isfinite(baseline) & (baseline > 0)
    if good.sum() < 20:
        return []
    results = []
    for name, rest, kind in LINE_LIST:
        if kind in {"forbidden", "NIR"}:
            continue
        center = rest * (1.0 + z)
        lo, hi = np.nanmin(spec.wavelength), np.nanmax(spec.wavelength)
        if center < lo or center > hi:
            continue
        lam = spec.wavelength[good]
        norm = spec.flux[good] / baseline[good]
        v = C_KMS * np.log(lam / center)  # negative = blueshifted
        in_trough_window = (v > -30_000.0) & (v < -100.0)
        order = np.argsort(v)
        v = v[order]
        norm = norm[order]
        in_trough_window = in_trough_window[order]
        if in_trough_window.sum() < 5:
            continue
        deep = (norm < depth_threshold) & in_trough_window
        idx = np.flatnonzero(deep)
        if idx.size == 0:
            continue
        segments = np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
        for seg in segments:
            if seg.size < 3:
                continue
            v_seg = v[seg]
            n_seg = norm[seg]
            dv = np.abs(np.median(np.diff(v[seg[0]:seg[-1] + 1]))) if seg.size > 1 else 0.0
            width = float(v_seg[-1] - v_seg[0]) if v_seg[-1] > v_seg[0] else float(seg.size * dv)
            if width < min_width_ai_km_s:
                continue
            excess = np.clip(depth_threshold - n_seg, 0.0, None)
            ai_index = float(np.trapezoid(excess, v_seg)) if seg.size > 1 else 0.0
            bal_qualifies = width >= min_width_bi_km_s and v_seg[0] <= bi_start_v_km_s
            bi_index = ai_index if bal_qualifies else 0.0
            results.append({
                "source": spec.label,
                "line": name,
                "rest_wavelength_A": rest,
                "trough_obs_start_A": float(center * math.exp(v_seg[0] / C_KMS)),
                "trough_obs_end_A": float(center * math.exp(v_seg[-1] / C_KMS)),
                "trough_v_start_km_s": float(v_seg[0]),
                "trough_v_end_km_s": float(v_seg[-1]),
                "width_km_s": width,
                "min_normalized_flux": float(np.min(n_seg)),
                "mean_depth": float(np.mean(excess)),
                "ai_like_index_km_s": ai_index,
                "bi_like_index_km_s": bi_index,
                "bal_candidate": bool(bal_qualifies),
            })
    # The same trough is found relative to several lines; keep the association
    # whose line center is closest redward of the trough (smallest |v_end|).
    deduped = []
    for trough in sorted(results, key=lambda t: t["trough_obs_start_A"]):
        overlap = None
        for kept in deduped:
            if (trough["source"] == kept["source"]
                    and trough["trough_obs_start_A"] <= kept["trough_obs_end_A"]
                    and trough["trough_obs_end_A"] >= kept["trough_obs_start_A"]):
                overlap = kept
                break
        if overlap is None:
            deduped.append(trough)
        elif abs(trough["trough_v_end_km_s"]) < abs(overlap["trough_v_end_km_s"]):
            deduped[deduped.index(overlap)] = trough
    return deduped


def _peak_velocity_offsets(peaks_by_spec: list[list[dict]], z: float) -> list[dict]:
    offsets = []
    for peaks in peaks_by_spec:
        for peak in peaks:
            lam_obs = peak["wavelength_obs_A"]
            best_name, best_rest, best_v = None, None, None
            for name, rest, _ in LINE_LIST:
                center = rest * (1.0 + z)
                v = C_KMS * math.log(lam_obs / center)
                if abs(v) > 15_000.0:
                    continue
                if best_v is None or abs(v) < abs(best_v):
                    best_name, best_rest, best_v = name, rest, v
            if best_v is None:
                continue
            offsets.append({
                "source": peak["source"],
                "line": best_name,
                "peak_wavelength_obs_A": lam_obs,
                "velocity_offset_km_s": float(best_v),
                "residual_snr": peak["residual_snr"],
            })
    return offsets


def derive_physical_properties(specs: list[Spectrum], z: float,
                               line_measurements: list[dict],
                               peaks_by_spec: list[list[dict]],
                               resolving_power: float = 600.0) -> tuple[list[dict], dict]:
    """Derive black-hole mass, bolometric luminosity, Eddington ratio,
    continuum slope, reddening estimate, BAL/absorption diagnostics, and
    emission-peak velocity offsets."""
    dl_cm = float(Planck18.luminosity_distance(z).to("cm").value)
    cont = _continuum_powerlaw(specs, z)
    lamlam = {}
    for lam0 in (1350.0, 3000.0, 5100.0):
        value, extrapolated = _lambda_l_lambda(cont, z, dl_cm, lam0)
        lamlam[f"lamlam{int(lam0)}"] = value
        lamlam[f"lamlam{int(lam0)}_extrapolated"] = extrapolated

    # E(B-V): match observed slope to an SMC-reddened intrinsic slope -1.5.
    ebv = float("nan")
    if cont.get("ok"):
        lam_obs_range = np.array(cont["rest_range_a"]) * (1.0 + z)
        grid = np.linspace(0.0, 0.5, 101)
        lam_grid = np.linspace(lam_obs_range[0], lam_obs_range[1], 200)
        best_e, best_diff = 0.0, np.inf
        for e_val in grid:
            model = (lam_grid ** _INTEGRATION_CONST
                     * 10.0 ** (-0.4 * e_val * _smc_k(lam_grid)))
            slope_model = np.polyfit(np.log10(lam_grid), np.log10(model), 1)[0]
            diff = abs(slope_model - cont["beta_f_lambda"])
            if diff < best_diff:
                best_diff, best_e = diff, e_val
        ebv = float(best_e)

    # Virial black-hole masses.
    l_halpha = float("nan")
    for row in line_measurements:
        if row["line"] == "Hα" and np.isfinite(row.get("line_luminosity_erg_s", np.nan)):
            l_halpha = row["line_luminosity_erg_s"]
            break
    m_bh = {}
    for row in line_measurements:
        name = row["line"]
        if name not in SMBH_SCALINGS:
            continue
        fwhm = row.get("fwhm_intrinsic_km_s", np.nan)
        if not np.isfinite(fwhm) or fwhm < 1000.0:
            continue
        scaling = SMBH_SCALINGS[name]
        if scaling["lum_key"] == "l_halpha":
            lum = l_halpha
        else:
            lum = lamlam[scaling["lum_key"]]
        if not np.isfinite(lum) or lum <= 0:
            continue
        log_m = (scaling["intercept"]
                 + scaling["fwhm_power"] * math.log10(fwhm / 1000.0)
                 + scaling["lum_power"] * math.log10(lum / 1e44 if scaling["lum_key"] != "l_halpha" else lum / 1e42))
        m_bh[name] = {
            "log10_M_solar": log_m,
            "fwhm_km_s": float(fwhm),
            "reference": scaling["reference"],
        }
    preferred = ["Hβ", "Mg II", "Hα"]
    adopted = None
    for name in preferred:
        if name in m_bh:
            adopted = name
            break
    log_m_adopted = m_bh[adopted]["log10_M_solar"] if adopted else float("nan")
    m_solar = 10.0 ** log_m_adopted if adopted else float("nan")

    # Bolometric luminosity and Eddington ratio.
    l_bol_candidates = {}
    for key, corr in BOLOMETRIC_CORRECTIONS.items():
        if key == "l_halpha":
            base = l_halpha
        else:
            base = lamlam[key]
        if np.isfinite(base) and base > 0:
            l_bol_candidates[key] = corr * base
    l_bol = float("nan")
    l_bol_source = None
    if m_solar == m_solar and np.isfinite(lamlam["lamlam5100"]) and "lamlam5100" in l_bol_candidates:
        l_bol, l_bol_source = l_bol_candidates["lamlam5100"], "3.81 x lambdaLlambda(5100)"
    elif "lamlam3000" in l_bol_candidates:
        l_bol, l_bol_source = l_bol_candidates["lamlam3000"], "5.15 x lambdaLlambda(3000)"
    elif "lamlam1350" in l_bol_candidates:
        l_bol, l_bol_source = l_bol_candidates["lamlam1350"], "9.8 x lambdaLlambda(1350)"
    elif "l_halpha" in l_bol_candidates:
        l_bol, l_bol_source = l_bol_candidates["l_halpha"], "~130 x L(Halpha)"
    l_edd = 1.26e38 * m_solar if m_solar == m_solar else float("nan")
    edd_ratio = l_bol / l_edd if np.isfinite(l_bol) and np.isfinite(l_edd) and l_edd > 0 else float("nan")

    # Absorption troughs and BAL candidacy.
    troughs = []
    for spec in specs:
        try:
            troughs.extend(detect_absorption_troughs(spec, z))
        except Exception:
            continue
    bal_troughs = [t for t in troughs if t["bal_candidate"]]

    # Emission-peak velocity offsets (outflow / blueshift indication). Peaks
    # that fall inside a detected trough are recovery artifacts, not emission.
    offsets = _peak_velocity_offsets(peaks_by_spec, z)

    def _inside_trough(off, margin_km_s: float = 1500.0):
        lam = off["peak_wavelength_obs_A"]
        for t in troughs:
            v = C_KMS * math.log(lam / (t["rest_wavelength_A"] * (1.0 + z)))
            if (t["source"] == off["source"]
                    and t["trough_v_start_km_s"] - margin_km_s <= v
                    <= t["trough_v_end_km_s"] + margin_km_s):
                return True
        return False

    offsets = [o for o in offsets if not _inside_trough(o)]
    blueshifted = [o for o in offsets if o["velocity_offset_km_s"] < -700.0 and o["residual_snr"] >= 5.0]

    flags = []
    if adopted:
        if edd_ratio < 0.1:
            flags.append("sub-Eddington accretion (Edd ratio < 0.1)")
        elif edd_ratio > 1.0:
            flags.append("super-Eddington or overestimated luminosity (Edd ratio > 1)")
    if bal_troughs:
        widest = max(bal_troughs, key=lambda t: t["width_km_s"])
        flags.append(f"BAL-like trough on {widest['line']}: width {widest['width_km_s']:.0f} km/s, "
                     f"BI-like index {widest['bi_like_index_km_s']:.0f} km/s")
    elif troughs:
        narrow = max(troughs, key=lambda t: t["width_km_s"])
        flags.append(f"narrow/associated absorption on {narrow['line']} (below BAL criteria)")
    if blueshifted:
        fastest = min(blueshifted, key=lambda o: o["velocity_offset_km_s"])
        flags.append(f"blueshifted emission peak: {fastest['line']} at "
                     f"{fastest['velocity_offset_km_s']:.0f} km/s (possible wind/outflow)")
    if cont.get("ok"):
        if cont["alpha_f_nu"] > -0.2:
            flags.append("red continuum slope: possible dust reddening or host contamination")
        elif cont["alpha_f_nu"] < -1.0:
            flags.append("very blue continuum slope: unusually blue, check calibration")

    rows = []

    def add(quantity, value, unit, method, notes=""):
        rows.append({
            "quantity": quantity, "value": value, "unit": unit,
            "method_or_reference": method, "notes": notes,
        })

    add("redshift", z, "", "user-supplied (--z)")
    add("luminosity_distance", float(Planck18.luminosity_distance(z).to("Gpc").value), "Gpc", "Planck18")
    add("lookback_time", float(Planck18.lookback_time(z).to("Gyr").value), "Gyr", "Planck18")
    if cont.get("ok"):
        add("continuum_slope_beta_f_lambda", cont["beta_f_lambda"], "",
            "power-law fit to line-free bins", f"{cont['n_bins']} bins; f_lambda ∝ lambda^beta")
        add("continuum_slope_alpha_f_nu", cont["alpha_f_nu"], "",
            "alpha = -beta - 2", "composite quasar: beta_f_lambda ~ -1.56 (alpha_f_nu ~ -0.44)")
    else:
        add("continuum_slope", "", "", "", cont.get("reason", "fit failed"))
    for key in ("lamlam1350", "lamlam3000", "lamlam5100"):
        note = "extrapolated from power law" if lamlam.get(key + "_extrapolated") else ""
        add(f"lambda_L_lambda_{key}", lamlam[key], "erg/s", "power-law continuum × 4 pi D_L^2", note)
    add("E_B_V_estimate", ebv, "mag", "observed slope vs SMC-reddened intrinsic beta=-1.5",
        "rough, assumes SMC curve; degenerate with host contamination")
    for name, entry in m_bh.items():
        add("log10_M_BH", entry["log10_M_solar"], "M_sun",
            f"single-epoch virial, {entry['reference']}",
            f"via {name}, FWHM={entry['fwhm_km_s']:.0f} km/s")
    if adopted:
        add("M_BH_adopted", m_solar, "M_sun", f"adopted estimator: {adopted}")
        add("L_Edd", l_edd, "erg/s", "1.26e38 (M/M_sun) erg/s")
    if l_bol_source:
        add("L_bol", l_bol, "erg/s", l_bol_source)
        add("Eddington_ratio", edd_ratio, "", "L_bol / L_Edd")
    if bal_troughs:
        widest = max(bal_troughs, key=lambda t: t["width_km_s"])
        add("BAL_trough_width", widest["width_km_s"], "km/s", f"trough on {widest['line']}")
        add("BI_like_index", widest["bi_like_index_km_s"], "km/s",
            "Weymann-style: depth-weighted area with BI width/velocity rules")
        add("min_normalized_flux_BAL", widest["min_normalized_flux"], "",
            "flux / smooth continuum baseline")
    elif troughs:
        narrow = max(troughs, key=lambda t: t["width_km_s"])
        add("absorption_trough_width", narrow["width_km_s"], "km/s",
            f"trough on {narrow['line']} (not BAL by width/velocity rules)")
    for offset in sorted(offsets, key=lambda o: -abs(o["velocity_offset_km_s"]))[:8]:
        add("peak_velocity_offset", offset["velocity_offset_km_s"], "km/s",
            f"candidate peak matched to {offset['line']}",
            f"peak S/N={offset['residual_snr']:.1f}")
    for flag in flags:
        add("flag", flag, "", "derived classification", "")

    context = {
        "z": z,
        "dl_cm": dl_cm,
        "continuum": cont,
        "lamlam": lamlam,
        "ebv": ebv,
        "troughs": troughs,
        "bal_troughs": bal_troughs,
        "peak_offsets": offsets,
        "m_bh_by_estimator": m_bh,
        "m_bh_adopted_estimator": adopted,
        "log_m_bh": log_m_adopted,
        "m_bh_solar": m_solar,
        "l_bol": l_bol,
        "l_bol_source": l_bol_source,
        "l_edd": l_edd,
        "edd_ratio": edd_ratio,
        "flags": flags,
    }
    return rows, context


def make_derived_diagnostics_plot(specs: list[Spectrum], context: dict,
                                  output_dir: Path) -> None:
    z = context["z"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    for spec in specs:
        good = spec.good & (spec.flux > 0)
        lam_rest = spec.wavelength[good] / (1.0 + z)
        ax1.loglog(lam_rest, spec.flux[good], lw=0.8, alpha=0.7, label=spec.label)
    cont = context.get("continuum", {})
    if cont.get("ok"):
        lam_grid = np.logspace(np.log10(1250.0), np.log10(8500.0), 400)
        f_model = 10.0 ** (cont["log_a_f_lambda"]
                           + cont["beta_f_lambda"] * np.log10(lam_grid * (1.0 + z)))
        ax1.loglog(lam_grid, f_model, "k-", lw=1.4,
                   label=f"fit: beta_fλ = {cont['beta_f_lambda']:.2f} "
                         f"(alpha_fν = {cont['alpha_f_nu']:.2f})")
    ax1.set_xlabel("Rest wavelength [Å]")
    ax1.set_ylabel(r"$f_\lambda$ [erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]")
    ax1.set_title(f"Continuum fit and normalized flux — z = {z:.4f}")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.2, which="both")

    from scipy.ndimage import median_filter as _mf
    for name, rest in (("Mg II", 2798.0), ("Hβ", 4861.33), ("Hα", 6562.80)):
        for spec in specs:
            baseline, _, _ = _continuum_and_snr(spec)
            good = spec.good & np.isfinite(baseline) & (baseline > 0)
            center = rest * (1.0 + z)
            lam = spec.wavelength[good]
            v = C_KMS * np.log(lam / center)
            use = (v > -30_000.0) & (v < 10_000.0)
            if use.sum() < 10:
                continue
            norm = spec.flux[good][use] / baseline[good][use]
            vv = v[use]
            order = np.argsort(vv)
            norm_s = _mf(norm[order], size=5, mode="nearest")
            ax2.plot(vv[order], norm_s, lw=0.9, alpha=0.8, label=f"{name} ({spec.grism})")
    ax2.axhline(1.0, color="0.3", lw=0.7)
    ax2.axhline(0.9, color="0.6", lw=0.7, ls="--", label="0.9 depth threshold")
    ax2.axvspan(-30_000, -2_000, color="0.85", alpha=0.4, zorder=0)
    ax2.text(-16_000, 1.35, "BAL velocity window", fontsize=8, color="0.35")
    ax2.set_xlabel("Velocity relative to line center [km/s]")
    ax2.set_ylabel("Normalized flux")
    ax2.set_ylim(0.0, 1.6)
    ax2.set_xlim(-30_000, 10_000)
    ax2.legend(fontsize=7, ncol=3)
    ax2.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "05_derived_diagnostics.png", dpi=180)
    plt.close(fig)


def print_derived_summary(context: dict) -> None:
    print("\nDerived physical properties")
    print("-" * 72)
    z = context["z"]
    print(f"Redshift z = {z:.4f}   "
          f"lookback = {Planck18.lookback_time(z).to('Gyr').value:.2f} Gyr   "
          f"D_L = {Planck18.luminosity_distance(z).to_value('Gpc'):.3f} Gpc")
    cont = context.get("continuum", {})
    if cont.get("ok"):
        print(f"Continuum: beta_fλ = {cont['beta_f_lambda']:.2f} "
              f"(alpha_fν = {cont['alpha_f_nu']:.2f}); composite quasar is "
              f"beta_fλ ~ -1.56")
    else:
        print(f"Continuum fit unavailable: {cont.get('reason', '')}")
    ebv = context.get("ebv", float("nan"))
    if np.isfinite(ebv):
        print(f"Rough E(B-V) vs SMC curve: {ebv:.3f} mag (degenerate with host light)")
    for name, entry in context.get("m_bh_by_estimator", {}).items():
        print(f"log10 M_BH ({name}) = {entry['log10_M_solar']:.3f}  "
              f"[{entry['reference']}; FWHM {entry['fwhm_km_s']:.0f} km/s]")
    if context.get("m_bh_adopted_estimator"):
        m_solar = context["m_bh_solar"]
        print(f"Adopted M_BH = {m_solar:.3e} M_sun ({context['m_bh_adopted_estimator']})")
    if np.isfinite(context.get("l_bol", float("nan"))):
        print(f"L_bol ~ {context['l_bol']:.3e} erg/s ({context['l_bol_source']})")
        print(f"L_Edd = {context['l_edd']:.3e} erg/s; Edd ratio = {context['edd_ratio']:.3f}")
    if context.get("bal_troughs"):
        widest = max(context["bal_troughs"], key=lambda t: t["width_km_s"])
        print(f"BAL-like trough on {widest['line']}: {widest['trough_v_start_km_s']:.0f} "
              f"to {widest['trough_v_end_km_s']:.0f} km/s, depth to "
              f"{widest['min_normalized_flux']:.2f}, BI-like index {widest['bi_like_index_km_s']:.0f} km/s")
    elif context.get("troughs"):
        narrow = max(context["troughs"], key=lambda t: t["width_km_s"])
        print(f"Absorption trough on {narrow['line']}: width {narrow['width_km_s']:.0f} km/s "
              f"(below BAL criteria)")
    if context.get("flags"):
        print("Flags:")
        for flag in context["flags"]:
            print(f"  - {flag}")


# ---------------------------------------------------------------------------
# Physically-motivated artistic renderer
# ---------------------------------------------------------------------------

# CIE 1931 2-deg color matching functions, 380-780 nm in 10 nm steps.
CIE_WL = np.arange(380.0, 781.0, 10.0)
CIE_1931_2DEG = np.array([
    [0.0014, 0.0000, 0.0065], [0.0042, 0.0001, 0.0201], [0.0143, 0.0004, 0.0679],
    [0.0435, 0.0012, 0.2074], [0.1344, 0.0040, 0.6456], [0.2839, 0.0116, 1.3856],
    [0.3483, 0.0230, 1.7471], [0.3362, 0.0380, 1.7721], [0.2908, 0.0600, 1.6692],
    [0.1954, 0.0910, 1.2876], [0.0956, 0.1390, 0.8130], [0.0320, 0.2080, 0.4652],
    [0.0049, 0.3230, 0.2720], [0.0093, 0.5030, 0.1582], [0.0633, 0.7100, 0.0782],
    [0.1655, 0.8620, 0.0422], [0.2904, 0.9540, 0.0203], [0.4334, 0.9950, 0.0087],
    [0.5945, 0.9950, 0.0039], [0.7621, 0.9520, 0.0021], [0.9163, 0.8700, 0.0017],
    [1.0263, 0.7570, 0.0011], [1.0622, 0.6310, 0.0008], [1.0026, 0.5030, 0.0003],
    [0.8544, 0.3810, 0.0002], [0.6424, 0.2650, 0.0000], [0.4479, 0.1750, 0.0000],
    [0.2835, 0.1070, 0.0000], [0.1649, 0.0610, 0.0000], [0.0874, 0.0320, 0.0000],
    [0.0468, 0.0170, 0.0000], [0.0227, 0.0082, 0.0000], [0.0114, 0.0041, 0.0000],
    [0.0058, 0.0021, 0.0000], [0.0029, 0.0010, 0.0000], [0.0014, 0.0005, 0.0000],
    [0.0007, 0.0002, 0.0000], [0.0003, 0.0001, 0.0000], [0.0002, 0.0001, 0.0000],
    [0.0001, 0.0000, 0.0000], [0.0000, 0.0000, 0.0000],
])

_SRGB_M = np.array([
    [3.2406, -1.5372, -0.4986],
    [-0.9689, 1.8758, 0.0415],
    [0.0557, -0.2040, 1.0570],
])

_H_PLANCK = 6.62607015e-34
_C_LIGHT = 2.99792458e10  # cm/s (cgs used throughout the renderer)
_K_BOLTZ = 1.380649e-23
_SIGMA_SB = 5.670374419e-5
_G_CGS = 6.67430e-8
_M_SUN = 1.98892e33


def _planck_b_lambda(wl_m: np.ndarray, temp: np.ndarray) -> np.ndarray:
    c_si = 2.99792458e8  # Planck's law here is SI: wavelengths in meters
    wl = wl_m[np.newaxis, :]
    t = temp[:, np.newaxis]
    a = 2.0 * _H_PLANCK * c_si ** 2
    b = _H_PLANCK * c_si / (wl * _K_BOLTZ * t)
    with np.errstate(over="ignore"):
        return a / (wl ** 5 * np.expm1(b))


def _xyz_from_spectrum(b_lambda: np.ndarray) -> np.ndarray:
    dlam_m = 10e-9
    xyz = np.empty((b_lambda.shape[0], 3))
    for i in range(3):
        xyz[:, i] = np.trapezoid(b_lambda * CIE_1931_2DEG[:, i][np.newaxis, :],
                                 dx=dlam_m, axis=1)
    return xyz


def _xyz_to_srgb_linear(xyz: np.ndarray) -> np.ndarray:
    return np.clip(xyz @ _SRGB_M.T, 0.0, None)


_BB_LUT_CACHE: dict | None = None


def _blackbody_lut(n_temps: int = 512) -> dict:
    """Hue (normalized linear sRGB) and relative luminance for blackbodies."""
    global _BB_LUT_CACHE
    if _BB_LUT_CACHE is not None:
        return _BB_LUT_CACHE
    temps = np.logspace(np.log10(700.0), np.log10(60000.0), n_temps)
    b_lambda = _planck_b_lambda(CIE_WL * 1e-9, temps)
    rgb = _xyz_to_srgb_linear(_xyz_from_spectrum(b_lambda))
    max_c = np.max(rgb, axis=1, keepdims=True)
    max_c[max_c <= 0] = 1.0
    hue = rgb / max_c
    lum = _xyz_from_spectrum(b_lambda)[:, 1]
    _BB_LUT_CACHE = {"temps": temps, "hue": hue, "lum": lum}
    return _BB_LUT_CACHE


def _temp_to_rgb(temp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lut = _blackbody_lut()
    idx = np.searchsorted(lut["temps"], np.clip(temp, lut["temps"][0], lut["temps"][-1]))
    idx = np.clip(idx, 0, len(lut["temps"]) - 1)
    return lut["hue"][idx], lut["lum"][idx]


def _apply_smc_reddening(rgb_linear: np.ndarray, ebv: float) -> np.ndarray:
    if not np.isfinite(ebv) or ebv <= 0:
        return rgb_linear
    lam_channels = np.array([460.0, 540.0, 620.0]) * 10.0  # Angstrom
    attenuation = 10.0 ** (-0.4 * ebv * _smc_k(lam_channels))
    return rgb_linear * attenuation[np.newaxis, :]


def _gr_trace_first_crossing(inclination_deg: float, px: int, half: float,
                             r_in: float, r_out: float,
                             dphi: float = 0.025, phi_max: float | None = None) -> dict:
    """Backward null-geodesic trace through the Schwarzschild metric.

    Integrates d2u/dphi2 = -u + 1.5 r_s u^2 (lengths in r_s) with RK4 from a
    distant camera until the ray crosses the equatorial plane inside
    [r_in, r_out] (status 1), is captured (status 2; b < 3*sqrt(3)/2 r_s or
    u >= 1), or escapes (status 3). Vectorized over all pixels.
    """
    if phi_max is None:
        phi_max = 2.8 * math.pi
    rs = 1.0
    b_crit = 1.5 * math.sqrt(3.0) * rs
    incl = math.radians(inclination_deg)
    sin_i, cos_i = math.sin(incl), math.cos(incl)
    vhat = np.array([sin_i, 0.0, cos_i])
    fhat = -vhat
    rhat = np.array([cos_i, 0.0, -sin_i])
    uhat = np.array([0.0, 1.0, 0.0])
    D = 4000.0
    axis = np.linspace(-half, half, px)
    X, Y = np.meshgrid(axis, axis)
    dirs = (fhat[None, None, :]
            + (X / D)[..., None] * rhat[None, None, :]
            + (Y / D)[..., None] * uhat[None, None, :])
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    nvec = np.cross(D * vhat, dirs)
    b = np.linalg.norm(nvec, axis=-1)
    e2 = np.cross(nvec / b[..., None], vhat[None, None, :])
    phi_node = np.mod(np.arctan2(-vhat[2], e2[..., 2]), math.pi)

    u = np.full((px, px), 1.0 / D)
    up = np.sqrt(np.clip(1.0 - (b / D) ** 2, 0.0, 1.0)) / np.maximum(b, 1e-9)
    phi = np.zeros((px, px))
    next_cross = phi_node.copy()
    status = np.zeros((px, px), dtype=np.int8)
    hit_r = np.full((px, px), np.nan)
    hit_phi = np.full((px, px), np.nan)
    hit_up = np.full((px, px), np.nan)

    def _rk(uu, vv):
        return vv, -uu + 1.5 * rs * uu * uu

    for _ in range(int(phi_max / dphi)):
        act = status == 0
        if not act.any():
            break
        k1u, k1v = _rk(u, up)
        k2u, k2v = _rk(u + 0.5 * dphi * k1u, up + 0.5 * dphi * k1v)
        k3u, k3v = _rk(u + 0.5 * dphi * k2u, up + 0.5 * dphi * k2v)
        k4u, k4v = _rk(u + dphi * k3u, up + dphi * k3v)
        du = dphi / 6.0 * (k1u + 2 * k2u + 2 * k3u + k4u)
        dv = dphi / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v)
        u_new = np.where(act, u + du, u)
        up_new = np.where(act, up + dv, up)
        phi_new = np.where(act, phi + dphi, phi)
        cap = act & (u_new >= 1.0)
        cross = act & ~cap & (phi < next_cross) & (phi_new >= next_cross)
        frac = np.where(cross, (next_cross - phi)
                        / np.maximum(phi_new - phi, 1e-12), 0.0)
        u_c = u + frac * du
        up_c = up + frac * dv
        r_c = 1.0 / np.where(cross, u_c, np.inf)
        disk = cross & (r_c >= r_in) & (r_c <= r_out)
        first = disk & (status == 0)
        hit_r = np.where(first, r_c, hit_r)
        hit_phi = np.where(first, phi + frac * dphi, hit_phi)
        hit_up = np.where(first, up_c, hit_up)
        status = np.where(first, 1, status)
        cont = cross & ~disk & (status == 0)
        next_cross = np.where(cont, next_cross + math.pi, next_cross)
        esc = act & ~cap & ~cross & (u_new < 1.0 / (D * 1.1)) & (up_new < 0)
        status = np.where(esc, 3, status)
        status = np.where(cap & (status == 0), 2, status)
        status = np.where(act & (status == 0) & (phi_new >= phi_max - dphi)
                          & ((b < b_crit) | (u_new > 0.5)), 2, status)
        status = np.where(act & (status == 0) & (phi_new >= phi_max - dphi), 3, status)
        u, up, phi = u_new, up_new, phi_new
    return {"b": b, "status": status, "hit_r": hit_r, "hit_phi": hit_phi,
            "hit_up": hit_up, "e2": e2, "vhat": vhat, "b_crit": b_crit,
            "X": X, "Y": Y, "half": half}


def _gr_crossing_geometry(trace: dict) -> dict:
    """Position, azimuth and relativistic shift factors at first crossings."""
    hit = trace["status"] == 1
    r = trace["hit_r"][hit]
    ph = trace["hit_phi"][hit]
    e2h = trace["e2"][hit]
    vhat = trace["vhat"]
    cph, sph = np.cos(ph), np.sin(ph)
    radial = cph[:, None] * vhat[None, :] + sph[:, None] * e2h
    angular = -sph[:, None] * vhat[None, :] + cph[:, None] * e2h
    drdphi = -trace["hit_up"][hit] * r * r
    tang = drdphi[:, None] * radial + r[:, None] * angular
    tang /= np.linalg.norm(tang, axis=-1, keepdims=True)
    n_f = -tang
    beta = np.sqrt(np.clip(0.5 / np.maximum(r - 1.0, 0.05), 0.0, 0.99))
    zaxis = np.array([0.0, 0.0, 1.0])
    tdir = np.cross(np.broadcast_to(zaxis, radial.shape), radial)
    tdir /= np.linalg.norm(tdir, axis=-1, keepdims=True)
    gamma = 1.0 / np.sqrt(np.clip(1.0 - beta * beta, 1e-9, 1.0))
    mu = np.sum(tdir * n_f, axis=-1)
    dop = 1.0 / (gamma * (1.0 - beta * mu))
    gfac = dop * np.sqrt(1.0 - 1.0 / r)
    az = np.arctan2(radial[:, 1], radial[:, 0])
    return {"mask": hit, "r": r, "az": az, "gfac": gfac, "dop": dop, "beta": beta}


def _gr_disk_emission_rgb(r: np.ndarray, gfac: np.ndarray, t_hue_peak: float):
    """Blackbody hue + display brightness for Shakura-Sunyaev disk emission."""
    tshape = (r / 3.0) ** -0.75 * np.clip(1.0 - np.sqrt(3.0 / r), 0.0, None) ** 0.25
    tshape_max = 0.4879
    t_hue = t_hue_peak * (tshape / tshape_max) * gfac
    hue, _lum = _temp_to_rgb(np.clip(t_hue, 800.0, 40000.0))
    intens = (gfac ** 3) * (tshape / tshape_max) ** 4
    k_disp = 400.0
    disp = np.log10(1.0 + k_disp * intens) / math.log10(1.0 + k_disp)
    return hue, disp, tshape / tshape_max


def _blr_cloud_texture(rng, r_blr_in: float, r_blr_out: float,
                       nr: int = 256, naz: int = 1024, n_clouds: int = 1500):
    """Seeded procedural BLR cloud field in (log r, azimuth) as a texture."""
    tex = np.zeros((nr, naz))
    log_in, log_out = math.log10(r_blr_in), math.log10(r_blr_out)
    log_grid = log_in + (np.arange(nr) / max(nr - 1, 1)) * (log_out - log_in)
    log_peak = 0.5 * (log_in + log_out)
    base = 0.35 * np.exp(-0.5 * ((log_grid - log_peak) / 0.45) ** 2)
    tex += base[:, None]
    for _ in range(n_clouds):
        lc = rng.uniform(log_in, log_out)
        azc = rng.uniform(0.0, 2.0 * math.pi)
        amp = 0.4 + 1.2 * rng.random()
        slr = 0.008 + 0.020 * rng.random()
        saz = 0.012 + 0.030 * rng.random()
        ci = int((lc - log_in) / (log_out - log_in) * (nr - 1))
        ca = int(azc / (2.0 * math.pi) * naz) % naz
        ri = max(1, int(4.0 * slr / (log_out - log_in) * (nr - 1)))
        ra = max(1, int(4.0 * saz / (2.0 * math.pi) * naz))
        ii = np.arange(max(0, ci - ri), min(nr, ci + ri + 1))
        aa = np.arange(ca - ra, ca + ra + 1) % naz
        gg_r = np.exp(-(((ii - ci) / max(ri, 1) * 2.0) ** 2))
        da = np.abs(((aa - ca + naz // 2) % naz) - naz // 2)
        gg_a = np.exp(-((da / max(ra, 1) * 2.0) ** 2))
        tex[np.ix_(ii, aa)] += amp * np.outer(gg_r, gg_a)
    return np.clip(tex, 0.0, 2.5)


def _sample_texture(tex: np.ndarray, r: np.ndarray, az: np.ndarray,
                    r_lo: float, r_hi: float) -> np.ndarray:
    nr, naz = tex.shape
    fi = np.clip((np.log10(np.maximum(r, 1e-9)) - math.log10(r_lo))
                 / (math.log10(r_hi) - math.log10(r_lo)) * (nr - 1),
                 0, nr - 1).astype(int)
    ja = np.mod(((az + math.pi) / (2.0 * math.pi) * naz).astype(int), naz)
    return tex[fi, ja]


def _gr_disk_image(context: dict, inclination_deg: float, px: int,
                   efficiency: float, r_out: float = 14.0,
                   dphi: float = 0.025, phi_max: float | None = None,
                   t_hue_peak: float = 12000.0, seed: int = 7
                   ) -> tuple[np.ndarray, dict]:
    """GR ray-traced inner engine (r < ~14 r_s): shadow, photon ring, lensed
    far side; I_obs ~ g^3 T(r)^4, hue = blackbody at g*T(r) (tonemapped)."""
    trace = _gr_trace_first_crossing(inclination_deg, px, 1.2 * r_out,
                                     3.0, r_out, dphi, phi_max)
    geo = _gr_crossing_geometry(trace)
    img = np.zeros((px, px, 3))
    disp = None
    if geo["mask"].any():
        hue, disp, _s = _gr_disk_emission_rgb(geo["r"], geo["gfac"], t_hue_peak)
        img[geo["mask"]] = np.clip(hue * disp[:, None] * 1.4, 0.0, 1.0)
    img[trace["status"] == 2] = 0.0
    rng = np.random.default_rng(seed)
    stars = rng.random((px, px))
    sky = (trace["status"] == 3) & (stars < 0.0022)
    amp = 0.25 + 0.75 * rng.random((px, px))
    tint = np.array([0.92, 0.95, 1.0])
    img[sky] = np.clip(amp[sky, None] * tint[None, :], 0.0, 1.0)
    bright_frac = (float("nan"), float("nan"))
    if disp is not None:
        w = np.where(geo["mask"])
        k = int(np.argmax(disp))
        bright_frac = (float(trace["X"][w[0][k], w[1][k]] / trace["half"]),
                       float(trace["Y"][w[0][k], w[1][k]] / trace["half"]))
    info = {"r_in": 3.0, "r_out": r_out, "b_crit": trace["b_crit"],
            "g_min": float(np.min(geo["gfac"])) if geo["mask"].any() else float("nan"),
            "g_max": float(np.max(geo["gfac"])) if geo["mask"].any() else float("nan"),
            "n_hit": int(geo["mask"].sum()),
            "n_captured": int((trace["status"] == 2).sum()),
            "bright_frac": bright_frac, "half": trace["half"]}
    return img, info


def _gr_wide_image(context: dict, inclination_deg: float, px: int,
                   efficiency: float, seed: int = 7) -> tuple[np.ndarray, dict]:
    """Same ray-trace method, wider field: full disk + BLR cloud field.

    BLR radius from the Bentz et al. 2009 reverberation scaling; clouds are a
    seeded procedural field in the disk plane, lensed and Doppler-shifted by
    the same g-folding as the disk. Torus/NLR/host scales are 30-1000x larger
    still, where GR bending is negligible, so they stay in the stylized panel.
    """
    rng = np.random.default_rng(seed + 1)
    m_solar = context.get("m_bh_solar", float("nan"))
    l_bol = context.get("l_bol", float("nan"))
    if not (np.isfinite(m_solar) and m_solar > 0):
        m_solar = 1e9
    if not (np.isfinite(l_bol) and l_bol > 0):
        l_bol = 1e46
    r_s_cm = 2.0 * _G_CGS * m_solar * _M_SUN / _C_LIGHT ** 2
    lam5100 = context.get("lamlam", {}).get("lamlam5100", float("nan"))
    if np.isfinite(lam5100) and lam5100 > 0:
        r_blr_cm = 33.6 * 86400.0 * _C_LIGHT * (lam5100 / 1e44) ** 0.533
    else:
        r_blr_cm = 3.0e3 * r_s_cm
    r_blr_cm = max(r_blr_cm, 8.0 * r_s_cm)
    r_blr = max(r_blr_cm / r_s_cm, 120.0)
    r_blr_in, r_blr_out = 0.25 * r_blr, 1.2 * r_blr
    r_disk_out = max(350.0, r_blr_in)
    half = 1.35 * r_blr_out
    trace = _gr_trace_first_crossing(inclination_deg, px, half, 3.0, half)
    geo = _gr_crossing_geometry(trace)
    img = np.zeros((px, px, 3))
    tex = _blr_cloud_texture(rng, r_blr_in, r_blr_out)
    if geo["mask"].any():
        r, az, g = geo["r"], geo["az"], geo["gfac"]
        hue = np.full((r.size, 3), 0.5)
        disp = np.zeros(r.size)
        diskm = r <= r_disk_out
        if diskm.any():
            h, d, _s = _gr_disk_emission_rgb(r[diskm], g[diskm], 9000.0)
            hue[diskm] = h
            disp[diskm] = d
        blrm = (r > r_disk_out) & (r <= r_blr_out)
        if blrm.any():
            cl = _sample_texture(tex, r[blrm], az[blrm], r_blr_in, r_blr_out)
            t_cloud = np.clip(16000.0
                              * (r_blr_in / np.maximum(r[blrm], 1.0)) ** 0.6,
                              3200.0, 16000.0)
            h, _lum = _temp_to_rgb(np.clip(t_cloud * g[blrm], 800.0, 40000.0))
            hue[blrm] = h
            disp[blrm] = np.log10(1.0 + 12.0 * cl * g[blrm] ** 3) / math.log10(61.0)
        img[geo["mask"]] = np.clip(hue * disp[:, None], 0.0, 1.0)
    img[trace["status"] == 2] = 0.0
    stars = rng.random((px, px))
    sky = (trace["status"] == 3) & (stars < 0.0015)
    amp = 0.2 + 0.6 * rng.random((px, px))
    tint = np.array([0.92, 0.95, 1.0])
    img[sky] = np.clip(amp[sky, None] * tint[None, :], 0.0, 1.0)
    info = {"r_blr": r_blr, "r_blr_in": r_blr_in, "r_blr_out": r_blr_out,
            "r_disk_out": r_disk_out, "half": half, "b_crit": trace["b_crit"],
            "r_blr_light_days": r_blr_cm / (_C_LIGHT * 86400.0)}
    return img, info


def _wide_field_canvas(context: dict, inclination_deg: float, px: int,
                       efficiency: float, seed: int
                       ) -> tuple[np.ndarray, dict, list[str]]:
    """Stylized wide-field context scene (BLR, NLR, torus, host, BAL wind).

    Log-compressed projection, hand-built photon-ring hint removed in favor of
    the GR panel; returns the display canvas plus caption data.
    """
    rng = np.random.default_rng(seed)
    z = context["z"]
    m_solar = context.get("m_bh_solar", float("nan"))
    l_bol = context.get("l_bol", float("nan"))
    assumed = []
    if not (np.isfinite(m_solar) and m_solar > 0):
        m_solar, assumed = 1e9, assumed + ["M_BH assumed 1e9 M_sun"]
    if not (np.isfinite(l_bol) and l_bol > 0):
        l_bol, assumed = 1e46, assumed + ["L_bol assumed 1e46 erg/s"]
    m = m_solar * _M_SUN
    r_s = 2.0 * _G_CGS * m / _C_LIGHT ** 2
    mdot = l_bol / (efficiency * _C_LIGHT ** 2)
    r_isco = 3.0 * r_s
    r_shadow = 2.6 * r_s

    def shakura_sunyaev_t(r_cm):
        return (3.0 * _G_CGS * m * mdot / (8.0 * math.pi * _SIGMA_SB * r_cm ** 3)) ** 0.25

    t_isco = shakura_sunyaev_t(r_isco)

    # Reverberation-mapped BLR radius (Bentz et al. 2009), torus from
    # Barvainis-type scaling, NLR beyond.
    lam5100 = context.get("lamlam", {}).get("lamlam5100", float("nan"))
    if np.isfinite(lam5100) and lam5100 > 0:
        r_blr_cm = 33.6 * 86400.0 * _C_LIGHT * (lam5100 / 1e44) ** 0.533
    else:
        r_blr_cm = 3.0e3 * r_s
    r_blr_cm = max(r_blr_cm, 8.0 * r_s)
    l_bol_45 = l_bol / 1e45
    r_torus_in = max(1.3 * 3.0857e18 * math.sqrt(max(l_bol_45, 1e-3)), 6.0 * r_blr_cm)
    r_torus_out = 4.0 * r_torus_in
    r_nlr_out = 6.0 * r_torus_out
    scene_max = 4.0 * r_torus_in  # outer torus/NLR intentionally crops at frame edge

    incl = math.radians(inclination_deg)
    cos_i = math.cos(incl)

    def screen(u_cm: float) -> float:
        sign = -1.0 if u_cm < 0 else 1.0
        return sign * (abs(u_cm) / scene_max) ** 0.35 * s_max

    # Screen mapping: log-ish (power 0.45) radial compression.
    y_img, x_img = np.mgrid[0:px, 0:px].astype(np.float64)
    dx = x_img - (px - 1) / 2.0
    dy = y_img - (px - 1) / 2.0
    s_max = 0.47 * px
    s_radius = np.sqrt(dx ** 2 + (dy / max(cos_i, 0.25)) ** 2)
    frac = np.clip(s_radius / s_max, 0.0, 1.0)
    rho = scene_max * frac ** (1.0 / 0.35)
    azim = np.arctan2(dx, dy)  # 0 = screen up = near side

    canvas = np.zeros((px, px, 3))

    # --- Accretion disk ---
    # Physical T(r) sets the blackbody hue; brightness is T^4 Doppler-beamed,
    # then log-compressed into a fixed 0-1 display band so the radial color
    # gradient (white-hot inner disk -> orange outer disk) stays visible.
    disk_mask = (rho >= r_isco) & (rho <= min(3000.0 * r_s, r_torus_in * 0.9))
    temperature = np.full((px, px), np.nan)
    temperature[disk_mask] = shakura_sunyaev_t(rho[disk_mask])
    hue, _ = _temp_to_rgb(np.where(np.isfinite(temperature), temperature, 700.0))
    beta_orbit = np.zeros((px, px))
    beta_orbit[disk_mask] = np.sqrt(np.clip(r_s / (2.0 * rho[disk_mask]), 0.0, 0.7))
    doppler = (1.0 + beta_orbit * np.sin(azim) * math.sin(incl)) ** 3
    t_ratio4 = np.zeros((px, px))
    t_ratio4[disk_mask] = (temperature[disk_mask] / t_isco) ** 4
    brightness = np.zeros((px, px))
    # Log-compress T^4, then apply beaming on top so the approaching/receding
    # asymmetry survives the compression.
    _log_scale = math.log10(1.0 + 4e10)
    brightness[disk_mask] = (np.log10(1.0 + 4e10 * t_ratio4[disk_mask]) / _log_scale
                             * doppler[disk_mask])
    for c in range(3):
        canvas[:, :, c] += hue[:, :, c] * brightness

    # Black hole shadow (the real photon ring lives in the GR panel).
    shadow = rho < r_shadow
    canvas[shadow] = 0.0

    # --- Broad-line region clouds ---
    n_blr = 2600
    u = rng.random(n_blr) ** 0.6
    r_blr = r_blr_cm * (0.25 + 0.95 * u)
    theta_blr = rng.random(n_blr) * 2.0 * math.pi
    thick = 0.25
    x_blr = r_blr * np.cos(theta_blr)
    y_blr = r_blr * np.sin(theta_blr) * cos_i + r_blr * thick * rng.standard_normal(n_blr)
    t_blr = 30000.0 - 24000.0 * u
    hue_blr, _ = _temp_to_rgb(t_blr)
    for j in range(n_blr):
        cloud_px = max(1.0, 0.012 * px * (0.3 + u[j]))
        px_c = int((px - 1) / 2 + screen(x_blr[j]))
        py_c = int((px - 1) / 2 - screen(y_blr[j]))
        if not (1 <= px_c < px - 1 and 1 <= py_c < px - 1):
            continue
        w = int(max(1, cloud_px))
        yy, xx = np.mgrid[max(0, py_c - w):min(px, py_c + w + 1),
                          max(0, px_c - w):min(px, px_c + w + 1)]
        g = np.exp(-(((xx - px_c) ** 2 + (yy - py_c) ** 2) / max((0.5 * w) ** 2, 1.0)))
        amp = 0.09 * (0.35 + 0.65 * u[j]) * (1.0 + 0.3 * math.cos(theta_blr[j]))
        for c in range(3):
            canvas[yy, xx, c] += amp * hue_blr[j, c] * g

    # --- Narrow-line region: sparse ionization-graded cloudlets ---
    n_nlr = 900
    r_nlr = r_torus_in * (0.8 + 2.5 * rng.random(n_nlr) ** 1.2)
    theta_nlr = rng.random(n_nlr) * 2.0 * math.pi
    for j in range(n_nlr):
        teal = np.array([0.25, 1.0, 0.62])
        pink = np.array([1.0, 0.45, 0.5])
        color = teal if rng.random() < 0.75 else pink
        rr = (r_nlr[j] / scene_max) ** 0.45 * s_max
        sx = rr * math.cos(theta_nlr[j])
        sy = rr * math.sin(theta_nlr[j]) * (0.55 + 0.45 * cos_i)
        px_c = int((px - 1) / 2 + sx)
        py_c = int((px - 1) / 2 - sy)
        w = int(max(1, 0.010 * px * (0.4 + rng.random())))
        if not (w < px_c < px - w and w < py_c < px - w):
            continue
        yy, xx = np.mgrid[py_c - w:py_c + w + 1, px_c - w:px_c + w + 1]
        g = np.exp(-(((xx - px_c) ** 2 + (yy - py_c) ** 2) / max((0.45 * w) ** 2, 1.0)))
        amp = 0.02 * (0.4 + rng.random())
        for c in range(3):
            canvas[yy, xx, c] += amp * color[c] * g

    # --- Dusty torus (warm brown, temperature ~ 300-1000 K re-radiation) ---
    torus_color = np.array([0.38, 0.16, 0.05])
    torus_mask = (rho >= r_torus_in) & (rho <= r_torus_out)
    torus_frac = ((rho - r_torus_in) / max(r_torus_out - r_torus_in, 1e-9))
    torus_amp = torus_mask * 0.10 * np.exp(-((torus_frac - 0.35) / 0.4) ** 2)
    torus_amp *= (0.5 + 0.5 * np.abs(np.sin(azim)))  # brighter along major axis
    for c in range(3):
        canvas[:, :, c] += torus_amp * torus_color[c]

    # --- BAL wind cone (blueshifted, near side) ---
    bal_troughs = context.get("bal_troughs", [])
    if bal_troughs:
        widest = max(bal_troughs, key=lambda t: t["width_km_s"])
        n_streaks = 260
        cone_half = math.radians(32.0)
        base_r = r_isco * 1.5
        for _ in range(n_streaks):
            ang = (rng.random() * 2.0 - 1.0) * cone_half + math.pi / 2.0
            depth = 0.15 + 0.85 * rng.random()
            r_end = base_r + depth * (r_blr_cm * 1.2 - base_r)
            r_pts = np.linspace(base_r, r_end, 24)
            spread = (r_pts - base_r) * math.tan(cone_half * rng.random() * 0.8 + 0.05)
            lateral = rng.standard_normal(24) * spread * 0.25
            x_pts = r_pts * math.cos(ang) + lateral
            y_pts = r_pts * math.sin(ang)
            speed = widest["width_km_s"] / 30000.0
            blue = np.array([0.45, 0.62, 1.0]) * (0.5 + 0.5 * speed)
            amp = 0.020 * depth
            for k in range(1, len(r_pts)):
                px_c = int((px - 1) / 2 + screen(x_pts[k]))
                py_c = int((px - 1) / 2 - screen(y_pts[k]))
                if not (1 <= px_c < px - 1 and 1 <= py_c < px - 1):
                    continue
                w = 2
                canvas[py_c - w:py_c + w + 1, px_c - w:px_c + w + 1, :] += \
                    amp * blue * 0.25

    # --- Host galaxy glow ---
    pa = rng.random() * math.pi
    cosp, sinp = math.cos(pa), math.sin(pa)
    dxr = dx * cosp + dy * sinp
    dyr = -dx * sinp + dy * cosp
    host_q = 0.55 + 0.3 * cos_i
    host = np.exp(-((dxr / (0.9 * s_max)) ** 2 + (dyr / (host_q * 0.9 * s_max)) ** 2))
    host_color = np.array([1.0, 0.85, 0.62])
    for c in range(3):
        canvas[:, :, c] += 0.035 * host_color[c] * host

    # --- Reddening, display stretch, sRGB encode ---
    canvas = _apply_smc_reddening(canvas, context.get("ebv", float("nan")))
    stretched = np.clip(canvas, 0.0, 1.0) ** (1.0 / 2.2)

    caption = {
        "t_isco": t_isco, "r_blr_cm": r_blr_cm, "r_torus_in": r_torus_in,
        "bal": bool(bal_troughs),
        "bal_width": max((t["width_km_s"] for t in bal_troughs), default=float("nan")),
    }
    return stretched, caption, assumed


def _annotate_render(ax1, ax2, ax3, gr, wide, cap) -> None:
    """Small feature labels for the *_labeled* art render."""
    kw = dict(color="#e6ecf7", fontsize=7.0,
              arrowprops=dict(arrowstyle="-", color="#8fa3c0", lw=0.7,
                              shrinkA=0, shrinkB=2))

    def af(ax, fx, fy):
        return ax.transAxes.transform((fx, fy))

    rr = gr["b_crit"] / gr["half"] * 0.5
    bx, by = gr.get("bright_frac", (float("nan"), float("nan")))
    ax1.annotate("black-hole shadow\n(b < 2.60 r_s)", xy=(0.5, 0.5),
                 xytext=(0.66, 0.90), **kw)
    ax1.annotate("photon ring", xy=(0.5 + 0.7 * rr, 0.5 + 0.7 * rr),
                 xytext=(0.05, 0.88), **kw)
    ax1.annotate("lensed far side of the disk\n(light bent around the hole)",
                 xy=(0.5, 0.5 + 1.25 * rr), xytext=(0.55, 0.06), **kw)
    if np.isfinite(bx):
        ax1.annotate("approaching side\n(Doppler-boosted)",
                     xy=(0.5 + 0.5 * bx, 0.5 + 0.5 * by),
                     xytext=(0.02, 0.40), **kw)
        ax1.annotate("receding side\n(Doppler-dimmed)",
                     xy=(0.5 - 0.5 * bx, 0.5 - 0.5 * by),
                     xytext=(0.70, 0.10), **kw)
    ax1.annotate("ISCO inner edge\n(r = 3 r_s, beta = 0.5c)",
                 xy=(0.5 - 0.5 * 3.5 / gr["half"], 0.5),
                 xytext=(0.30, 0.92), **kw)

    hb = wide["r_blr_out"] / wide["half"] * 0.5
    hd = wide["r_disk_out"] / wide["half"] * 0.5
    ax2.annotate("inner engine, shadow and photon ring:\n"
                 "sub-pixel at this scale — see panel above",
                 xy=(0.5, 0.5), xytext=(0.42, 0.90), **kw)
    ax2.annotate("outer accretion disk\n(T ~ 10^3-10^4 K)",
                 xy=(0.5 + hd, 0.5), xytext=(0.06, 0.55), **kw)
    ax2.annotate(f"BLR clouds\n(r ~ {wide['r_blr_light_days']:.0f} light-days, "
                 "Bentz 2009; lensed + Doppler shifted)",
                 xy=(0.5 + 0.7 * hb, 0.5 + 0.7 * hb), xytext=(0.52, 0.10), **kw)
    ax2.annotate("NLR, dusty torus and host galaxy are 30-1000x farther out\n"
                 "(log-compressed in the panel below)",
                 xy=(0.5 - 0.42, 0.5), xytext=(0.02, 0.90), **kw)

    def wf_frac(r_over_scene):
        return 0.94 * (r_over_scene) ** 0.35

    f_torus = wf_frac(0.55)
    f_nlr = wf_frac(0.82)
    ax3.annotate("dusty torus (warm IR re-radiation)",
                 xy=(0.5 + 0.5 * f_torus * math.cos(math.radians(215)),
                     0.5 + 0.5 * f_torus * math.sin(math.radians(215))),
                 xytext=(0.03, 0.10), **kw)
    ax3.annotate("NLR cloudlets\n([O III] teal / H-alpha pink)",
                 xy=(0.5 + 0.5 * f_nlr * math.cos(math.radians(35)),
                     0.5 + 0.5 * f_nlr * math.sin(math.radians(35))),
                 xytext=(0.60, 0.86), **kw)
    ax3.annotate("BLR: too close-in at this scale\n(see middle panel)",
                 xy=(0.5, 0.5), xytext=(0.03, 0.55), **kw)
    if cap.get("bal"):
        ax3.annotate("BAL wind (blueshifted,\nfrom trough width)",
                     xy=(0.5, 0.5 + 0.10), xytext=(0.60, 0.10), **kw)
    ax3.annotate("host-galaxy glow",
                 xy=(0.88, 0.86), xytext=(0.62, 0.96), **kw)


def render_quasar_scene(context: dict, output_path: Path, obj_id: int | None,
                        inclination_deg: float = 65.0, px: int = 1000,
                        efficiency: float = 0.1, seed: int = 7) -> None:
    """Render the quasar in three panels, plus an annotated twin image.

    Panel 1: GR ray-traced inner engine (shadow, photon ring, lensed far side).
    Panel 2: the same ray-trace at BLR scale (disk + reverberation-mapped
    cloud field). Panel 3: stylized kpc-scale environment (torus, NLR, host,
    BAL wind) at log-compressed scale, where GR bending is negligible.
    Writes <output>.png and <output>_labeled.png (with feature labels).
    """
    gr_px = int(np.clip(px, 260, 520))
    gr_img, gr = _gr_disk_image(context, inclination_deg, gr_px, efficiency,
                                seed=seed)
    wide_img, wide = _gr_wide_image(context, inclination_deg, gr_px,
                                    efficiency, seed=seed)
    wf_px = int(np.clip(px // 2, 300, 640))
    wf_img, cap, assumed = _wide_field_canvas(context, inclination_deg,
                                              wf_px, efficiency, seed)

    m_solar = context.get("m_bh_solar", float("nan"))
    l_bol = context.get("l_bol", float("nan"))
    z = context["z"]
    r_s_cm = 2.0 * _G_CGS * (m_solar * _M_SUN) / _C_LIGHT ** 2
    rs_au = r_s_cm / 1.496e13

    def fmt(x, sig=3):
        if not np.isfinite(x):
            return "n/a"
        return f"{x:.{sig}g}"

    def build(labeled: bool):
        fig = plt.figure(figsize=(10, 15.6), facecolor="#0b0d12")
        ax1 = fig.add_axes([0.10, 0.690, 0.80, 0.280])
        ax1.imshow(gr_img, origin="lower", interpolation="bilinear")
        ax1.set_title("Inner engine — GR ray-traced disk (Luminet 1979 / "
                      "James et al. 2015 method)",
                      color="#c9d2e0", fontsize=9)
        ax2 = fig.add_axes([0.10, 0.395, 0.80, 0.280])
        ax2.imshow(wide_img, origin="lower", interpolation="bilinear")
        ax2.set_title("Disk + BLR at reverberation scale — same ray-trace, "
                      "field width ~%.0f r_s" % (2 * wide["half"]),
                      color="#c9d2e0", fontsize=9)
        ax3 = fig.add_axes([0.10, 0.115, 0.80, 0.260])
        ax3.imshow(wf_img, origin="lower", interpolation="bilinear")
        ax3.set_title("kpc-scale environment — stylized, log-compressed, "
                      "not to scale",
                      color="#c9d2e0", fontsize=9)
        for ax in (ax1, ax2, ax3):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#333a46")
        if labeled:
            _annotate_render(ax1, ax2, ax3, gr, wide, cap)
        caption_lines = [
            f"OBJ_ID: {obj_id if obj_id is not None else 'unknown'}    "
            f"z = {z:.4f}    lookback "
            f"{Planck18.lookback_time(z).to_value('Gyr'):.2f} Gyr    "
            f"i = {inclination_deg:.0f} deg",
            f"M_BH = {fmt(m_solar)} M_sun   L_bol = {fmt(l_bol)} erg/s   "
            f"Edd ratio = {fmt(context.get('edd_ratio', float('nan')))}   "
            f"E(B-V) ~ {fmt(context.get('ebv', float('nan')), 2)} (SMC)   "
            f"r_s = {fmt(rs_au, 3)} AU",
            "Panels 1-2: geodesics d2u/dphi2 = -u + 1.5 r_s u^2 traced backward "
            "from the camera; shadow b < 3*sqrt(3)/2 r_s and photon ring emerge",
            "from the raytrace; I_obs ~ g^3 T(r)^4, g = Doppler x "
            "sqrt(1 - r_s/r), g in [%.2f, %.2f] on the inner disk; hue = "
            "blackbody at g*T(r), tonemapped (true disk peaks in EUV)"
            % (gr["g_min"], gr["g_max"]),
            f"Panel 2: BLR r ~ {wide['r_blr_light_days']:.0f} light-days "
            f"(Bentz 2009); disk to r ~ {wide['r_disk_out']:.0f} r_s; cloud "
            "field is procedural (seeded), shifted by the same g-folding",
            f"Panel 3: T(ISCO) ~ {fmt(cap['t_isco'] / 1e3, 3)}e3 K; torus ~ "
            f"{fmt(cap['r_torus_in'] / 3.0857e18, 2)} pc; eta = {efficiency}; "
            f"{'BAL wind: width %.0f km/s' % cap['bal_width'] if cap['bal'] else 'no BAL-like trough detected'}",
            "Hues: CIE 1931 blackbody colors -> sRGB; SMC reddening applied; "
            "Schwarzschild (spin 0) and thin disk assumed.",
        ]
        if assumed:
            caption_lines.insert(0, "assumed: " + "; ".join(assumed))
        fig.text(0.5, 0.095, "\n".join(caption_lines), ha="center", va="top",
                 fontsize=7.6, color="#c9d2e0", family="monospace")
        fig.text(0.5, 0.008, "Euclid NISP quasar workbench — GR ray-traced "
                 "rendering", ha="center", fontsize=8, color="#6b7688",
                 style="italic")
        return fig

    build(labeled=False).savefig(output_path, dpi=150,
                                 facecolor="#0b0d12")
    plt.close("all")
    labeled_path = output_path.with_name(output_path.stem + "_labeled.png")
    build(labeled=True).savefig(labeled_path, dpi=150, facecolor="#0b0d12")
    plt.close("all")
    print(f"Artistic renditions written to {output_path} and {labeled_path}")


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _annotate_lines(ax, z: float, xmin: float, xmax: float, fontsize: int = 8):
    placed = []
    for label, rest, _ in LINE_LIST:
        obs = rest * (1.0 + z)
        if xmin <= obs <= xmax:
            ax.axvline(obs / 1e4, color="0.35", lw=0.7, ls="--", alpha=0.6)
            placed.append((obs / 1e4, label))
    # Stagger labels vertically to keep close features legible.
    for i, (x, label) in enumerate(placed):
        ax.text(x, 0.96 - 0.055 * (i % 5), label, rotation=90,
                transform=ax.get_xaxis_transform(), va="top", ha="right", fontsize=fontsize)


def make_plots(specs: list[Spectrum], output_dir: Path, z: float | None,
               peaks_by_spec: list[list[dict]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Observed-frame spectrum with uncertainties and optional line markers.
    fig, ax = plt.subplots(figsize=(12, 6))
    for spec, candidate_peaks in zip(specs, peaks_by_spec):
        good = spec.good
        x = spec.wavelength / 1e4
        scale = 1e-16
        y = spec.flux / scale
        e = spec.error / scale
        ax.plot(x[good], y[good], lw=1.0, label=spec.label)
        err_good = good & np.isfinite(e) & (e > 0)
        if err_good.any():
            ax.fill_between(x[err_good], y[err_good] - e[err_good], y[err_good] + e[err_good],
                            alpha=0.16, linewidth=0)
        bad = ~good
        if bad.any():
            ax.scatter(x[bad], y[bad], marker="x", s=12, alpha=0.35, label="flagged / low quality")
        if candidate_peaks:
            px = np.asarray([p["wavelength_obs_um"] for p in candidate_peaks])
            py = np.asarray([p["flux_density"] / scale for p in candidate_peaks])
            ax.scatter(px, py, marker="o", facecolors="none", edgecolors="black", s=42,
                       linewidths=0.8, label="candidate emission peaks")
    if z is not None:
        xall = np.concatenate([s.wavelength for s in specs]) / 1e4
        _annotate_lines(ax, z, float(np.nanmin(xall)), float(np.nanmax(xall)))
    ax.set_xlabel("Observed wavelength [µm]")
    ax.set_ylabel(r"$f_\lambda$ [$10^{-16}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$]")
    title = "Euclid NISP quasar spectrum"
    if specs[0].obj_id is not None:
        title += f" — OBJ_ID {specs[0].obj_id}"
    if z is not None:
        title += f" — z = {z:.5f}"
    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "01_observed_spectrum.png", dpi=180)
    plt.close(fig)

    # 2. S/N and quality diagnostics.
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    for spec in specs:
        baseline, residual, snr = _continuum_and_snr(spec)
        ax1.plot(spec.wavelength / 1e4, snr, lw=0.9, label=spec.label)
        ax2.plot(spec.wavelength / 1e4, spec.quality, lw=0.9, label=spec.grism)
    ax1.axhline(0, color="0.3", lw=0.7)
    ax1.axhline(3, color="0.4", lw=0.7, ls="--")
    ax1.set_ylabel("Continuum-subtracted S/N")
    ax1.legend(fontsize=8)
    ax2.axhline(0.5, color="0.4", lw=0.7, ls="--", label="default quality cut")
    ax2.set_xlabel("Observed wavelength [µm]")
    ax2.set_ylabel("QUALITY")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(fontsize=8)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "02_snr_quality.png", dpi=180)
    plt.close(fig)

    if z is not None:
        z_cosmo = float(z)
        dl_cm = float(Planck18.luminosity_distance(z_cosmo).to("cm").value)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        for spec in specs:
            good = spec.good & (spec.flux > 0)
            lam_rest = spec.wavelength[good] / (1.0 + z_cosmo)
            l_lambda = 4.0 * math.pi * dl_cm**2 * (1.0 + z_cosmo) * spec.flux[good]
            lam_l_lam = lam_rest * l_lambda
            positive1 = l_lambda > 0
            positive2 = lam_l_lam > 0
            ax1.plot(lam_rest[positive1] / 1e4, np.log10(l_lambda[positive1]),
                     lw=1.0, label=spec.label)
            ax2.plot(lam_rest[positive2] / 1e4, np.log10(lam_l_lam[positive2]),
                     lw=1.0, label=spec.label)
        ax1.set_ylabel(r"$\log_{10} L_\lambda$ [erg s$^{-1}$ Å$^{-1}$]")
        ax2.set_ylabel(r"$\log_{10}(\lambda L_\lambda)$ [erg s$^{-1}$]")
        ax2.set_xlabel("Rest-frame wavelength [µm]")
        ax1.legend(fontsize=8)
        ax2.legend(fontsize=8)
        for ax in (ax1, ax2):
            ax.grid(alpha=0.2)
        fig.suptitle(f"Rest-frame spectral luminosity — z = {z_cosmo:.5f} (Planck18)")
        fig.tight_layout()
        fig.savefig(output_dir / "03_rest_frame_luminosity.png", dpi=180)
        plt.close(fig)

        # A dedicated lambda-Llambda figure is often the easiest luminosity view.
        fig, ax = plt.subplots(figsize=(12, 5.5))
        for spec in specs:
            good = spec.good & (spec.flux > 0)
            lam_rest = spec.wavelength[good] / (1.0 + z_cosmo)
            l_lambda = 4.0 * math.pi * dl_cm**2 * (1.0 + z_cosmo) * spec.flux[good]
            lam_l_lam = lam_rest * l_lambda
            ok = lam_l_lam > 0
            ax.plot(lam_rest[ok] / 1e4, np.log10(lam_l_lam[ok]), lw=1.1, label=spec.label)
        ax.set_xlabel("Rest-frame wavelength [µm]")
        ax.set_ylabel(r"$\log_{10}(\lambda L_\lambda)$ [erg s$^{-1}$]")
        ax.set_title("Quasar spectral luminosity")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "04_lambda_Llambda.png", dpi=180)
        plt.close(fig)


def write_spectral_table(specs: list[Spectrum], output_dir: Path, z: float | None) -> None:
    rows = []
    for spec in specs:
        dl_cm = float(Planck18.luminosity_distance(z).to("cm").value) if z is not None else None
        for i in range(len(spec.wavelength)):
            f = float(spec.flux[i])
            row = {
                "source": spec.label,
                "wavelength_obs_A": float(spec.wavelength[i]),
                "flux_density_erg_s_cm2_A": f,
                "error_erg_s_cm2_A": float(spec.error[i]) if np.isfinite(spec.error[i]) else "",
                "variance": float(spec.variance[i]) if np.isfinite(spec.variance[i]) else "",
                "mask": int(spec.mask[i]),
                "quality": float(spec.quality[i]),
                "ndith": int(spec.ndith[i]) if spec.ndith is not None and np.isfinite(spec.ndith[i]) else "",
                "good_default_cut": bool(spec.good[i]),
                "snr": float(f / spec.error[i]) if np.isfinite(spec.error[i]) and spec.error[i] > 0 else "",
            }
            if z is not None:
                lam_rest = spec.wavelength[i] / (1.0 + z)
                l_lambda = 4.0 * math.pi * dl_cm**2 * (1.0 + z) * f
                row.update({
                    "wavelength_rest_A": float(lam_rest),
                    "L_lambda_erg_s_A": float(l_lambda),
                    "lambda_L_lambda_erg_s": float(lam_rest * l_lambda),
                })
            rows.append(row)
    _write_csv(output_dir / "spectrum_bins.csv", rows)


def print_summary(specs: list[Spectrum], z: float | None, output_dir: Path) -> None:
    print("\nNISP spectrum summary")
    print("-" * 72)
    for spec in specs:
        good = spec.good
        print(f"File:       {spec.source_file}")
        print(f"Extension:  {spec.extname}")
        print(f"Grism:      {spec.grism}")
        print(f"Object ID:  {spec.obj_id}")
        if spec.ra is not None and spec.dec is not None:
            print(f"Position:   RA={spec.ra:.7f} deg, Dec={spec.dec:.7f} deg")
        print(f"Coverage:   {np.nanmin(spec.wavelength):.1f}–{np.nanmax(spec.wavelength):.1f} Å")
        print(f"Good bins:  {int(good.sum())}/{len(good)} (quality ≥ {spec.quality_min:g}; rejected mask bits={spec.reject_mask_bits})")
        print(f"Dithers:    {spec.n_dithers if spec.n_dithers is not None else 'not recorded'}")
        print(f"Contaminants listed across dithers: {len(spec.contaminants)}")
        if spec.contaminants:
            preview = ", ".join(str(v) for v in spec.contaminants[:12])
            if len(spec.contaminants) > 12:
                preview += ", …"
            print(f"  contaminant OBJ_IDs: {preview}")
        print()
    if z is not None:
        dl = Planck18.luminosity_distance(z)
        print(f"Adopted redshift: z = {z:.6f}")
        print(f"Planck18 luminosity distance: {dl.to_value('Gpc'):.4f} Gpc")
    print(f"Output directory: {output_dir.resolve()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plot and measure individual Euclid/NISP quasar spectra."
    )
    parser.add_argument("fits_files", nargs="*", default=[],
                        help="One or more DpdSirCombinedSpectra FITS files; optional when "
                             "--fetch-obj-ids or --dr1-cone downloads the data instead")
    parser.add_argument("--obj-id", type=int, default=None,
                        help="Euclid MER OBJ_ID to extract from each FITS file")
    parser.add_argument("--hdu", default=None,
                        help="Specific HDU name or zero-based index (for simple one-spectrum FITS files)")
    parser.add_argument("--z", type=float, default=None,
                        help="Adopted spectroscopic redshift; enables rest-frame/luminosity products")
    parser.add_argument("--auto-z", action="store_true",
                        help="Run a rough emission-line template redshift scan and save candidate z values")
    parser.add_argument("--match-templates", action="store_true",
                        help="Classify the spectrum (quasar vs star) and fit a redshift by "
                             "full-spectrum template matching (chi2 over a redshift grid)")
    parser.add_argument("--template-dir", default=None, metavar="DIR",
                        help="Directory of user templates (.txt/.dat/.csv/.fits, two columns "
                             "wavelength/flux). File names containing 'qso'/'quasar'/'agn' are "
                             "rest-frame quasar templates, 'star'/'stellar'/'dwarf'/'giant' are "
                             "observed-frame star templates. Replaces the embedded templates "
                             "for those classes")
    parser.add_argument("--match-z-step", type=float, default=0.005,
                        help="Redshift grid step for --match-templates (default 0.005)")
    parser.add_argument("--batch-verify", default=None, metavar="OBJ_ID_LIST",
                        help="Batch mode: verify a list of known quasar OBJ_IDs (one per line, "
                             "# comments allowed) against the supplied FITS tiles and report "
                             "quasar recovery accuracy; skips single-object analysis")
    parser.add_argument("--lens-screen", action="store_true",
                        help="Search the spectrum for narrow foreground absorption systems "
                             "(Mg II, Mg I, Ca II H&K, Na D) at z_abs < z_qso: a spectroscopic "
                             "deflector/lens candidate; estimates expected Einstein radii "
                             "(needs --z or --match-templates)")
    parser.add_argument("--lens-pairs", action="store_true",
                        help="Batch mode: template-match every OBJ_ID in the tiles and flag close "
                             "quasar pairs (0.1-4 arcsec, matching redshift and spectra) as "
                             "candidate strongly lensed quasars; skips single-object analysis")
    parser.add_argument("--snr-survey", nargs="?", const=42, type=int, default=None,
                        metavar="N_SUBSAMPLE",
                        help="Instrument-limits mode (no input files needed): query the SPE "
                             "QSO candidate catalogue for the population SNR(z) relation, "
                             "download and re-measure a stratified subsample of N spectra "
                             "(default 42), and render snr_limits_guide.png — the population, "
                             "the defining-line map and the continuum sensitivity ladder")
    parser.add_argument("--z-min", type=float, default=0.0)
    parser.add_argument("--z-max", type=float, default=9.0)
    parser.add_argument("--z-step", type=float, default=0.002)
    parser.add_argument("--peak-snr", type=float, default=3.0,
                        help="Minimum continuum-subtracted S/N for candidate peak listing")
    parser.add_argument("--flux-scale", type=float, default=1e-16,
                        help="Scale applied to SIGNAL and sqrt(VAR); native Euclid default is 1e-16")
    parser.add_argument("--quality-min", type=float, default=0.5,
                        help="Minimum QUALITY value retained in default analysis (0–1; default 0.5)")
    parser.add_argument("--reject-mask-bits", type=int, default=DEFAULT_REJECT_MASK,
                        help="Bitwise mask of flags rejected by default (Euclid default 5 rejects NOT_USE and EXT_PRB)")
    parser.add_argument("--resolving-power", type=float, default=600.0,
                        help="Fallback R used for instrumental line-width correction if LSF_SIG is absent")
    parser.add_argument("--art", action="store_true",
                        help="Render a physically-motivated artistic image of the quasar "
                             "(requires --z; uses derived mass/luminosity/BAL/reddening)")
    parser.add_argument("--inclination", type=float, default=65.0,
                        help="Viewing inclination in degrees for --art (0 = face-on disk)")
    parser.add_argument("--render-px", type=int, default=1000,
                        help="Image width/height in pixels for --art")
    parser.add_argument("--efficiency", type=float, default=0.1,
                        help="Radiative efficiency eta for the accretion-rate estimate (0-1)")
    parser.add_argument("--fetch-obj-ids", default=None, metavar="SOURCE_ID_LIST",
                        help="Before analysis, download the real spectra for these Euclid "
                             "source_ids from the ESA Euclid Science Archive (PDR) via TAP + "
                             "DataLink; list format as --batch-verify. Downloaded FITS files "
                             "(cached in <out>/euclid_<release>_spectra/) are then used as the "
                             "input data")
    parser.add_argument("--dr1-cone", nargs=3, type=float,
                        metavar=("RA_DEG", "DEC_DEG", "RADIUS_ARCMIN"),
                        help="Query the archive for sources with published spectra inside a "
                             "cone (dr1.spectra_source), write the source list to CSV, and "
                             "fetch those spectra unless --fetch-obj-ids is also given "
                             "(capped by --fetch-max)")
    parser.add_argument("--release", default="dr1",
                        help="Euclid archive release/schema for --fetch-obj-ids and "
                             "--dr1-cone (default: dr1; use q1 for the Quick Release)")
    parser.add_argument("--fetch-max", type=int, default=100,
                        help="Maximum number of spectra downloaded in one run (default 100; "
                             "be considerate of the shared archive service)")
    parser.add_argument("--vis-cutout", action="store_true",
                        help="Download and render a real image cutout of the target from the "
                             "archive (VIS mosaic by default; needs coordinates from the file "
                             "header or archive metadata)")
    parser.add_argument("--cutout-ra", type=float, default=None,
                        help="Override the cutout center RA (deg), e.g. to center "
                             "on a known target such as a lens galaxy instead of "
                             "the spectrum source.")
    parser.add_argument("--cutout-dec", type=float, default=None,
                        help="Override the cutout center Dec (deg); see --cutout-ra.")
    parser.add_argument("--cutout-size", type=float, default=12.0,
                        help="Cutout radius in arcseconds (default 12)")
    parser.add_argument("--cutout-instrument", default="VIS",
                        choices=["VIS", "NISP"],
                        help="Instrument for the cutout image (default VIS)")
    parser.add_argument("--out", default="nisp_quasar_output", help="Output directory")
    args = parser.parse_args(argv)

    if args.z is not None and args.z < 0:
        parser.error("--z must be non-negative")
    if args.flux_scale <= 0:
        parser.error("--flux-scale must be positive")
    if not 0.0 <= args.quality_min <= 1.0:
        parser.error("--quality-min must lie between 0 and 1")
    if args.reject_mask_bits < 0:
        parser.error("--reject-mask-bits must be non-negative")
    if args.art and args.z is None:
        parser.error("--art requires --z so the scene can be built from derived properties")
    if (not args.fits_files and not args.fetch_obj_ids and args.dr1_cone is None
            and args.snr_survey is None):
        parser.error("provide FITS file(s), or --fetch-obj-ids/--dr1-cone to download "
                     "real spectra from the ESA Euclid archive (or use --snr-survey)")
    if not 0.0 < args.efficiency <= 1.0:
        parser.error("--efficiency must lie between 0 (exclusive) and 1")
    if args.render_px < 64 or args.render_px > 4000:
        parser.error("--render-px must be between 64 and 4000")
    if not 0.0 <= args.inclination <= 90.0:
        parser.error("--inclination must lie between 0 and 90 degrees")
    if not 0.0 < args.match_z_step <= 0.1:
        parser.error("--match-z-step must lie between 0 (exclusive) and 0.1")

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    args.fetched_files = {}
    args.fetched_coords = {}
    fetch_ids: list[int] = []
    cone_rows: list[dict] = []
    if args.dr1_cone is not None:
        ra_deg, dec_deg, radius_arcmin = args.dr1_cone
        try:
            cone_rows = dr1_cone_sources(ra_deg, dec_deg, radius_arcmin,
                                         release=args.release)
        except Exception as exc:
            print(f"ERROR: cone query on {args.release}.spectra_source failed: {exc}",
                  file=sys.stderr)
            return 2
        _write_csv(output_dir / f"{args.release}_cone_sources.csv", cone_rows)
        print(f"Cone query ({args.release}.spectra_source): {len(cone_rows)} source(s) "
              f"with published spectra within {radius_arcmin}' of "
              f"({ra_deg}, {dec_deg}); written to {args.release}_cone_sources.csv")
        fetch_ids = [int(str(r["source_id"]).strip()) for r in cone_rows][:args.fetch_max]
    if args.fetch_obj_ids:
        fetch_ids = []
        for line in Path(args.fetch_obj_ids).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                fetch_ids.append(int(line.split(",")[0].split()[0]))
            except ValueError:
                print(f"WARNING: skipping non-numeric list entry: {line!r}",
                      file=sys.stderr)
    if args.fetch_obj_ids and not fetch_ids:
        print(f"ERROR: no usable source_ids parsed from {args.fetch_obj_ids} "
              "(one per line, or a CSV with source_id in the first column).",
              file=sys.stderr)
        return 2
    if fetch_ids:
        print(f"\nFetching real spectra from the ESA Euclid archive "
              f"({EUCLID_ARCHIVE_URL}, release {args.release}, "
              f"{len(fetch_ids)} source_id(s), cap {args.fetch_max})...")
        try:
            args.fetched_coords = dr1_source_coords(fetch_ids, release=args.release)
            args.fetched_files = {oid: str(path) for oid, path in fetch_dr1_spectra(
                fetch_ids, output_dir / f"euclid_{args.release}_spectra",
                release=args.release).items()}
        except Exception as exc:
            print(f"ERROR: archive fetch failed: {exc}", file=sys.stderr)
            return 2
        if not args.fetched_files:
            print("No spectra were downloaded for the requested source_ids "
                  f"(release {args.release}); nothing to analyse.", file=sys.stderr)
            return 2
        _write_csv(output_dir / f"{args.release}_fetch_report.csv",
                   [{"source_id": oid,
                     "ra": (args.fetched_coords.get(oid) or {}).get("ra", ""),
                     "dec": (args.fetched_coords.get(oid) or {}).get("dec", ""),
                     "file": Path(p).name}
                    for oid, p in sorted(args.fetched_files.items())])
        if not args.fits_files:
            args.fits_files = list(args.fetched_files.values())
        print(f"{len(args.fetched_files)} archive spectrum file(s) ready; "
              "proceeding with the requested analysis mode.\n")
        if (len(args.fetched_files) > 1 and not args.batch_verify
                and not args.lens_pairs and args.obj_id is None):
            print("Multiple spectra fetched. Choose an analysis mode: --lens-pairs, "
                  "--batch-verify, or a single object with --obj-id <source_id> "
                  "(plus e.g. --match-templates --lens-screen).")
            return 0

    if args.batch_verify:
        return run_batch_verification(args, output_dir)
    if args.lens_pairs:
        return run_lens_pair_search(args, output_dir)
    if args.snr_survey is not None:
        return run_snr_survey(args, output_dir)

    specs = []
    for filename in args.fits_files:
        try:
            specs.append(read_euclid_spectrum(
                filename, args.obj_id, args.hdu, args.flux_scale,
                quality_min=args.quality_min, reject_mask_bits=args.reject_mask_bits
            ))
        except Exception as exc:
            print(f"ERROR reading {filename}: {exc}", file=sys.stderr)
            return 2
    if getattr(args, "fetched_coords", None):
        for spec in specs:
            _apply_fetch_metadata(spec, None, args.fetched_coords)

    if len(specs) > 1:
        ids = {s.obj_id for s in specs if s.obj_id is not None}
        if len(ids) > 1:
            parser.error(f"Input files resolved to different OBJ_IDs: {sorted(ids)}")

    cutout_png = None
    if args.vis_cutout:
        target = specs[0]
        label = str(target.obj_id) if target.obj_id is not None else Path(target.source_file).name
        if args.cutout_ra is not None and args.cutout_dec is not None:
            target.ra, target.dec = float(args.cutout_ra), float(args.cutout_dec)
            label += f" (centered on RA={target.ra:.5f} Dec={target.dec:+.5f})"
        cutout_png = run_image_cutout(target, output_dir, args.release,
                                      args.cutout_size, args.cutout_instrument, label)

    peaks_by_spec = []
    all_peaks = []
    for spec in specs:
        try:
            peaks = detect_candidate_peaks(spec, threshold=args.peak_snr)
        except ValueError as exc:
            print(f"WARNING: peak detection skipped for {spec.label}: {exc}")
            peaks = []
        peaks_by_spec.append(peaks)
        all_peaks.extend(peaks)
    _write_csv(output_dir / "candidate_peaks.csv", all_peaks)

    print_summary(specs, args.z, output_dir)
    if all_peaks:
        print(f"Candidate positive peaks (continuum-subtracted S/N ≥ {args.peak_snr:g}):")
        for peak in sorted(all_peaks, key=lambda row: row["residual_snr"], reverse=True)[:20]:
            print(f"  {peak['source']}: {peak['wavelength_obs_um']:.5f} µm  "
                  f"residual S/N={peak['residual_snr']:.2f}")
    else:
        print("No candidate peaks passed the selected threshold.")

    if args.auto_z:
        try:
            z_rows = scan_redshift(specs, args.z_min, args.z_max, args.z_step)
            _write_csv(output_dir / "redshift_candidates.csv", z_rows)
            print("\nRough emission-line redshift candidates (inspect manually):")
            for row in z_rows[:8]:
                print(f"  z={row['redshift']:.4f}  score={row['template_score']:.2f}  "
                      f"matched features={row['features_with_peak_snr_ge_3']}/"
                      f"{row['visible_template_features']}")
            if not z_rows:
                print("  No useful multi-feature redshift candidates found in this scan.")
        except Exception as exc:
            print(f"WARNING: redshift scan failed: {exc}", file=sys.stderr)

    match_summary = None
    if args.match_templates:
        templates = embedded_templates()
        if args.template_dir:
            try:
                ext = load_external_templates(Path(args.template_dir))
                for cls in ("quasar", "star"):
                    if ext.get(cls):
                        templates[cls] = ext[cls]
                print(f"\nLoaded external templates: {len(templates['quasar'])} quasar, "
                      f"{len(templates['star'])} star")
            except Exception as exc:
                print(f"WARNING: could not load --template-dir ({exc}); "
                      "using embedded templates", file=sys.stderr)
        try:
            match_rows, match_summary = match_templates(
                specs, args.z_min, args.z_max, args.match_z_step, templates=templates)
            _write_csv(output_dir / "template_matches.csv", match_rows)
            print_template_match_summary(match_summary)
            make_template_match_plot(specs, match_summary,
                                     output_dir / "06_template_match.png",
                                     args.z_min, args.z_max, templates=templates)
            if (match_summary["classification"] == "QUASAR" and args.z is None
                    and match_summary["best_quasar"] is not None):
                z_sugg = match_summary["best_quasar"]["redshift"]
                print(f"\nSuggested --z {z_sugg:.4f} "
                      "(re-run with --z for line fits and derived properties).")
        except Exception as exc:
            print(f"WARNING: template matching failed: {exc}", file=sys.stderr)

    lens_screen_ran = False
    if args.lens_screen:
        z_qso = args.z
        if z_qso is None and match_summary is not None \
                and match_summary.get("best_quasar") is not None:
            mq, ms = match_summary["best_quasar"], match_summary.get("best_star")
            if match_summary.get("classification") == "QUASAR" or (
                    match_summary.get("classification") == "AMBIGUOUS"
                    and (ms is None or mq["chi2_reduced"] < ms["chi2_reduced"])):
                z_qso = mq["redshift"]
                print(f"\nUsing template-match redshift z={z_qso:.4f} for the lens screen.")
        if z_qso is None:
            print("WARNING: --lens-screen needs --z or --match-templates; skipped.",
                  file=sys.stderr)
        else:
            try:
                absorbers = []
                for spec in specs:
                    absorbers.extend(detect_foreground_absorbers(spec, z_qso))
                _write_csv(output_dir / "lens_absorbers.csv", absorbers)
                print_lens_screen(absorbers, z_qso, specs[0].obj_id)
                lens_screen_ran = True
            except Exception as exc:
                print(f"WARNING: lens screening failed: {exc}", file=sys.stderr)

    if args.z is not None:
        dl_cm = float(Planck18.luminosity_distance(args.z).to("cm").value)
        lines = fit_emission_lines(specs, args.z, dl_cm, resolving_power=args.resolving_power)
        _write_csv(output_dir / "emission_line_measurements.csv", lines)
        if lines:
            print("\nEmission-line fit results:")
            for row in lines:
                fwhm = row["fwhm_intrinsic_km_s"]
                lum = row["line_luminosity_erg_s"]
                log_lum = math.log10(lum) if lum > 0 else float("nan")
                print(f"  {row['source']} | {row['line']:<18s} "
                      f"FWHM={fwhm:8.0f} km/s  log10(Lline)={log_lum:.3f}")
        else:
            print("\nNo expected line had enough valid bins for a fit at the supplied redshift.")

        try:
            consistency_rows = print_line_redshift_consistency(specs, args.z,
                                                               resolving_power=args.resolving_power)
            if consistency_rows:
                _write_csv(output_dir / "line_redshift_consistency.csv", consistency_rows)
        except Exception as exc:
            print(f"WARNING: line-consistency check failed: {exc}", file=sys.stderr)

        try:
            derived_rows, context = derive_physical_properties(
                specs, args.z, lines, peaks_by_spec,
                resolving_power=args.resolving_power
            )
            _write_csv(output_dir / "quasar_derived_properties.csv", derived_rows)
            print_derived_summary(context)
            make_derived_diagnostics_plot(specs, context, output_dir)
        except Exception as exc:
            print(f"WARNING: derived-property stage failed: {exc}", file=sys.stderr)
            context = None

        if args.art:
            if context is None:
                print("ERROR: --art skipped because derived properties failed.", file=sys.stderr)
                return 4
            art_path = output_dir / "quasar_artistic_render.png"
            render_quasar_scene(context, art_path, specs[0].obj_id,
                                inclination_deg=args.inclination, px=args.render_px,
                                efficiency=args.efficiency)

    try:
        make_plots(specs, output_dir, args.z, peaks_by_spec)
        write_spectral_table(specs, output_dir, args.z)
    except Exception as exc:
        print(f"ERROR generating plots/tables: {exc}", file=sys.stderr)
        return 3

    print("\nCreated:")
    print("  01_observed_spectrum.png")
    print("  02_snr_quality.png")
    if args.z is not None:
        print("  03_rest_frame_luminosity.png")
        print("  04_lambda_Llambda.png")
        print("  emission_line_measurements.csv")
        print("  line_redshift_consistency.csv")
        print("  05_derived_diagnostics.png")
        print("  quasar_derived_properties.csv")
    if args.art:
        print("  quasar_artistic_render.png")
        print("  quasar_artistic_render_labeled.png (annotated)")
    if cutout_png is not None:
        print(f"  {cutout_png.name} (+ {cutout_png.with_suffix('.fits').name})", flush=True)
    print("  candidate_peaks.csv")
    if args.auto_z:
        print("  redshift_candidates.csv")
    if args.match_templates:
        print("  template_matches.csv")
        print("  06_template_match.png")
    if lens_screen_ran:
        print("  lens_absorbers.csv")
    if getattr(args, "fetched_files", None):
        print(f"  {args.release}_fetch_report.csv")
        print(f"  euclid_{args.release}_spectra/ (downloaded FITS files)")
    if cone_rows:
        print(f"  {args.release}_cone_sources.csv")
    if args.lens_pairs:
        print("  lens_pairs.csv")
        print("  lens_pair_objects.csv")
    print("  spectrum_bins.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
