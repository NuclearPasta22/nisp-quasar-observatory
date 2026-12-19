"""Conservative VIS image presentation utilities.

The input science array is never modified. The PSF-matched output is a
visualisation/detection-scale product only; it is not suitable for photometry,
morphology fitting, astrometry, weak-lensing shapes, or lens-model fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class VISImagePlanes:
    science: np.ndarray
    header: Any
    background: np.ndarray | None = None
    rms: np.ndarray | None = None
    flags: np.ndarray | None = None
    weight: np.ndarray | None = None
    source_path: str | None = None

    @property
    def valid(self) -> np.ndarray:
        valid = np.isfinite(self.science)
        if self.flags is not None:
            flags = np.asarray(self.flags)
            if np.issubdtype(flags.dtype, np.integer):
                # Euclid VIS Flagmap INVALID is bit 0 (value 1). Other bits
                # are diagnostic and are not assumed to be fatal.
                valid &= (flags.astype(np.uint64) & 1) == 0
            else:
                valid &= flags == 0
        if self.weight is not None:
            valid &= np.isfinite(self.weight) & (self.weight > 0)
        if self.rms is not None:
            valid &= np.isfinite(self.rms) & (self.rms > 0)
        if self.background is not None:
            valid &= np.isfinite(self.background)
        return valid

    def crop(self, ys: slice, xs: slice) -> "VISImagePlanes":
        def cropped(value):
            return None if value is None else np.asarray(value)[ys, xs].copy()
        return VISImagePlanes(
            science=cropped(self.science), header=self.header.copy(),
            background=cropped(self.background), rms=cropped(self.rms),
            flags=cropped(self.flags), weight=cropped(self.weight),
            source_path=self.source_path,
        )


@dataclass
class VISDisplayResult:
    background_subtracted: np.ndarray
    psf_matched: np.ndarray
    significance: np.ndarray
    valid: np.ndarray
    background_method: str
    noise_method: str
    background_level: float
    noise_level: float
    psf_fwhm_arcsec: float
    pixel_scale_arcsec: float
    kernel_sigma_pixels: float
    caveats: tuple[str, ...]


def load_vis_planes(path: str | Path) -> VISImagePlanes:
    """Read SCI plus optional BKG/RMS/FLG/weight planes from a FITS file.

    Archive SIA cutouts sometimes contain only a science image. Missing
    auxiliary planes remain None and are never silently invented.
    """
    from astropy.io import fits

    path = Path(path)
    with fits.open(path, memmap=False) as hdul:
        image_hdus = [h for h in hdul if h.data is not None and np.ndim(h.data) == 2]
        if not image_hdus:
            raise ValueError(f"No two-dimensional FITS image found in {path}")

        def extname(hdu) -> str:
            return str(hdu.header.get("EXTNAME", "")).strip().upper()

        tokens = ("RMS", "NOISE", "VAR", "ERR", "BKG", "BACKGROUND",
                  "FLG", "FLAG", "WGT", "WEIGHT")
        science_hdu = next(
            (h for h in image_hdus if extname(h).endswith(".SCI")
             or extname(h) in {"SCI", "SCIENCE", "IMAGE"}), None
        )
        if science_hdu is None:
            science_hdu = next(
                (h for h in image_hdus if not any(t in extname(h) for t in tokens)),
                image_hdus[0],
            )
        shape = np.shape(science_hdu.data)

        def find_plane(terms: tuple[str, ...]) -> np.ndarray | None:
            for hdu in image_hdus:
                if hdu is science_hdu:
                    continue
                if any(term in extname(hdu) for term in terms) and np.shape(hdu.data) == shape:
                    return np.asarray(hdu.data).copy()
            return None

        background = find_plane(("BKG", "BACKGROUND"))
        rms = find_plane(("RMS", "NOISE", "ERR"))
        variance = find_plane(("VAR",))
        if rms is None and variance is not None:
            rms = np.sqrt(np.clip(variance, 0.0, None))
        return VISImagePlanes(
            science=np.asarray(science_hdu.data, dtype=float).copy(),
            header=science_hdu.header.copy(),
            background=background,
            rms=rms,
            flags=find_plane(("FLG", "FLAG")),
            weight=find_plane(("WGT", "WEIGHT")),
            source_path=str(path),
        )


def _robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 8:
        return float("nan")
    median = float(np.median(values))
    sigma = 1.4826022185 * float(np.median(np.abs(values - median)))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(values))
    return sigma


def estimate_background_mesh(
    data: np.ndarray,
    valid: np.ndarray | None = None,
    *,
    box_size: int = 32,
    source_threshold: float = 3.5,
    psf_sigma_pixels: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    """Estimate a smooth sky plane using sigma-clipped, source-masked meshes.

    This is a conservative fallback for cutouts without an archive background
    plane. It is not a replacement for official VIS-pipeline background
    products or NoiseChisel.
    """
    from astropy.stats import sigma_clipped_stats
    from scipy.ndimage import binary_dilation, gaussian_filter, distance_transform_edt

    image = np.asarray(data, dtype=float)
    good = np.isfinite(image)
    if valid is not None:
        good &= np.asarray(valid, dtype=bool)
    if good.sum() < max(50, image.size // 100):
        raise ValueError("Too few valid pixels to estimate a VIS background")

    _, global_med, global_std = sigma_clipped_stats(image[good], sigma=3.0, maxiters=5)
    if not np.isfinite(global_std) or global_std <= 0:
        global_std = _robust_sigma(image[good] - global_med)
    if not np.isfinite(global_std) or global_std <= 0:
        raise ValueError("Could not estimate a positive sky-noise scale")

    source = good & ((image - global_med) > source_threshold * global_std)
    grow = max(1, int(np.ceil(1.5 * max(psf_sigma_pixels, 0.5))))
    source = binary_dilation(source, iterations=grow) & good
    sky_pixels = good & ~source

    box = max(8, int(box_size))
    ny, nx = image.shape
    y_starts = list(range(0, ny, box))
    x_starts = list(range(0, nx, box))
    mesh = np.full((len(y_starts), len(x_starts)), np.nan, dtype=float)
    mesh_sigmas = []
    for iy, y0 in enumerate(y_starts):
        for ix, x0 in enumerate(x_starts):
            ys, xs = slice(y0, min(y0 + box, ny)), slice(x0, min(x0 + box, nx))
            tile_mask = sky_pixels[ys, xs]
            tile = image[ys, xs][tile_mask]
            tile_area = (ys.stop - ys.start) * (xs.stop - xs.start)
            if tile.size < max(12, int(0.12 * tile_area)):
                tile = image[ys, xs][good[ys, xs]]
            if tile.size < 8:
                continue
            _, med, sig = sigma_clipped_stats(tile, sigma=3.0, maxiters=5)
            if np.isfinite(med):
                mesh[iy, ix] = float(med)
            if np.isfinite(sig) and sig > 0:
                mesh_sigmas.append(float(sig))

    mesh_good = np.isfinite(mesh)
    if not mesh_good.any():
        background = np.full(image.shape, float(global_med))
    else:
        if not mesh_good.all():
            nearest = distance_transform_edt(~mesh_good, return_distances=False,
                                             return_indices=True)
            mesh[~mesh_good] = mesh[tuple(axis[~mesh_good] for axis in nearest)]
        mesh = gaussian_filter(mesh, sigma=0.6, mode="nearest")
        yc = np.array([min(y0 + 0.5 * box, ny - 1) for y0 in y_starts])
        xc = np.array([min(x0 + 0.5 * box, nx - 1) for x0 in x_starts])
        x_grid, y_grid = np.arange(nx, dtype=float), np.arange(ny, dtype=float)
        interp_x = np.vstack([np.interp(x_grid, xc, row) for row in mesh])
        background = np.vstack([
            np.interp(y_grid, yc, interp_x[:, ix]) for ix in range(nx)
        ]).T

    bg_level = float(np.nanmedian(background[good]))
    mesh_noise = float(np.nanmedian(mesh_sigmas)) if mesh_sigmas else float(global_std)
    return background, bg_level, mesh_noise


def psf_matched_display(
    data: np.ndarray,
    *,
    background: np.ndarray | None = None,
    rms: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    psf_fwhm_arcsec: float = 0.16,
    pixel_scale_arcsec: float = 0.1,
    box_size: int = 32,
) -> VISDisplayResult:
    """Build a background-subtracted, PSF-matched display-only image.

    The normalized Gaussian kernel is matched to a chosen target PSF FWHM.
    Input RMS values, where present, are propagated assuming independent
    pixels. Euclid resampling/coaddition can correlate neighbouring pixels;
    therefore the significance map is a diagnostic only, never a photometric
    uncertainty substitute. The filter broadens the effective PSF: it is not
    a deconvolution or a super-resolution method.
    """
    from scipy.signal import fftconvolve

    image = np.asarray(data, dtype=float)
    if image.ndim != 2:
        raise ValueError("VIS image must be a two-dimensional array")
    good = np.isfinite(image)
    if valid is not None:
        good &= np.asarray(valid, dtype=bool)
    if good.sum() < 50:
        raise ValueError("Too few valid VIS pixels for PSF-matched display")

    sigma_pixels = float(psf_fwhm_arcsec) / 2.354820045 / float(pixel_scale_arcsec)
    if not np.isfinite(sigma_pixels) or sigma_pixels <= 0:
        raise ValueError("PSF FWHM and pixel scale must be positive")

    if background is not None and np.shape(background) == image.shape:
        bg = np.asarray(background, dtype=float)
        bg_method = "archive FITS background plane"
        good &= np.isfinite(bg)
    else:
        bg, _, _ = estimate_background_mesh(
            image, good, box_size=box_size, psf_sigma_pixels=sigma_pixels
        )
        bg_method = f"source-masked sigma-clipped mesh ({box_size}px boxes)"

    residual = np.where(good, image - bg, 0.0)
    if rms is not None and np.shape(rms) == image.shape:
        noise = np.asarray(rms, dtype=float)
        good &= np.isfinite(noise) & (noise > 0)
        variance = np.where(good, noise ** 2, 0.0)
        noise_method = "per-pixel RMS plane"
        noise_level = float(np.nanmedian(noise[good])) if good.any() else float("nan")
    else:
        noise_level = _robust_sigma(residual[good])
        if not np.isfinite(noise_level) or noise_level <= 0:
            raise ValueError("No RMS plane and no robust residual noise estimate")
        variance = np.where(good, noise_level ** 2, 0.0)
        noise_method = "robust MAD of background-subtracted valid pixels"

    radius = max(2, int(np.ceil(4.0 * sigma_pixels)))
    coords = np.arange(-radius, radius + 1, dtype=float)
    g = np.exp(-0.5 * (coords / sigma_pixels) ** 2)
    g /= g.sum()
    kernel = np.outer(g, g)
    denominator = fftconvolve(good.astype(float), kernel, mode="same")
    numerator = fftconvolve(residual, kernel, mode="same")
    filtered = np.full(image.shape, np.nan, dtype=float)
    edge_ok = denominator >= 0.85
    filtered[edge_ok] = numerator[edge_ok] / denominator[edge_ok]

    variance_smoothed = fftconvolve(variance, kernel ** 2, mode="same")
    variance_smoothed = np.divide(
        variance_smoothed, denominator ** 2,
        out=np.full_like(variance_smoothed, np.nan),
        where=edge_ok & (denominator > 0),
    )
    sigma_smoothed = np.sqrt(np.clip(variance_smoothed, 0.0, None))
    significance = np.divide(
        filtered, sigma_smoothed,
        out=np.full_like(filtered, np.nan),
        where=np.isfinite(filtered) & np.isfinite(sigma_smoothed) & (sigma_smoothed > 0),
    )
    return VISDisplayResult(
        background_subtracted=np.where(good, image - bg, np.nan),
        psf_matched=filtered,
        significance=significance,
        valid=good,
        background_method=bg_method,
        noise_method=noise_method,
        background_level=float(np.nanmedian(bg[good])),
        noise_level=float(noise_level),
        psf_fwhm_arcsec=float(psf_fwhm_arcsec),
        pixel_scale_arcsec=float(pixel_scale_arcsec),
        kernel_sigma_pixels=float(sigma_pixels),
        caveats=(
            "Display-only PSF-matched filtering; the original FITS pixels are unchanged.",
            "The effective PSF is broader after filtering; do not measure shapes or positions from this view.",
            "Noise propagation assumes independent input pixels and may understate uncertainty in resampled/coadded images.",
            "Use official RMS/flag/background products for quantitative work; this fallback background model is for presentation only.",
        ),
    )
