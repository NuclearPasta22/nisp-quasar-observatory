#!/usr/bin/env python3
"""Generate a synthetic Euclid-like DpdSirCombinedSpectra FITS for testing."""
import numpy as np
from astropy.io import fits

rng = np.random.default_rng(42)
z = 2.31
obj_id = 2664764876670636991

wl = np.linspace(8000.0, 19000.0, 4000)
cont = 1.2 * (wl / 10000.0) ** -1.5


def gauss(center_rest, amp, fwhm_kms, continuum):
    center = center_rest * (1 + z)
    sigma_a = center * fwhm_kms / 299792.458 / 2.35482
    return amp * np.exp(-0.5 * ((wl - center) / sigma_a) ** 2)


flux = cont.copy()
flux += gauss(2798.0, 1.6, 5000, None)
flux += gauss(4340.47, 0.5, 4000, None)
flux += gauss(4861.33, 0.7, 4000, None)
flux += gauss(4958.91, 0.12, 600, None)
flux += gauss(5006.84, 0.36, 600, None)
flux += gauss(6562.80, 0.9, 4000, None)
flux += gauss(9068.60, 0.1, 600, None)
flux += gauss(10049.4, 0.08, 4000, None)

# BAL-like trough: rest 2500-2700 A, observed 8275-8937 A at z=2.31
trough = (wl > 8275.0) & (wl < 8937.0)
ramp = np.clip(np.minimum(wl - 8235.0, 8975.0 - wl) / 40.0, 0.0, 1.0)
flux[trough] *= (1.0 - 0.85 * ramp[trough])

noise = rng.normal(0, 0.02, wl.size)
flux_obs = flux + noise
var = (0.02 * np.ones_like(flux)) ** 2
mask = np.zeros(wl.size, dtype=np.int64)
mask[wl < 8100.0] = 4
quality = np.ones(wl.size)
quality[wl < 8100.0] = 0.0

cols = fits.ColDefs([
    fits.Column(name="WAVELENGTH", format="D", array=wl),
    fits.Column(name="SIGNAL", format="D", array=flux_obs),
    fits.Column(name="VAR", format="D", array=var),
    fits.Column(name="MASK", format="J", array=mask),
    fits.Column(name="QUALITY", format="E", array=quality),
    fits.Column(name="NDITH", format="J", array=np.full(wl.size, 4)),
])
spec_hdu = fits.BinTableHDU.from_columns(cols, name=f"SIR_{obj_id}_COMBINED1D_SIGNAL")

meta = fits.BinTableHDU.from_columns(
    [fits.Column(name="DUMMY", format="J", array=np.array([0]))],
    name=f"SIR_{obj_id}_META",
)
meta.header["OBJ_ID"] = str(obj_id)
meta.header["RA_OBJ"] = (150.0, "deg")
meta.header["DEC_OBJ"] = (62.0, "deg")
meta.header["N_DITH"] = 4
meta.header["GRISM"] = "R"

fits.HDUList([fits.PrimaryHDU(), meta, spec_hdu]).writeto(
    "synthetic_quasar_z231.fits", overwrite=True)
print("wrote synthetic_quasar_z231.fits")
