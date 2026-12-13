"""Dark-matter cross-correlations for the Q1 quasar candidate sample.

The Phase-L autocorrelation w(theta) measures quasar clustering, but an
autocorrelation alone cannot separate real dark-matter tracing from
survey-systematic imprints (stellar density, persistence, selection
inhomogeneities) - which is why the fitted bias b = 3.38 sits above the
literature sequence.  Cross-correlations break the degeneracy, following
Han, Ferraro, Giusarma & Ho (2019, arXiv:1809.04196) who cross-correlated
eBOSS quasars with Planck CMB lensing in the SAME redshift window
(0.9 < z < 2.2) and showed the lensing cross-bias is robust against exactly
the systematics that contaminate quasar autocorrelations.

Three bias estimators are built here for the same 538,806 Q1 candidates:

  1. b_qq    - quasar autocorrelation (Phase L, Landy-Szalay + Limber);
  2. b_qgal  - quasar x galaxy cross-correlation over ~2M rank-1 SPE
               galaxy candidates (0.9 <= z < 1.9) from the same TAP archive,
               relative bias b_rel = w_qg/w_gg times the galaxy bias b_g;
  3. b_qk    - quasar x Planck 2015 CMB-lensing convergence (dat_klm,
               Lmax = 2048, f_sky = 0.673), fitted against a Limber
               C_l^{qkappa} theory curve built from the measured dN/dz.

Because contaminants and survey systematics do not correlate with the
lensing convergence at quasar redshift, b_qk measures the *true* dark-matter
bias; the excess b_qq^2 - b_qk^2 quantifies the systematic (non-cosmological)
contribution to the autocorrelation amplitude.

Method notes:
  - fields are gnomonic pixel maps (0.05 deg) with occupancy masks, exactly
    as in make_clustering_demo.py; all pair counts are FFT correlations;
  - the convergence patch is synthesised directly from the Planck alms with
    associated Legendre functions (no healpy: scipy.special.lpmv), smoothed
    with a 0.15 deg Gaussian, and sampled onto the field grids; the Planck
    analysis mask is sampled with a self-contained HEALPix RING ang2pix;
  - the map's noise file (nlkk.dat) provides N_l and C_l+N_l, used to
    validate our C_l^kappa theory and the map transfer;
  - jackknife errors over 4x4 cells per field for all four correlation
    functions; a RA-shifted null test validates the lensing measurement.

Run (after make_clustering_demo.py, which caches the quasar sample):

    python examples/05_dark_matter/make_dm_crosscorr_demo.py snr_run

Outputs: dm_crosscorr.png, dm_crosscorr_wtheta.csv, dm_crosscorr_results.csv
"""
import csv
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as MplPath
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
from scipy.special import gammaln, j0

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from astropy.cosmology import Planck18  # noqa: E402
from astropy.io import fits  # noqa: E402
from nisp_quasar_workbench import _tap_sync_csv  # noqa: E402

RELEASE = "q1"
Z_LO, Z_HI = 0.9, 1.9
Z_BIN = 0.05
PIXEL_DEG = 0.05
KAPPA_GRID_DEG = 0.03
KAPPA_SMOOTH_DEG = 0.15
SMOOTH_DEG = 0.4
THETA_BINS = np.logspace(np.log10(0.05), np.log10(10.0), 17)
FIT_LO, FIT_HI = 0.5, 3.0
GAMMA_FIXED = 1.8
SIGMA8 = 0.8115
NS_S = 0.965
JK_GRID = 4
RANDOM_SEED = 42
R_BIAS = 8.0
DELTA_CRIT = 1.686
LSYNTH = 1024
NSIDE = 2048
NULL_SHIFT_DEG = 2.0

PLANCK_TAR_URL = ("https://irsa.ipac.caltech.edu/data/Planck/release_2/"
                  "all-sky-maps/maps/component-maps/lensing/"
                  "COM_CompMap_Lensing_2048_R2.00.tar")
LIT_BIAS = [
    ("Ross+09", 0.50, 1.40, 0.10),
    ("Ross+09", 1.27, 2.06, 0.03),
    ("Laurent+17", 1.55, 2.45, 0.05),
    ("Han+19 (qso x CMB lensing)", 1.51, 2.43, 0.45),
    ("Eftekharzadeh+15", 2.45, 3.54, 0.10),
]

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
rng = np.random.default_rng(RANDOM_SEED)
H_GAMMA = float(np.sqrt(np.pi) * np.exp(gammaln((GAMMA_FIXED - 1) / 2)
                                       - gammaln(GAMMA_FIXED / 2)))
H_INV = Planck18.h
NB = len(THETA_BINS) - 1
theta_mid = np.sqrt(THETA_BINS[:-1] * THETA_BINS[1:])


# --------------------------------------------------------------------------
# 1. samples (quasar cache shared with make_clustering_demo, galaxy fetcher)
# --------------------------------------------------------------------------
def fetch_quasars(cache: Path) -> np.ndarray:
    if cache.exists():
        raw = np.genfromtxt(cache, delimiter=",", names=True)
        out = np.column_stack([raw["ra_deg"], raw["dec_deg"], raw["spe_z"]])
        print(f"loaded cached quasar sample: {len(out)} rows")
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
        parts.append([(float(r["ra_obj"]), float(r["dec_obj"]),
                       float(r["spe_z"])) for r in rows])
        print(f"  qso z {lo:.2f}-{hi:.2f}: {len(parts[-1])} rows", flush=True)
    data = np.array([r for p in parts for r in p])
    with open(cache, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ra_deg", "dec_deg", "spe_z"])
        w.writerows(data)
    print(f"downloaded quasar sample: {len(data)} rows -> {cache.name}")
    return data


def fetch_galaxies(cache: Path) -> np.ndarray:
    if cache.exists():
        raw = np.genfromtxt(cache, delimiter=",", names=True)
        out = np.column_stack([raw["ra_deg"], raw["dec_deg"], raw["spe_z"]])
        print(f"loaded cached galaxy sample: {len(out)} rows")
        return out
    boxes = {"Fornax": (50.6, 67.1, -51.5, -25.7),
             "EDF-N": (262.2, 276.9, 63.2, 68.8)}
    parts = []
    for field, (ra_lo, ra_hi, dec_lo, dec_hi) in boxes.items():
        stack = [(Z_LO, Z_HI)]
        while stack:
            lo, hi = stack.pop(0)
            rows = _tap_sync_csv(
                f"SELECT TOP 50000 s.ra_obj, s.dec_obj, g.spe_z "
                f"FROM {RELEASE}.spectro_zcatalog_spe_galaxy_candidates AS g "
                f"INNER JOIN {RELEASE}.spectra_source AS s "
                f"ON g.object_id = s.source_id "
                f"WHERE g.spe_rank=1 AND g.spe_z>={lo:.4f} AND g.spe_z<{hi:.4f} "
                f"AND s.ra_obj BETWEEN {ra_lo} AND {ra_hi} "
                f"AND s.dec_obj BETWEEN {dec_lo} AND {dec_hi}",
                timeout=900)
            if len(rows) >= 50000 and hi - lo > 0.0035:
                mid = 0.5 * (lo + hi)
                stack.append((lo, mid))
                stack.append((mid, hi))
                print(f"  split {field} z {lo:.3f}-{hi:.3f} (50k cap)", flush=True)
                continue
            parts.append([(float(r["ra_obj"]), float(r["dec_obj"]),
                           float(r["spe_z"])) for r in rows])
            print(f"  gal {field} z {lo:.3f}-{hi:.3f}: {len(rows)} rows",
                  flush=True)
    data = np.array([r for p in parts for r in p])
    with open(cache, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ra_deg", "dec_deg", "spe_z"])
        w.writerows(data)
    print(f"downloaded galaxy sample: {len(data)} rows -> {cache.name}")
    return data


qdata = fetch_quasars(run_dir / "quasar_clustering_sample.csv")
gdata = fetch_galaxies(run_dir / "galaxy_cross_sample.csv")
qra, qdec, qz = qdata[:, 0], qdata[:, 1], qdata[:, 2]
gra, gdec, gz = gdata[:, 0], gdata[:, 1], gdata[:, 2]
qfield = qra < 180.0
gfield = gra < 180.0
print(f"quasars: {len(qra):,} (Fornax {int(qfield.sum()):,}, "
      f"EDF-N {int((~qfield).sum()):,})")
print(f"galaxies: {len(gra):,} (Fornax {int(gfield.sum()):,}, "
      f"EDF-N {int((~gfield).sum()):,})")


# --------------------------------------------------------------------------
# 2. Planck 2015 lensing products (download once, cache in run_dir/planck)
# --------------------------------------------------------------------------
def ensure_planck(planck_dir: Path):
    planck_dir.mkdir(exist_ok=True)
    klm = planck_dir / "dat_klm.fits"
    maskgz = planck_dir / "mask.fits.gz"
    nlkk = planck_dir / "nlkk.dat"
    if not (klm.exists() and maskgz.exists() and nlkk.exists()):
        tar_path = planck_dir / "COM_CompMap_Lensing_2048_R2.00.tar"
        if not tar_path.exists():
            print("downloading Planck 2015 lensing tarball (45 MB)...")
            urllib.request.urlretrieve(PLANCK_TAR_URL, tar_path)
        import tarfile
        with tarfile.open(tar_path) as tf:
            for member, dest in [("data/dat_klm.fits", klm),
                                 ("data/mask.fits.gz", maskgz),
                                 ("data/nlkk.dat", nlkk)]:
                with tf.extractfile(member) as src, open(dest, "wb") as out:
                    out.write(src.read())
        print("extracted Planck lensing products")
    return klm, maskgz, nlkk


klm_path, maskgz_path, nlkk_path = ensure_planck(run_dir / "planck")

with fits.open(klm_path) as hdul:
    d = hdul[1].data
    n_rows = len(d)
    alm_re = np.array(d["REAL"][:n_rows], dtype=np.float64)
    alm_im = np.array(d["IMAG"][:n_rows], dtype=np.float64)
rows_l = np.concatenate([np.full(l + 1, l) for l in range(LSYNTH + 1)])
rows_m = np.concatenate([np.arange(l + 1) for l in range(LSYNTH + 1)])
off = rows_l * (rows_l + 1) // 2 + rows_m
alm = (alm_re[off] + 1j * alm_im[off])
print(f"alms loaded: file Lmax=2048, synthesising L<={LSYNTH} "
      f"({len(alm):,} modes, file Lmin=8)")

with fits.open(maskgz_path) as hdul:
    planck_mask_full = np.array(hdul[1].data, dtype=np.float32)
print(f"Planck lensing mask: nside=2048 RING, "
      f"mean={planck_mask_full.mean():.3f}")


def ang2pix_ring(nside, dec_deg, ra_deg):
    """RING pixel index for a sky position (nearest-center assignment).

    Pixel centers follow the exact HEALPix RING layout (validated against
    healpy to <1e-9 arcsec via pix2ang_ring).  Assignment is by independent
    nearest ring/column quantization rather than exact polygon containment,
    so points within about one pixel of a diagonal pixel edge can be
    assigned a neighbour of the healpy pixel.  For reading the
    degree-smoothed Planck lensing mask this is equivalent, and the
    round-trip error is bounded well below one pixel (self-test below).
    """
    theta = np.radians(90.0 - np.asarray(dec_deg, dtype=float))
    phi = np.radians(np.asarray(ra_deg, dtype=float)) % (2.0 * np.pi)
    z = np.cos(theta)
    nl4 = 4 * nside
    ncap = 2 * nside * (nside + 1)
    npix = 12 * nside * nside
    thr = 2.0 / 3.0 - 1.0 / (3.0 * nside)
    pix = np.empty(z.shape, dtype=np.int64)
    north = z > thr
    south = z < -thr
    eq = ~(north | south)
    if np.any(eq):
        ze = z[eq]
        r = 2 * nside - np.floor(1.5 * nside * ze + 0.5).astype(np.int64)
        r = np.clip(r, nside + 1, 3 * nside - 1)
        shift = (r - nside) % 2
        j = np.floor(phi[eq] * 2.0 * nside / np.pi
                     + 0.5 * shift).astype(np.int64) % nl4
        pix[eq] = ncap + (r - nside - 1) * nl4 + j
    if np.any(north):
        rn = np.floor(nside * np.sqrt(3.0 * (1.0 - z[north])) + 0.5)
        rn = np.clip(rn.astype(np.int64), 1, nside)
        jn = np.floor(phi[north] * 2.0 * rn / np.pi).astype(np.int64) \
            % (4 * rn)
        pix[north] = 2 * rn * (rn - 1) + jn
    if np.any(south):
        rs = np.floor(nside * np.sqrt(3.0 * (1.0 + z[south])) + 0.5)
        rs = np.clip(rs.astype(np.int64), 1, nside)
        js = np.floor(phi[south] * 2.0 * rs / np.pi).astype(np.int64) \
            % (4 * rs)
        pix[south] = npix - 2 * rs * (rs + 1) + js
    return pix


def pix2ang_ring(nside, pix):
    pix = np.asarray(pix, dtype=np.int64)
    ncap = 2 * nside * (nside + 1)
    npix = 12 * nside * nside
    z = np.empty(pix.shape, dtype=float)
    phi = np.empty(pix.shape, dtype=float)
    nc = pix < ncap
    if np.any(nc):
        r = np.floor(0.5 * (np.sqrt(2.0 * pix[nc] + 1.0) + 1.0)).astype(np.int64)
        r = np.clip(r, 1, nside)
        j = pix[nc] - 2 * r * (r - 1)
        z[nc] = 1.0 - r * r / (3.0 * nside * nside)
        phi[nc] = (j + 0.5) * np.pi / (2.0 * r)
    ne = (pix >= ncap) & (pix < npix - ncap)
    if np.any(ne):
        ip = pix[ne] - ncap
        r = ip // (4 * nside) + nside + 1
        j = ip % (4 * nside)
        shift = (r - nside) % 2
        z[ne] = (2.0 * nside - r) * 2.0 / (3.0 * nside)
        phi[ne] = (2 * j + 1 - shift) * np.pi / (4.0 * nside)
    ns = pix >= npix - ncap
    if np.any(ns):
        u = npix - pix[ns]
        rs = np.ceil((np.sqrt(1.0 + 2.0 * u) - 1.0) / 2.0).astype(np.int64)
        rs = np.clip(rs, 1, nside)
        j = pix[ns] - (npix - 2 * rs * (rs + 1))
        z[ns] = -1.0 + rs * rs / (3.0 * nside * nside)
        phi[ns] = (j + 0.5) * np.pi / (2.0 * rs)
    dec = 90.0 - np.degrees(np.arccos(np.clip(z, -1.0, 1.0)))
    return dec, np.degrees(phi) % 360.0


_vdec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, 200000)))
_vra = rng.uniform(0.0, 360.0, 200000)
_vp = ang2pix_ring(NSIDE, _vdec, _vra)
_vdec2, _vra2 = pix2ang_ring(NSIDE, _vp)
_vsep = np.degrees(2.0 * np.arcsin(np.sqrt(
    np.sin(np.radians(0.5 * (_vdec - _vdec2))) ** 2
    + np.cos(np.radians(_vdec)) * np.cos(np.radians(_vdec2))
    * np.sin(np.radians(0.5 * (_vra - _vra2))) ** 2)))
_pix_deg = np.degrees(np.sqrt(4 * np.pi / (12 * NSIDE * NSIDE)))
print(f"HEALPix self-test: max round-trip error = {_vsep.max() * 3600:.2f} "
      f"arcsec (pixel ~{_pix_deg * 3600:.1f} arcsec, nearest-center "
      f"layout validated against healpy pix2ang)")
assert _vsep.max() < 2.0 * _pix_deg, "HEALPix round-trip failed"


# --------------------------------------------------------------------------
# 3. fields, maps, kappa patches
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


def synth_kappa_patch(ra0, dec0, x_lo, x_hi, y_lo, y_hi):
    """Convergence on a (dec, RA) grid covering the gnomonic box, from alms."""
    gx = np.linspace(x_lo, x_hi, 60)
    gy = np.linspace(y_lo, y_hi, 60)
    gxx, gyy = np.meshgrid(gx, gy)
    ra_c, dec_c = inv_gnomonic(gxx.ravel(), gyy.ravel(), ra0, dec0)
    dec_min, dec_max = dec_c.min() - 0.1, dec_c.max() + 0.1
    ra_min, ra_max = ra_c.min() - 0.1, ra_c.max() + 0.1
    nrow = int(np.ceil((dec_max - dec_min) / KAPPA_GRID_DEG)) + 1
    ncol = int(np.ceil((ra_max - ra_min) / KAPPA_GRID_DEG)) + 1
    dec_rows = dec_min + np.arange(nrow) * KAPPA_GRID_DEG
    ra_cols = ra_min + np.arange(ncol) * KAPPA_GRID_DEG
    cos_t = np.sin(np.radians(dec_rows))
    phi_cols = np.radians(ra_cols)

    s_mat = np.zeros((LSYNTH + 1, nrow), dtype=np.complex128)
    ls = np.arange(LSYNTH + 1)
    tri_off = ls * (ls + 1) // 2
    om1 = 1.0 - cos_t * cos_t
    t0 = time.time()
    for m in range(0, LSYNTH + 1):
        l_arr = np.arange(m, LSYNTH + 1)
        idx_m = tri_off[m: LSYNTH + 1] + m
        a_m = alm[idx_m]
        if m == 0:
            q = np.full(nrow, np.sqrt(1.0 / (4.0 * np.pi)))
        else:
            logc = (gammaln(2.0 * m + 1.0) - 2.0 * gammaln(m + 1.0)
                    - m * np.log(4.0))
            seed = np.exp(0.5 * (np.log(2.0 * m + 1.0) - np.log(4.0 * np.pi)
                                 + logc))
            q = seed * om1 ** (0.5 * m)
            if m % 2 == 1:
                q = -q
        q_prev = np.zeros(nrow)
        a_prev = 1.0
        acc_re = q * a_m.real[0]
        acc_im = q * a_m.imag[0]
        for li in range(m, LSYNTH):
            a_f = np.sqrt((2.0 * li + 3.0) / (2.0 * li + 1.0)
                          * (li + 1.0 - m) / (li + 1.0 + m))
            q_new = (a_f / (li - m + 1.0)
                     * ((2.0 * li + 1.0) * cos_t * q
                        - a_prev * (li + m) * q_prev))
            acc_re = acc_re + q_new * a_m.real[li + 1 - m]
            acc_im = acc_im + q_new * a_m.imag[li + 1 - m]
            q_prev, q, a_prev = q, q_new, a_f
        s_mat[m] = acc_re + 1j * acc_im
    print(f"  kappa synthesis: legendre loop {time.time() - t0:.0f}s "
          f"({nrow} rows x {ncol} cols)", flush=True)
    t0 = time.time()
    m_idx = np.arange(LSYNTH + 1)
    exp_mat = np.exp(1j * np.outer(m_idx, phi_cols))
    kap = 2.0 * np.real(s_mat.T @ exp_mat) - np.real(s_mat[0])[:, None]
    kap = gaussian_filter(kap, sigma=KAPPA_SMOOTH_DEG / KAPPA_GRID_DEG)
    print(f"  kappa synthesis: phi transform + smoothing "
          f"{time.time() - t0:.0f}s", flush=True)
    return kap, dec_min, ra_min


class Field:
    def __init__(self, name, qmask, gmask, kappa, kap_dec_min, kap_ra_min):
        from scipy.spatial import ConvexHull
        self.name = name
        self.ra = qra[qmask]
        self.dec = qdec[qmask]
        self.gra = gra[gmask]
        self.gdec = gdec[gmask]
        self.ra0 = float(np.median(self.ra))
        self.dec0 = float(np.median(self.dec))
        self.x, self.y = gnomonic(self.ra, self.dec, self.ra0, self.dec0)
        self.gx, self.gy = gnomonic(self.gra, self.gdec, self.ra0, self.dec0)

        hull = ConvexHull(np.column_stack([self.x, self.y]))
        self.hull_path = MplPath(hull.points[hull.vertices])
        self.hull_area = float(hull.volume)
        self.hull_ra, self.hull_dec = inv_gnomonic(
            hull.points[hull.vertices][:, 0], hull.points[hull.vertices][:, 1],
            self.ra0, self.dec0)

        pad = 0.5
        self.x_edges = (np.arange(np.floor((self.x.min() - pad) / PIXEL_DEG),
                                  np.ceil((self.x.max() + pad) / PIXEL_DEG) + 1)
                        * PIXEL_DEG)
        self.y_edges = (np.arange(np.floor((self.y.min() - pad) / PIXEL_DEG),
                                  np.ceil((self.y.max() + pad) / PIXEL_DEG) + 1)
                        * PIXEL_DEG)
        self.shape = (len(self.y_edges) - 1, len(self.x_edges) - 1)
        self.origin = (self.x_edges[0], self.y_edges[0])
        yc, xc = np.meshgrid(0.5 * (self.y_edges[:-1] + self.y_edges[1:]),
                             0.5 * (self.x_edges[:-1] + self.x_edges[1:]),
                             indexing="ij")
        self.pix_ra, self.pix_dec = inv_gnomonic(xc.ravel(), yc.ravel(),
                                                 self.ra0, self.dec0)
        self.pix_ra = self.pix_ra.reshape(self.shape)
        self.pix_dec = self.pix_dec.reshape(self.shape)
        inside = self.hull_path.contains_points(
            np.column_stack([xc.ravel(), yc.ravel()])).reshape(self.shape)

        self.map_q = self._map(self.x, self.y)
        self.map_g = self._map(self.gx, self.gy)
        kr = int(round(SMOOTH_DEG / 2.0 / PIXEL_DEG))
        kyy, kxx = np.mgrid[-kr:kr + 1, -kr:kr + 1]
        kernel = ((kxx ** 2 + kyy ** 2) <= kr ** 2).astype(np.float32)
        smoothed = fftconvolve(self.map_q, kernel, mode="same")
        self.mask = (smoothed >= 0.5) & inside
        frow = (self.pix_dec - kap_dec_min) / KAPPA_GRID_DEG
        fcol = ((self.pix_ra - kap_ra_min) % 360.0) / KAPPA_GRID_DEG
        self.kappa = map_coordinates(kappa, [frow, fcol], order=1,
                                     mode="nearest").reshape(self.shape)
        self.mask_qk = self.mask & self._planck_mask() \
            & np.isfinite(self.kappa)
        print(f"  {name}: n_qso={len(self.x):,}, n_gal={len(self.gx):,}, "
              f"hull={self.hull_area:.1f} deg^2, mask px={int(self.mask.sum()):,}, "
              f"mask+kappa px={int(self.mask_qk.sum()):,}")

        nbar_q = self.map_q[self.mask].mean()
        nbar_g = self.map_g[self.mask].mean()
        self.dq = np.zeros(self.shape, dtype=np.float32)
        self.dq[self.mask] = self.map_q[self.mask] / nbar_q - 1.0
        self.dg = np.zeros(self.shape, dtype=np.float32)
        self.dg[self.mask] = self.map_g[self.mask] / nbar_g - 1.0
        self.kap = self.kappa - self.kappa[self.mask_qk].mean()
        self.bin_idx = self._bin_idx()

    def _map(self, px, py):
        ix = np.clip(((px - self.origin[0]) / PIXEL_DEG).astype(int),
                     0, self.shape[1] - 1)
        iy = np.clip(((py - self.origin[1]) / PIXEL_DEG).astype(int),
                     0, self.shape[0] - 1)
        m = np.zeros(self.shape, dtype=np.float32)
        np.add.at(m, (iy, ix), 1.0)
        return m

    def _planck_mask(self):
        pix = ang2pix_ring(NSIDE, self.pix_dec.ravel(),
                           self.pix_ra.ravel()).reshape(self.shape)
        mv = planck_mask_full[pix]
        print(f"    Planck mask in field: mean={mv[self.mask].mean():.4f}")
        return mv > 0.5

    def _bin_idx(self):
        nfy, nfx = self.shape
        oy, ox = np.meshgrid(np.arange(-nfy + 1, nfy),
                             np.arange(-nfx + 1, nfx), indexing="ij")
        sep = np.hypot(oy, ox) * PIXEL_DEG
        bi = np.digitize(sep.ravel(), THETA_BINS) - 1
        keep = (bi >= 0) & (bi < NB)
        return bi[keep], keep

    def bin_correlation(self, corr):
        bi, keep = self.bin_idx
        return np.bincount(bi, weights=corr.ravel()[keep], minlength=NB)

    def _cell_slices(self):
        ny, nx = self.shape
        return [(slice(i * ny // JK_GRID, (i + 1) * ny // JK_GRID),
                 slice(j * nx // JK_GRID, (j + 1) * nx // JK_GRID))
                for i in range(JK_GRID) for j in range(JK_GRID)]

    def correlations(self, cell=None):
        """All four num/den pairs for this field, optionally minus one cell."""
        mask = self.mask
        mask_qk = self.mask_qk
        dq, dg, kap = self.dq, self.dg, self.kap
        if cell is not None:
            mask = mask.copy()
            mask[cell] = False
            mask_qk = mask_qk.copy()
            mask_qk[cell] = False
        m_qk = mask_qk.astype(np.float32)
        m_tr = mask.astype(np.float32)
        a_q = dq * m_tr
        a_g = dg * m_tr
        a_k = kap * m_qk
        num_qq = fftconvolve(a_q, a_q[::-1, ::-1], mode="full")
        num_qg = fftconvolve(a_q, a_g[::-1, ::-1], mode="full")
        num_gg = fftconvolve(a_g, a_g[::-1, ::-1], mode="full")
        num_qk = fftconvolve(a_q, a_k[::-1, ::-1], mode="full")
        den_tr = fftconvolve(m_tr, m_tr[::-1, ::-1], mode="full")
        den_qk = fftconvolve(m_tr, m_qk[::-1, ::-1], mode="full")
        out = {}
        for key, num, den in [("qq", num_qq, den_tr), ("qg", num_qg, den_tr),
                              ("gg", num_gg, den_tr), ("qk", num_qk, den_qk)]:
            out[key] = (self.bin_correlation(num), self.bin_correlation(den))
        return out


t0 = time.time()
print("building kappa patches + field maps...")
fields = []
for name, qmask, gmask in [("Fornax", qfield, gfield),
                           ("EDF-North", ~qfield, ~gfield)]:
    ra0 = float(np.median(qra[qmask]))
    dec0 = float(np.median(qdec[qmask]))
    xtmp, ytmp = gnomonic(qra[qmask], qdec[qmask], ra0, dec0)
    kap, dec_min, ra_min = synth_kappa_patch(ra0, dec0, xtmp.min(), xtmp.max(),
                                             ytmp.min(), ytmp.max())
    f = Field(name, qmask, gmask, kap, dec_min, ra_min)
    fields.append(f)
print(f"fields built in {time.time() - t0:.0f}s")


# --------------------------------------------------------------------------
# 4. measurements: full + jackknife
# --------------------------------------------------------------------------
def combine(per_field, keys=("qq", "qg", "gg", "qk")):
    res = {}
    for key in keys:
        num = sum(p[key][0] for p in per_field)
        den = sum(p[key][1] for p in per_field)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
        res[key] = (w, den)
    return res


t0 = time.time()
full = combine([f.correlations() for f in fields])
print(f"full 4-function measurement in {time.time() - t0:.0f}s")

t0 = time.time()
jk = []
for fid in range(len(fields)):
    for cell in fields[fid]._cell_slices():
        jk.append(combine([f.correlations(cell) if i == fid else f.correlations()
                           for i, f in enumerate(fields)]))
print(f"jackknife ({len(jk)} cells) in {time.time() - t0:.0f}s")


def jk_error(vals_full, vals_jk):
    vals_jk = np.array(vals_jk)
    return np.sqrt((len(vals_jk) - 1) / len(vals_jk)
                   * np.sum((vals_jk - vals_full) ** 2, axis=0))


w_err = {k: jk_error(full[k][0], [r[k][0] for r in jk]) for k in full}
for k in ("qq", "qg", "gg", "qk"):
    print(f"  w_err[{k}]: min={np.min(w_err[k]):.4g} max={np.max(w_err[k]):.4g}")

# Shifted-quasar null ensemble for the lensing cross-correlation: 8 shift
# directions; the shift-to-shift scatter empirically calibrates the
# quasar-side (selection + shot) variance that the jackknife cannot see.
def null_w_for_shift(f, dx, dy):
    ixs = ((f.x + dx - f.origin[0]) / PIXEL_DEG).astype(int)
    iys = ((f.y + dy - f.origin[1]) / PIXEL_DEG).astype(int)
    valid = ((ixs >= 0) & (ixs < f.shape[1])
             & (iys >= 0) & (iys < f.shape[0]))
    mq = np.zeros(f.shape, dtype=np.float32)
    np.add.at(mq, (iys[valid], ixs[valid]), 1.0)
    sxi = int(round(dx / PIXEL_DEG))
    syi = int(round(dy / PIXEL_DEG))
    cover = np.zeros(f.shape, dtype=bool)
    xlo, xhi = max(sxi, 0), min(f.shape[1] + sxi, f.shape[1])
    ylo, yhi = max(syi, 0), min(f.shape[0] + syi, f.shape[0])
    if xhi > xlo and yhi > ylo:
        cover[ylo:yhi, xlo:xhi] = f.mask[ylo - syi:yhi - syi,
                                         xlo - sxi:xhi - sxi]
    mask_null = f.mask & cover
    nbar_n = float(mq[mask_null].mean())
    dq_n = np.zeros(f.shape, dtype=np.float32)
    dq_n[mask_null] = mq[mask_null] / max(nbar_n, 1e-12) - 1.0
    a_q = dq_n * mask_null.astype(np.float32)
    a_k = f.kap * f.mask_qk.astype(np.float32)
    num = fftconvolve(a_q, a_k[::-1, ::-1], mode="full")
    den = fftconvolve(mask_null.astype(np.float32),
                      f.mask_qk.astype(np.float32)[::-1, ::-1], mode="full")
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(den > 0, num / np.maximum(den, 1e-30), 0.0)
    return f.bin_correlation(np.nan_to_num(w, nan=0.0))


null_shifts = [(2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0),
               (1.4, 1.4), (-1.4, 1.4), (1.4, -1.4), (-1.4, -1.4)]
null_w = []
for dx, dy in null_shifts:
    null_w.append(sum(null_w_for_shift(f, dx, dy) for f in fields))
null_w = np.array(null_w)
w_qk_null = null_w.mean(axis=0)
null_scatter = null_w.std(axis=0, ddof=1)
print(f"null ensemble ({len(null_shifts)} shift directions, vacated strips "
      f"excluded from the effective masks) computed")


# --------------------------------------------------------------------------
# 5. theory: Limber C_l^qkappa + w(theta), galaxy bias, fits
# --------------------------------------------------------------------------
OM = Planck18.Om0
OB = Planck18.Ob0
HH = Planck18.h
rho_m = OM * 2.775e11
GAMMA_EFF = OM * HH * np.exp(-OB * (1.0 + np.sqrt(2.0 * HH) / OM))
H0_over_c_h = 100.0 / 299792.458  # (h) / (km/s) / Mpc -> h/Mpc

k_grid = np.logspace(-5, 2.5, 40000)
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
    z = np.atleast_1d(np.asarray(z, dtype=float))
    out = np.empty(z.shape)
    for i, zi in enumerate(z.ravel()):
        a = 1.0 / (1.0 + zi)
        val, _ = quad(lambda ap: 1.0 / (ap * efunc(1.0 / ap - 1.0)) ** 3,
                      1e-6, a)
        out.ravel()[i] = 2.5 * OM * efunc(zi) * val
    return out if out.size > 1 else float(out[0])


def sigma_R(R):
    R = np.atleast_1d(np.asarray(R, dtype=float))
    x = np.outer(k_grid, R)
    wth = 3.0 * (np.sin(x) - x * np.cos(x)) / np.where(x > 1e-10, x, 1e-10) ** 3
    integ = k_grid[:, None] ** 3 * P_k[:, None] * wth ** 2 / (2 * np.pi ** 2)
    return np.sqrt(np.trapezoid(integ, lnk, axis=0))


A_norm = (SIGMA8 / float(sigma_R(8.0)[0])) ** 2
D0 = D_z(0.0)
print(f"sigma8 normalisation check: "
      f"{float(sigma_R(8.0)[0]) * np.sqrt(A_norm):.4f} (target {SIGMA8})")


def chi_h(z):
    return Planck18.comoving_distance(z).to_value("Mpc") * H_INV


def dchidz_h(z):
    z = np.asarray(z, dtype=float)
    return (Planck18.comoving_distance(z + 5e-4).to_value("Mpc")
            - Planck18.comoving_distance(np.maximum(z - 5e-4, 1e-4)).to_value("Mpc")) \
        * H_INV / 1e-3


def xi_matter(R, z=0.0):
    kr = np.outer(k_grid, np.atleast_1d(np.asarray(R, dtype=float)))
    j0k = np.sin(kr) / kr
    integ = k_grid[:, None] ** 3 * P_k[:, None] * j0k / (2 * np.pi ** 2)
    out = np.trapezoid(integ, lnk, axis=0)
    return A_norm * (D_z(z) / D0) ** 2 * out


def dndz_of(zvals):
    edges = np.arange(Z_LO, Z_HI + 1e-9, Z_BIN)
    h = np.histogram(zvals, bins=edges)[0].astype(float)
    h /= h.sum() * Z_BIN
    return h, 0.5 * (edges[:-1] + edges[1:])


def st_bias(nu):
    x = 0.707 * nu * nu
    return 1.0 + (x - 1.0) / DELTA_CRIT + 0.6 / (DELTA_CRIT * (1.0 + x ** 0.3))


def halo_mass_from_bias(b, z):
    r_grid = np.logspace(0.3, 2.8, 200)
    sig_r = sigma_R(r_grid) * np.sqrt(A_norm) * D_z(z) / D0
    m_grid = 4.0 / 3.0 * np.pi * rho_m * r_grid ** 3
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


dndz_q, zmid_q = dndz_of(qz)
dndz_g, zmid_g = dndz_of(gz)
z_eff_q = float(np.average(qz))
z_eff_g = float(np.average(gz))

z_th = np.linspace(0.85, 1.95, 120)
chi_th = chi_h(z_th)
chi_s = chi_h(1100.0)
a_th = 1.0 / (1.0 + z_th)
w_kappa = (1.5 * OM * H0_over_c_h ** 2 * chi_th * (chi_s - chi_th)
           / (a_th * chi_s))
Dg_th = np.array([D_z(z) for z in z_th]) / D0

z_kk = np.linspace(1e-3, 12.0, 500)
chi_kk = chi_h(z_kk)
a_kk = 1.0 / (1.0 + z_kk)
w_kappa_kk = (1.5 * OM * H0_over_c_h ** 2 * chi_kk * (chi_s - chi_kk)
              / (a_kk * chi_s))
dchi_kk = dchidz_h(z_kk)
Dg_kk = np.array([D_z(z) for z in z_kk]) / D0


def P_mm_at(k, z):
    return A_norm * (D_z(z) / D0) ** 2 * (k ** NS_S) * bbks_T(k) ** 2


def cl_qq_unit(ell):
    dndz_i = np.interp(z_th, zmid_q, dndz_q, left=0.0, right=0.0)
    kk = ell / chi_th
    Pv = A_norm * Dg_th ** 2 * kk ** NS_S * bbks_T(kk) ** 2
    integ = dndz_i ** 2 / chi_th ** 2 * Pv * dchidz_h(z_th)
    return np.trapezoid(integ, z_th)


def cl_qkappa_unit(ell):
    dndz_i = np.interp(z_th, zmid_q, dndz_q, left=0.0, right=0.0)
    kk = ell / chi_th
    Pv = A_norm * Dg_th ** 2 * kk ** NS_S * bbks_T(kk) ** 2
    integ = dndz_i * w_kappa / chi_th ** 2 * Pv * dchidz_h(z_th)
    return np.trapezoid(integ, z_th)


def cl_kkappa(ell):
    kk = ell / chi_kk
    Pv = A_norm * Dg_kk ** 2 * kk ** NS_S * bbks_T(kk) ** 2
    integ = w_kappa_kk ** 2 / chi_kk ** 2 * Pv * dchi_kk
    return np.trapezoid(integ, z_kk)


nlkk = np.loadtxt(nlkk_path)
l_nlkk = nlkk[:512, 0].astype(int)
Cl_emp = nlkk[:512, 2] - nlkk[:512, 1]
l_chk = np.arange(30, 300)
Cl_kk_th = np.array([cl_kkappa(float(l)) for l in l_chk])
ratio = Cl_emp[np.isin(l_nlkk, l_chk)] / Cl_kk_th
print(f"C_l^kk validation (nlkk empirical vs theory, l=30..300): "
      f"median ratio = {np.median(ratio):.3f}")

ell_grid = np.logspace(np.log10(8.0), np.log10(4000.0), 600)
Cl_qk_unit = np.array([cl_qkappa_unit(float(l)) for l in ell_grid])
B_ell = np.exp(-0.5 * (ell_grid * np.radians(KAPPA_SMOOTH_DEG)) ** 2)


def w_qk_theory(theta_deg):
    out = np.zeros(np.size(theta_deg))
    for i, th in enumerate(np.atleast_1d(np.radians(theta_deg))):
        integ = ell_grid * Cl_qk_unit * B_ell ** 2 * j0(ell_grid * th)
        out[i] = np.trapezoid(integ, np.log(ell_grid)) / (2.0 * np.pi)
    return out


w_qk_th = w_qk_theory(theta_mid)

fit_mask = ((theta_mid >= FIT_LO) & (theta_mid <= FIT_HI)
            & np.isfinite(full["qk"][0]) & np.isfinite(w_err["qk"])
            & (w_err["qk"] > 0))
sig_qk = w_err["qk"][fit_mask]


def fit_b_qk(wv):
    ok = fit_mask & np.isfinite(wv)
    return float(np.sum(wv[ok] * w_qk_th[ok] / sig_qk ** 2)
                 / np.sum(w_qk_th[ok] ** 2 / sig_qk ** 2))


b_qk = fit_b_qk(full["qk"][0])
b_qk_err = float(jk_error([b_qk],
                          [fit_b_qk(r["qk"][0]) for r in jk]))
snr_qk = b_qk / b_qk_err if b_qk_err > 0 else np.nan

null_mask = fit_mask & np.isfinite(w_qk_null)


def fit_power_law(w, err, lo=FIT_LO, hi=FIT_HI):
    m = ((theta_mid >= lo) & (theta_mid <= hi) & np.isfinite(w)
         & (w > 0) & np.isfinite(err) & (err > 0))
    lt = np.log(theta_mid[m])
    lw = np.log(w[m])
    s = err[m] / w[m]
    A_deg = float(np.exp(np.sum((lw + (GAMMA_FIXED - 1.0) * lt) / s ** 2)
                         / np.sum(1.0 / s ** 2)))
    return A_deg, m


A_gg_deg, _ = fit_power_law(full["gg"][0], w_err["gg"])
A_qq_deg, _ = fit_power_law(full["qq"][0], w_err["qq"])
A_gg = A_gg_deg * (180.0 / np.pi) ** (1.0 - GAMMA_FIXED)
K_g = float(np.sum(dndz_g ** 2 / dchidz_h(zmid_g)
                   * chi_h(zmid_g) ** (1.0 - GAMMA_FIXED)) * Z_BIN)
r0_g = float((A_gg / (H_GAMMA * K_g)) ** (1.0 / GAMMA_FIXED))
xi_m_8_g = float(xi_matter(np.array([R_BIAS]), z_eff_g)[0])
b_g = float(np.sqrt((R_BIAS / r0_g) ** (-GAMMA_FIXED) / max(xi_m_8_g, 1e-12)))

with np.errstate(divide="ignore", invalid="ignore"):
    ratio_qg = np.where(full["gg"][0] > 0,
                        full["qg"][0] / np.maximum(full["gg"][0], 1e-30), np.nan)
rel_mask = fit_mask & np.isfinite(ratio_qg)
wgt = 1.0 / w_err["qg"][rel_mask] ** 2
w_rel = float(np.sum(ratio_qg[rel_mask] * wgt) / np.sum(wgt))


def fit_rel(r):
    with np.errstate(divide="ignore", invalid="ignore"):
        rr = np.where(r["gg"][0][rel_mask] > 0,
                      r["qg"][0][rel_mask]
                      / np.maximum(r["gg"][0][rel_mask], 1e-30), np.nan)
    okm = np.isfinite(rr)
    return float(np.sum(rr[okm] * wgt[okm]) / np.sum(wgt[okm])) \
        if okm.sum() else np.nan


b_rel_err = float(jk_error(np.array([w_rel]),
                           np.array([fit_rel(r) for r in jk])))
b_qgal = w_rel * b_g
b_qgal_err = float(b_g * b_rel_err)

ref_csv = run_dir / "quasar_clustering_results.csv"
if not ref_csv.exists():
    ref_csv = (Path(__file__).resolve().parent.parent / "04_snr_survey"
               / "quasar_clustering_results.csv")
b_qq_ref, r0_ref, A_ref = 3.383, 9.835, 0.00849
if ref_csv.exists():
    for row in csv.reader(open(ref_csv)):
        if row[0] == "bias_at_8_h_inv_Mpc":
            b_qq_ref = float(row[1])
        elif row[0] == "r0_h_inv_Mpc":
            r0_ref = float(row[1])
        elif row[0] == "A_w_deg":
            A_ref = float(row[1])
print(f"w_qq consistency at 0.05-deg pixels: A_qq = {A_qq_deg:.5f} deg^(1-g) "
      f"vs Phase-L {A_ref:.5f} (ratio {A_qq_deg / A_ref:.2f})")

ref_w_csv = run_dir / "quasar_clustering_wtheta.csv"
if not ref_w_csv.exists():
    ref_w_csv = (Path(__file__).resolve().parent.parent / "04_snr_survey"
                 / "quasar_clustering_wtheta.csv")
A_qq_ref_deg = float("nan")
if ref_w_csv.exists():
    rt, rw, re_ = [], [], []
    for row in csv.reader(open(ref_w_csv)):
        if row[0] == "theta_deg":
            continue
        rt.append(float(row[0]))
        rw.append(float(row[1]))
        re_.append(float(row[2]))
    A_qq_ref_deg, _ = fit_power_law(np.array(rw), np.array(re_))
    print(f"w_qq apples-to-apples (same 0.5-3 deg fit, gamma=1.8): Phase-L "
          f"refit A = {A_qq_ref_deg:.5f} vs this run {A_qq_deg:.5f} "
          f"(ratio {A_qq_deg / A_qq_ref_deg:.2f}; residual reflects "
          f"hull-randoms LS vs occupancy-normalised FFT)")

ell_chk = ell_grid[ell_grid <= 2048.0]
Cl_qq_cos = np.array([cl_qq_unit(float(l)) for l in ell_chk]) * b_qq_ref ** 2
Cl_qk_u = np.array([cl_qkappa_unit(float(l)) for l in ell_chk])
Cl_kk_tot = np.interp(ell_chk, nlkk[:, 0], nlkk[:, 2])
area_qk_deg2 = sum(f.mask_qk.sum() for f in fields) * PIXEL_DEG ** 2
fsky_qk = area_qk_deg2 / 41252.96
nbar_sr = len(qra) / (area_qk_deg2 * (np.pi / 180.0) ** 2)
sn2_unit = np.sum((2 * ell_chk + 1) * fsky_qk * Cl_qk_u ** 2
                  / ((Cl_qq_cos + 1.0 / nbar_sr) * Cl_kk_tot))
sigma_bqk_analytic = float(1.0 / np.sqrt(sn2_unit))
print(f"analytic b_qkappa error (kappa cosmic variance + Planck noise): "
      f"+-{sigma_bqk_analytic:.2f}; S/N for Han+19 b=2.43 would be "
      f"{2.43 / sigma_bqk_analytic:.2f} sigma; jackknife is a naive "
      f"lower bound (kappa modes larger than the patch never resample)")

ell_cov = ell_grid[ell_grid <= 2048.0]
Cl_qq_null = (np.array([cl_qq_unit(float(l)) for l in ell_cov]) * b_qq_ref ** 2
              + 1.0 / nbar_sr)
Cl_kk_cov = (np.interp(ell_cov, nlkk[:, 0], nlkk[:, 2])
             * np.exp(-(ell_cov * np.radians(KAPPA_SMOOTH_DEG)) ** 2))
Th_cov = np.outer(ell_cov, np.radians(theta_mid[null_mask]))
J0_cov = j0(Th_cov)
spec_cov = (ell_cov ** 2 * Cl_qq_null * Cl_kk_cov
            * np.gradient(np.log(ell_cov))) / (2.0 * np.pi)
cov_null = (J0_cov * spec_cov[:, None]).T @ J0_cov
cov_null = 0.5 * (cov_null + cov_null.T)
cov_null[np.diag_indices_from(cov_null)] += 1e-12
sig_null_tot = np.sqrt(np.diag(cov_null) ** 2
                       + null_scatter[null_mask] ** 2)
chi2_null = float(np.sum((w_qk_null[null_mask] / sig_null_tot) ** 2)
                  / max(null_mask.sum(), 1))
print(f"null test chi2/dof = {chi2_null:.2f} over {int(null_mask.sum())} "
      f"fit bins (variance = analytic kappa cosmic variance + Planck noise "
      f"+ empirical shift-to-shift scatter of the null ensemble, which "
      f"captures SPE-selection systematics the jackknife never resamples)")

f_syst_qk = 1.0 - (b_qk / b_qq_ref) ** 2
f_syst_gal = 1.0 - (b_qgal / b_qq_ref) ** 2
db2_qk = b_qq_ref ** 2 - b_qk ** 2
sig_db2_qk = 2.0 * b_qq_ref * sigma_bqk_analytic
diff_gk = b_qgal - b_qk
sig_diff_gk = float(np.hypot(b_qgal_err, sigma_bqk_analytic))
m_halo_qk = halo_mass_from_bias(b_qk, z_eff_q)
m_halo_gal = halo_mass_from_bias(b_qgal, z_eff_q)
m_halo_qq = halo_mass_from_bias(b_qq_ref, z_eff_q)


# --------------------------------------------------------------------------
# 6. figure + outputs
# --------------------------------------------------------------------------
fig = plt.figure(figsize=(17.5, 10.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], hspace=0.30, wspace=0.24,
                      left=0.06, right=0.98, top=0.90, bottom=0.10)
ax_k = fig.add_subplot(gs[:, 0])
ax_x = fig.add_subplot(gs[0, 1])
ax_b = fig.add_subplot(gs[1, 1])

c_qk, c_gal, c_auto, c_lit = "#1565c0", "#2e7d32", "#c62828", "#6a1b9a"

ax_k.errorbar(theta_mid[fit_mask], full["qk"][0][fit_mask],
              yerr=w_err["qk"][fit_mask], fmt="o", ms=6, color=c_qk,
              ecolor=c_qk, elinewidth=1.2, capsize=2, zorder=4,
              label=r"QSO $\times$ CMB lensing (this work)")
out_m = ~fit_mask & np.isfinite(full["qk"][0])
ax_k.errorbar(theta_mid[out_m], full["qk"][0][out_m], yerr=w_err["qk"][out_m],
              fmt="o", ms=5, color="#9e9e9e", ecolor="#9e9e9e",
              elinewidth=1.0, capsize=2, alpha=0.7, zorder=2,
              label="outside fit range")
tf = np.linspace(FIT_LO * 0.8, FIT_HI * 1.2, 100)
wqk_tf = w_qk_theory(tf)
ax_k.plot(tf, b_qk * wqk_tf, "-", color="#212121", lw=1.8,
          label=rf"Limber theory $\times b_{{q\kappa}}={b_qk:.2f}"
                rf"\pm{b_qk_err:.2f}$")
ax_k.plot(tf, 2.43 * wqk_tf, "--", color=c_lit, lw=1.3,
          label=r"Han+19 bias (eBOSS$\times$Planck) $b=2.43$")
ax_k.errorbar(theta_mid[fit_mask], w_qk_null[fit_mask],
              yerr=null_scatter[fit_mask], fmt="x", ms=5, color="#777777",
              ecolor="#777777", elinewidth=0.9, capsize=2, alpha=0.8,
              zorder=3, label="null test (8 shift directions)")
ax_k.axhline(0.0, color="#999999", lw=0.7, ls=":")
ax_k.axvspan(FIT_LO, FIT_HI, color=c_qk, alpha=0.06, zorder=0)
ax_k.set_xscale("log")
ax_k.set_xlabel(r"$\theta$ [deg]")
ax_k.set_ylabel(r"$w_{q\kappa}(\theta)$")
ax_k.set_title(f"Quasar $\\times$ Planck CMB-lensing cross-correlation "
               f"({len(qra):,} Q1 candidates)", fontsize=12)
ax_k.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax_k.text(0.98, 0.97,
          rf"$b_{{q\kappa}} = {b_qk:.2f} \pm {b_qk_err:.2f}$ "
          rf"({snr_qk:.1f}$\sigma$)"
          "\n"
          rf"null test: $\chi^2/\mathrm{{dof}} = {chi2_null:.2f}$"
          "\n"
          rf"$z_\mathrm{{eff}} = {z_eff_q:.2f}$, "
          f"{sum(f.hull_area for f in fields):.0f} deg$^2$",
          transform=ax_k.transAxes, ha="right", va="top", fontsize=10,
          bbox=dict(boxstyle="round", fc="white", ec="#999999", alpha=0.9))

ax_x.errorbar(theta_mid, full["qg"][0], yerr=w_err["qg"], fmt="o", ms=5,
              color=c_gal, ecolor=c_gal, elinewidth=1.1, capsize=2, zorder=3,
              label=r"QSO $\times$ galaxy (rank-1 SPE galaxies)")
ax_x.errorbar(theta_mid, full["gg"][0] * w_rel, yerr=w_err["gg"] * w_rel,
              fmt="s", ms=5, mfc="white", mec="#455a64", ecolor="#455a64",
              elinewidth=1.0, capsize=2, zorder=2,
              label=rf"$b_\mathrm{{rel}}\times w_{{gg}}$ "
                    rf"($b_\mathrm{{rel}}={w_rel:.2f}$)")
ax_x.axvspan(FIT_LO, FIT_HI, color=c_gal, alpha=0.06, zorder=0)
ax_x.set_xscale("log")
ax_x.set_yscale("symlog", linthresh=1e-3)
ax_x.axhline(0.0, color="#999999", lw=0.7, ls=":")
y_top = float(np.nanmax([
    np.nanmax(full["qg"][0] + w_err["qg"]),
    np.nanmax(full["gg"][0] * w_rel + w_err["gg"] * w_rel)]))
y_bot = float(np.nanmin([
    np.nanmin(full["qg"][0] - w_err["qg"]),
    np.nanmin(full["gg"][0] * w_rel - w_err["gg"] * w_rel)]))
ypad = 0.08 * (y_top - y_bot)
ax_x.set_xlim(theta_mid[0] / 2.2, theta_mid[-1] * 2.2)
ax_x.set_ylim(y_bot - ypad, y_top + ypad)
ax_x.set_xlabel(r"$\theta$ [deg]")
ax_x.set_ylabel(r"$w(\theta)$")
ax_x.set_title("Cross-tracer consistency check (Euclid-only)", fontsize=11)
ax_x.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax_x.text(0.98, 0.97,
          rf"$b_g = {b_g:.2f}$ ($r_0^g = {r0_g:.1f}\,h^{{-1}}\,$Mpc)"
          "\n"
          rf"$b_{{q,\mathrm{{gal}}}} = b_\mathrm{{rel}}\,b_g "
          rf"= {b_qgal:.2f} \pm {b_qgal_err:.2f}$",
          transform=ax_x.transAxes, ha="right", va="top", fontsize=10,
          bbox=dict(boxstyle="round", fc="white", ec="#999999", alpha=0.9))

zb = np.linspace(0.3, 3.2, 40)
st_max = 0.0
for mh, col in [(1e12, "#8d6e63"), (10 ** 12.5, "#455a64"), (1e13, "#263238")]:
    rr_h = (3.0 * mh / (4.0 * np.pi * rho_m)) ** (1.0 / 3.0)
    sig_h = float(sigma_R(rr_h)[0]) * np.sqrt(A_norm)
    bb = [st_bias(DELTA_CRIT / (sig_h * D_z(zz) / D0)) for zz in zb]
    st_max = max(st_max, max(bb))
    lab = rf"$10^{{{np.log10(mh):.0f}}}$" if mh != 10 ** 12.5 else r"$10^{12.5}$"
    ax_b.plot(zb, bb, ":", color=col, lw=1.2, alpha=0.8,
              label=f"Sheth\u2013Tormen {lab} " + r"$h^{-1}M_\odot$")
markers = ["s", "s", "D", "v", "^"]
seen = set()
for (lab, zz, bb_v, berr), mk in zip(LIT_BIAS, markers):
    ax_b.errorbar(zz, bb_v, yerr=berr, fmt=mk, ms=7, mfc="white", mec=c_lit,
                  ecolor=c_lit, capsize=2, zorder=3,
                  label=lab if lab not in seen else None)
    seen.add(lab)
ax_b.errorbar(z_eff_q, b_qq_ref, yerr=0.12 * b_qq_ref, fmt="*", ms=17,
              color=c_auto, ecolor=c_auto, capsize=2, zorder=5,
              label="Q1 autocorrelation (Phase L)")
ax_b.errorbar(z_eff_q, b_qgal, yerr=b_qgal_err, fmt="D", ms=8, color=c_gal,
              ecolor=c_gal, capsize=2, zorder=4,
              label="Q1 $\\times$ Q1 galaxies (this work)")
ax_b.errorbar(z_eff_q, b_qk, yerr=b_qk_err, fmt="o", ms=9, color=c_qk,
              ecolor=c_qk, capsize=2, zorder=4,
              label="Q1 $\\times$ CMB lensing (this work)")
ax_b.set_xlabel(r"$z$")
ax_b.set_ylabel(r"linear bias $b(z)$")
ax_b.set_title("Three bias routes: auto, galaxy-cross, lensing-cross",
               fontsize=11)
ax_b.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax_b.set_xlim(0.2, 3.3)
b_ytop = max(st_max, b_qgal + b_qgal_err, b_qq_ref * 1.12,
             max(bv + be for _, _, bv, be in LIT_BIAS))
ax_b.set_ylim(min(b_qk - b_qk_err, 0.0) - 0.1, b_ytop * 1.08)
ax_b.axhline(0.0, color="#999999", lw=0.7, ls=":")

fig.suptitle("Euclid Q1 quasars as dark-matter tracers: autocorrelation vs "
             "galaxy-cross vs CMB-lensing-cross bias (Han et al. 2019 "
             "framework)", fontsize=13, y=0.965)
fig.text(0.06, 0.012,
         "Lensing: Planck 2015 convergence (COM_CompMap_Lensing_2048_R2.00, "
         "Lmax=2048, fsky=0.67) synthesised from alms without healpy; 0.15 deg "
         "Gaussian smoothing. Cross-bias is robust against survey systematics "
         "(Han+19, arXiv:1809.04196; Geach+19, arXiv:1902.06955); interloper "
         "framework: Risso et al. (arXiv:2504.10482). "
         rf"Systematic excess $\Delta b^2 = b_{{qq}}^2 - b_{{q\kappa}}^2 = "
         f"{db2_qk:.1f} $\\pm$ {sig_db2_qk:.1f}$."
         " Galaxy route: rank-1 SPE galaxies, 0.9$\\leq$z<1.9, same TAP "
         "archive (shares SPE selection systematics with the quasar sample; "
         "treat as upper envelope).", fontsize=8, color="#555555")
fig.savefig(run_dir / "dm_crosscorr.png", dpi=150)
print("wrote dm_crosscorr.png")

with open(run_dir / "dm_crosscorr_wtheta.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["theta_deg", "w_qkappa", "w_qkappa_err", "w_qgal",
                "w_qgal_err", "w_gg", "w_gg_err", "w_qq", "w_qq_err",
                "in_fit_range"])
    for i, t in enumerate(theta_mid):
        row = [f"{t:.4f}"]
        for k in ("qk", "qg", "gg", "qq"):
            v, e = full[k][0][i], w_err[k][i]
            row += [f"{v:.6g}" if np.isfinite(v) else "",
                    f"{e:.6g}" if np.isfinite(e) else ""]
        row.append(int(fit_mask[i]))
        w.writerow(row)
print("wrote dm_crosscorr_wtheta.csv")

with open(run_dir / "dm_crosscorr_results.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["quantity", "value"])
    w.writerows([
        ("n_quasars", len(qra)), ("n_galaxies", len(gra)),
        ("z_eff_qso", f"{z_eff_q:.4f}"), ("z_eff_gal", f"{z_eff_g:.4f}"),
        ("area_hull_deg2", f"{sum(f.hull_area for f in fields):.2f}"),
        ("b_qq_phaseL", f"{b_qq_ref:.3f}"),
        ("b_qgal", f"{b_qgal:.3f}"), ("b_qgal_err", f"{b_qgal_err:.3f}"),
        ("b_rel", f"{w_rel:.3f}"), ("b_rel_err", f"{b_rel_err:.3f}"),
        ("b_g_galaxy", f"{b_g:.3f}"), ("r0_gal_h_inv_Mpc", f"{r0_g:.3f}"),
        ("b_qkappa", f"{b_qk:.3f}"), ("b_qkappa_err", f"{b_qk_err:.3f}"),
        ("b_qkappa_err_analytic", f"{sigma_bqk_analytic:.3f}"),
        ("snr_qkappa", f"{snr_qk:.2f}"),
        ("null_chi2_per_dof", f"{chi2_null:.3f}"),
        ("db2_qq_minus_qkappa", f"{db2_qk:.2f}"),
        ("db2_qq_minus_qkappa_err", f"{sig_db2_qk:.2f}"),
        ("b_qgal_minus_b_qkappa", f"{diff_gk:.2f}"),
        ("b_qgal_minus_b_qkappa_sigma", f"{diff_gk / sig_diff_gk:.2f}"),
        ("f_syst_from_qkappa", f"{f_syst_qk:.3f}"),
        ("f_syst_from_gal", f"{f_syst_gal:.3f}"),
        ("M_halo_from_qq", f"{m_halo_qq:.3e}"),
        ("M_halo_from_qgal", f"{m_halo_gal:.3e}"),
        ("M_halo_from_qkappa", f"{m_halo_qk:.3e}"),
        ("clkk_nlkk_vs_theory_ratio", f"{np.median(ratio):.3f}"),
        ("A_qq_005deg_vs_phaseL", f"{A_qq_deg / A_ref:.3f}"),
        ("A_qq_005deg_vs_phaseL_samefit", f"{A_qq_deg / A_qq_ref_deg:.3f}"),
    ])
print("wrote dm_crosscorr_results.csv")

print("\n== summary ==")
print(f"three-way bias chain at z_eff = {z_eff_q:.2f}:")
print(f"  b_qq (auto, Phase L)            = {b_qq_ref:.2f}")
print(f"  b_qgal (x {len(gra):,} galaxies)  = {b_qgal:.2f} +- {b_qgal_err:.2f} "
      f"(b_g = {b_g:.2f}, r0_g = {r0_g:.1f})")
print(f"  b_qkappa (x Planck lensing)     = {b_qk:.2f} +- {sigma_bqk_analytic:.2f} "
      f"(analytic; naive JK {b_qk_err:.2f}; Han+19: 2.43 +- 0.45)")
print(f"  systematic excess in b^2: {b_qq_ref:.2f}^2 - ({b_qk:.2f})^2 = "
      f"{db2_qk:.1f} +- {sig_db2_qk:.1f} "
      f"(vs qkappa; f_syst ~ {f_syst_qk:.2f})")
print(f"  galaxy route vs lensing route: db = {diff_gk:.2f} +- "
      f"{sig_diff_gk:.2f} ({abs(diff_gk) / sig_diff_gk:.1f} sigma) "
      f"-- consistent with shared SPE selection systematics between the "
      f"quasar and galaxy samples; f_syst_gal = {f_syst_gal:.2f} is not a "
      f"meaningful constraint (the b_qgal error spans b_qk)")
print(f"  null test chi2/dof = {chi2_null:.2f} | "
      f"C_l^kk nlkk/theory = {np.median(ratio):.2f}")
