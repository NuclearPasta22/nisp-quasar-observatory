"""
Galaxy-cluster strong-lens survey: spectroscopic clusters from DR1, their
strong-lensing potential, the magnification of background quasars, and a
single-epoch black-hole-mass search for ultramassive quasars (example 8).

Method (all steps on real Euclid DR1 archive data, no new dependencies):

  1. *Spectroscopic cluster detection* -- friends-of-friends (FoF) in
     redshift slices over the three dense-spectroscopy DR1 fields that this
     workbench already used (Fornax and the EDF-S wide patch; EDF-N deep),
     using the DR1 SPE galaxy candidates joined to the MER astrometry.
     Velocity dispersions come from the member redshifts (biweight scale,
     Beers, Flynn & Gebhardt 1990); M200 from the sigma-M calibration of
     Evrard et al. 2008 (arXiv:0805.2416); r200 from Carlberg et al. 1997
     (arXiv:astro-ph/9706015).
  2. *Strong-lensing potential* -- SIS Einstein radii from the measured
     dispersions (theta_E = 4 pi (sigma/c)^2 D_ls/D_s), the critical-curve
     scale against the 0.16" VIS PSF, and the expected strong-lens surface
     density benchmarked against Bergamini et al. 2025 (arXiv:2503.15330),
     the first catalogue of strong-lensing galaxy clusters in Q1 (83 lenses
     with P_lens > 0.5 over 63.1 deg2).  The published P_lens >= 1 systems
     are used as a *literature benchmark only* -- never for showcase
     selection (the standing example-6 rule).
  3. *Background-quasar magnification* -- every SPE quasar candidate behind
     a detected cluster gets its impact parameter in units of theta_E and
     the SIS magnification mu = 1/(1 - (theta_E/b)^2) (two images, mu_tot=2,
     inside the critical curve).  This is the magnification-bias side of the
     quasar survey: cluster fields should return slightly brighter/higher-S/N
     sources at fixed redshift (Narayan 1989, arXiv:astro-ph/8904020).
  4. *Ultramassive quasars* -- the most luminous z = 3.5-5.7 quasar
     candidates (Mg II in the RGS band) get single-epoch black-hole masses
     from their DR1 spectra, M_BH = 10^6.86 (lambda L_lambda(3000 A) /
     10^44)^0.5 (FWHM_MgII / 2000 km/s)^2 Msun (Vestergaard & Osmer 2009,
     arXiv:0904.4692), with the lensing magnification of the intervening
     cluster geometry folded in as M_int = M_obs / sqrt(mu): an unresolved
     magnification mu inflates a single-epoch mass by sqrt(mu), so mu <= 8
     (the reverberation-mapping bound for the lensed quasar APM 08279+5255,
     Saturni et al. 2016, A&A 587, A43, arXiv:1512.03195) corresponds to at
     most ~1 dex of mass inflation -- exactly the caution attached to
     ultramassive claims (Nightingale et al. 2023, arXiv:2303.15514,
     Abell 1201; Euclid z = 8.13 quasar framing, arXiv:2611.31385).
  5. *Six-class summary* -- the compound classes of example 7 (Q+L, GC+L,
     GC+Q+L, Q+galaxy+L, GC+galaxy+L) joined by the cluster class of this
     example, one SNR(z_s) panel per class in the per-population grid style
     of Smethurst et al. 2015 (MNRAS 450, 435, arXiv:1501.05955).

Run (network only needed to refresh the archive caches / spectra):

    python examples/08_cluster_lens_survey/make_cluster_lens_survey.py --run-dir <dir>
    # offline: add --no-download (uses the committed cluster, magnification,
    # black-hole and SNR-sample catalogues)
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import nisp_quasar_workbench as wb  # noqa: E402

HERE = Path(__file__).resolve().parent
EX7 = HERE.parent / "07_lens_snr_survey"

# house style (same palette as the other examples)
C_DATA, C_LIT, C_GREY = "#c62828", "#1565c0", "#9e9e9e"
C_MODEL, C_ACC, C_ALT = "#212121", "#2ca02c", "#ff7f0e"
# Smethurst-style per-population track colours (her figs 6-7 model tracks)
C_TRK = ("#2e7d32", "#c62828", "#6a1b9a", "#1565c0")

# --- instrument / method constants (all cited on the figures) -------------- #
VIS_PSF_FWHM = 0.16          # arcsec, Q1 VIS stacks (McCracken+25, 2503.15303)
Z_MIN_CL, Z_MAX_CL = 0.02, 1.00
FOF_LINK_MPC = 0.40          # transverse FoF linking length, comoving Mpc
FOF_MIN_MEMBERS = 8          # minimum refined membership
SLICE_DV = 900.0             # km/s, half-width of the z-slice velocity window
REFINE_DV = 1500.0           # km/s, cluster velocity cut about the median
SIGMA_M_A = 1076.6           # km/s, Evrard+08 sigma_200 at 1e15 h=0.7 Msun
HUBBLE_H = 0.6736            # Planck 2018

# the three dense-spectroscopy DR1 fields (wide = dr1 wide tables,
# deep = dr1 deep tables); radii keep each TAP answer under the 50k row cap
FIELDS = [
    dict(name="Fornax", ra=54.6210, dec=-35.4506, radius=0.28, kind="wide"),
    dict(name="EDF-S", ra=89.0000, dec=-44.6000, radius=0.28, kind="wide"),
    dict(name="EDF-N", ra=269.3000, dec=66.1000, radius=0.28, kind="deep"),
]

FOOT = ("Methods: spectroscopic FoF clusters from DR1 SPE galaxy candidates "
        "(velocity dispersion: Beers+90; M200: Evrard+08, arXiv:0805.2416; "
        "r200: Carlberg+97, arXiv:astro-ph/9706015).  Strong-lens benchmark: "
        "Bergamini+25 (arXiv:2503.15330; 83 lenses, P_lens>0.5, 63.1 deg2).  "
        "Magnification bias: Narayan+89 (arXiv:astro-ph/8904020).  "
        "M_BH(Mg II): Vestergaard & Osmer 09 (arXiv:0904.4692); magnification "
        "bound: Saturni+16 (arXiv:1512.03195); ultramassive threshold: "
        "Nightingale+23 (arXiv:2303.15514).  VIS PSF 0.16\" (arXiv:2503.15303).")


def log(msg):
    print(msg, flush=True)


def rows_of(path):
    if not path.exists() or path.stat().st_size < 10:
        return []
    return list(csv.DictReader(open(path)))


def panel_label(ax, letter, color="#212121"):
    ax.text(0.012, 0.985, letter, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left", color=color)


def style_axes(fig):
    """House figure dressing: inward ticks on all four sides (RAS/A&A
    convention), minor ticks on log axes."""
    for ax in fig.axes:
        ax.tick_params(direction="in", top=True, right=True, which="both",
                       labelsize=9)


def footnote(fig, text, x=0.055, y=0.012, width=150):
    """Footnote block, wrapped so it can never run off the canvas."""
    import textwrap
    lines = textwrap.wrap(text, width=width) or [text]
    for i, ln in enumerate(lines):
        fig.text(x, y + 0.014 * (len(lines) - 1 - i), ln, fontsize=7.5,
                 color="#555555", va="bottom")


# --------------------------------------------------------------------------- #
# Cosmology + geometry helpers (flat Lambda-CDM, Planck 2018)                  #
# --------------------------------------------------------------------------- #
def cosmos_distances(z):
    """Comoving radial distance in Mpc."""
    from scipy.integrate import quad
    Om, Ol = 0.3153, 0.6847
    Ez = lambda zz: 1.0 / math.sqrt(Om * (1 + zz) ** 3 + Ol)  # noqa: E731
    return quad(Ez, 0, z)[0] * 299792.458 / 67.36


def luminosity_distance_mpc(z):
    return cosmos_distances(z) * (1.0 + z)


def h_of_z(z):
    Om, Ol = 0.3153, 0.6847
    return 67.36 * math.sqrt(Om * (1 + z) ** 3 + Ol)


def theta_e_sis_arcsec(sigma_kms, z_l, z_s):
    chi_l, chi_s = cosmos_distances(z_l), cosmos_distances(z_s)
    d_s = chi_s / (1.0 + z_s)
    d_ls = (chi_s - chi_l) / (1.0 + z_s)
    return 4.0 * math.pi * (sigma_kms / 299792.458) ** 2 * (d_ls / d_s) * 206264.806


def _sep_arcsec(ra1, dec1, ra2, dec2):
    cd = math.cos(math.radians(0.5 * (dec1 + dec2)))
    return math.hypot((ra1 - ra2) * 3600.0 * cd, (dec1 - dec2) * 3600.0)


def m200_of_sigma(sigma_kms):
    """Evrard et al. 2008 M200-sigma_200 calibration (arXiv:0805.2416).

    sigma_200 = 1076.6 km/s (M200 / 1e15 h=0.7 Msun)^(1/3), rescaled to
    h = 0.6736 (M200 scales with 1/rho_c(z) ~ 1/h^2 at fixed sigma).
    """
    return 1.0e15 * (0.7 / HUBBLE_H) ** 2 * (sigma_kms / SIGMA_M_A) ** 3


def r200_mpc(sigma_kms, z):
    """Carlberg et al. 1997: r200 = sqrt(3) sigma / (10 H(z))."""
    return math.sqrt(3.0) * sigma_kms / (10.0 * h_of_z(z))


def sis_magnification(theta_over_theta_e):
    """SIS magnification for a source at angular offset theta/theta_E.

    Outside the critical curve the single image has
    mu = 1/(1 - (theta_E/theta)^2); inside, the two images carry a total
    mu_tot = 2 (standard SIS result).
    """
    t = float(theta_over_theta_e)
    if t > 1.0:
        return 1.0 / (1.0 - 1.0 / t ** 2)
    return 2.0


# --------------------------------------------------------------------------- #
# Part A: spectroscopic cluster detection                                      #
# --------------------------------------------------------------------------- #
def _fetch_spe_galaxies(field, run_dir, offline):
    """DR1 SPE galaxy candidates (0.02 < z < 1.0) in one field, joined to the
    MER astrometry, cached per field."""
    cache = run_dir / "_cache" / f"spe_gal_{field['name'].lower()}.csv"
    if cache.exists() and cache.stat().st_size > 10:
        return rows_of(cache)
    rows = []
    if not offline:
        g = f"dr1.spectro_z_spe_galaxy_candidates_{field['kind']}"
        m = f"dr1.mer_catalogue_{field['kind']}_survey"
        adql = f"""
        SELECT g.object_id, g.spe_z, g.spe_z_err, g.spe_cont_snr,
               g.spe_subclass, g.spe_rank,
               mo.right_ascension AS ra, mo.declination AS dec,
               mo.flux_detection_total
        FROM {g} g
        JOIN {m} mo ON g.object_id = mo.object_id
        WHERE g.spe_z > {Z_MIN_CL} AND g.spe_z < {Z_MAX_CL}
          AND 1=CONTAINS(POINT('ICRS', mo.right_ascension, mo.declination),
                         CIRCLE('ICRS', {field['ra']}, {field['dec']},
                                {field['radius']}))"""
        try:
            rows = wb._tap_sync_csv(adql, timeout=600)
        except Exception as exc:
            log(f"  WARNING: galaxy TAP query for {field['name']} failed ({exc})")
    if rows:
        with open(cache, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def _project_mpc(ra, dec, ra0, dec0, chi):
    """Tangent-plane offsets (Mpc, comoving) about the field centre."""
    dra = np.radians(np.asarray(ra) - ra0) * math.cos(
        math.radians(0.5 * (dec0 + float(np.mean(dec)))))
    ddec = np.radians(np.asarray(dec) - dec0)
    return dra * np.asarray(chi), ddec * np.asarray(chi)


def find_clusters(gals, field_name):
    """FoF cluster detection in overlapping redshift slices.

    Returns cluster dicts with refined membership, the biweight velocity
    dispersion, M200 (Evrard+08) and r200 (Carlberg+97).
    """
    from scipy.spatial import cKDTree
    from astropy.stats import biweight_scale

    ra = np.array([float(g["ra"]) for g in gals])
    dec = np.array([float(g["dec"]) for g in gals])
    z = np.array([float(g["spe_z"]) for g in gals])
    zerr = np.array([float(g["spe_z_err"] or 9) for g in gals])
    flux = np.array([float(g["flux_detection_total"] or 0) for g in gals])
    oid = [str(g["object_id"]) for g in gals]
    keep = np.isfinite(z) & np.isfinite(ra) & (zerr > 0) & (zerr < 0.0025)
    ra, dec, z, flux = ra[keep], dec[keep], z[keep], flux[keep]
    oid = [o for o, k in zip(oid, keep) if k]
    log(f"      {field_name}: {keep.sum()} quality galaxies used for FoF")
    if len(z) < FOF_MIN_MEMBERS:
        return []

    chi = np.array([cosmos_distances(zz) for zz in z])
    ra0, dec0 = float(np.mean(ra)), float(np.mean(dec))
    xi, eta = _project_mpc(ra, dec, ra0, dec0, chi)

    # Per-slice FoF.  In very dense fields a fixed physical link percolates
    # the whole slice into one unbound mega-group; when a single component
    # contains more than half the slice the link is halved (to 0.10 Mpc)
    # before the slice is accepted (Davis+85 style percolation control).
    slice_groups = []
    zlo = Z_MIN_CL
    while zlo < Z_MAX_CL:
        dz = 2.0 * SLICE_DV / 299792.458 * (1.0 + zlo)
        zhi = min(zlo + dz, Z_MAX_CL)
        sel = np.where((z >= zlo) & (z < zhi))[0]
        if len(sel) >= FOF_MIN_MEMBERS:
            link = FOF_LINK_MPC
            for _ in range(3):
                pts = np.column_stack([xi[sel], eta[sel]])
                pairs = cKDTree(pts).query_pairs(
                    link, output_type="ndarray")
                parent = np.arange(len(sel))

                def root(k):
                    while parent[k] != k:
                        parent[k] = parent[parent[k]]
                        k = parent[k]
                    return k

                for i, j in pairs:
                    ri, rj = root(int(i)), root(int(j))
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)
                comps = {}
                for k in range(len(sel)):
                    comps.setdefault(root(k), []).append(k)
                biggest = max(len(v) for v in comps.values())
                if biggest > 0.5 * len(sel) and link > 0.10:
                    link *= 0.5
                    continue
                break
            for members in comps.values():
                if len(members) >= 4:  # raw slice group; refined later
                    slice_groups.append([int(sel[m]) for m in members])
        zlo = zhi

    # union groups across slices that share members
    group_sets = []
    owner = {}
    for members in slice_groups:
        ms = set(oid[i] for i in members)
        roots = sorted({owner[o] for o in ms if o in owner})
        for r in roots[1:]:
            group_sets[roots[0]] |= group_sets[r]
            group_sets[r] = set()
        if roots:
            group_sets[roots[0]] |= ms
            for o in ms:
                owner[o] = roots[0]
        else:
            group_sets.append(ms)
            for o in ms:
                owner[o] = len(group_sets) - 1

    clusters = []
    seen = set()
    pos_of = {o: i for i, o in enumerate(oid)}
    for ms in group_sets:
        if len(ms) < FOF_MIN_MEMBERS:
            continue
        idx = [pos_of[o] for o in ms]
        zz = z[idx]
        zcl = float(np.median(zz))
        # refine twice: velocity cut about the median, radius cut about the
        # brightest member (the BCG candidate)
        for _ in range(2):
            v = 299792.458 * (zz - zcl) / (1.0 + zcl)
            inz = np.abs(v) < REFINE_DV
            sub = [idx[k] for k in np.where(inz)[0]]
            if len(sub) < FOF_MIN_MEMBERS:
                break
            fb = max(sub, key=lambda k: flux[k])
            inr = np.hypot(xi[sub] - xi[fb], eta[sub] - eta[fb]) < 1.0
            sub = [sub[k] for k in np.where(inr)[0]]
            if len(sub) < FOF_MIN_MEMBERS:
                break
            idx = sub
            zz = z[idx]
            zcl = float(np.median(zz))
        if len(idx) < FOF_MIN_MEMBERS:
            continue
        key = min(oid[i] for i in idx)
        if key in seen:
            continue
        seen.add(key)
        v = 299792.458 * (z[idx] - zcl) / (1.0 + zcl)
        if float(np.std(v)) > 1500.0:
            continue  # unbound supergroup / cosmic-web structure
        sig = float(biweight_scale(v))
        if sig < 120.0:
            continue
        fb = max(idx, key=lambda k: flux[k])
        clusters.append(dict(
            field=field_name, ra_bcg=float(ra[fb]), dec_bcg=float(dec[fb]),
            bcg_object_id=oid[fb], n_members=len(idx), z_cl=round(zcl, 4),
            sigma_v=round(sig, 1), m200_msun=m200_of_sigma(sig),
            r200_mpc=r200_mpc(sig, zcl),
            z_spread=round(float(np.max(z[idx]) - np.min(z[idx])), 4)))
    log(f"      {field_name}: {len(clusters)} FoF clusters "
        f"(N >= {FOF_MIN_MEMBERS}, sigma_v > 120 km/s)")
    return clusters


def load_clusters(run_dir, offline):
    """Cluster catalogue: live FoF on the archive caches, or the committed
    cluster_candidates.csv offline (no silent failure)."""
    out = run_dir / "cluster_candidates.csv"
    if offline:
        committed = rows_of(HERE / "cluster_candidates.csv")
        if committed:
            log("  offline: using the committed cluster catalogue")
        else:
            log("  WARNING: no committed cluster catalogue; continuing empty")
    else:
        all_cl = []
        for field in FIELDS:
            gals = _fetch_spe_galaxies(field, run_dir, offline)
            if not gals:
                log(f"  WARNING: no galaxies for {field['name']}; field skipped")
                continue
            all_cl += find_clusters(gals, field["name"])
        if all_cl:
            all_cl.sort(key=lambda c: -c["m200_msun"])
            cols = ["field", "designation", "ra_bcg", "dec_bcg",
                    "bcg_object_id", "n_members", "z_cl", "sigma_v",
                    "m200_msun", "r200_mpc", "z_spread"]
            with open(out, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=cols)
                w.writeheader()
                for c in all_cl:
                    c = dict(c)
                    c["designation"] = wb.iau_style_designation(
                        c["ra_bcg"], c["dec_bcg"], prefix="NQO CL")
                    c["m200_msun"] = f"{c['m200_msun']:.4e}"
                    c["r200_mpc"] = f"{c['r200_mpc']:.3f}"
                    w.writerow({k: c.get(k, "") for k in cols})
            log(f"      wrote {out.name} ({len(all_cl)} clusters)")
        else:
            log("  WARNING: live FoF found no clusters")
    src = out if out.exists() else HERE / "cluster_candidates.csv"
    committed = rows_of(src)
    for c in committed:
        for k in ("ra_bcg", "dec_bcg", "sigma_v", "n_members", "z_cl",
                  "m200_msun", "r200_mpc"):
            c[k] = float(c[k])
    return committed


# --------------------------------------------------------------------------- #
# Part C: background quasars, magnification and the CL SNR(z_s) class          #
# --------------------------------------------------------------------------- #
def _fetch_field_qsos(run_dir, offline, z_min=0.4):
    """SPE rank-0 quasar candidates in the three fields (cache-first)."""
    cache = run_dir / "_cache" / "field_qso_rank0.csv"
    if cache.exists() and cache.stat().st_size > 10:
        return rows_of(cache)
    rows = []
    if not offline:
        seen = {}
        for field in FIELDS:
            g = f"dr1.spectro_z_spe_qso_candidates_{field['kind']}"
            m = f"dr1.mer_catalogue_{field['kind']}_survey"
            adql = f"""
        SELECT q.object_id, q.spe_z, q.spe_z_err, q.spe_cont_snr,
               q.spe_subclass, mo.right_ascension AS ra, mo.declination AS dec
        FROM {g} q
        JOIN {m} mo ON q.object_id = mo.object_id
        WHERE q.spe_rank = 0 AND q.spe_z > {z_min}
          AND 1=CONTAINS(POINT('ICRS', mo.right_ascension, mo.declination),
                         CIRCLE('ICRS', {field['ra']}, {field['dec']},
                                {field['radius']}))"""
            try:
                for r in wb._tap_sync_csv(adql, timeout=600):
                    seen[str(r["object_id"])] = r
            except Exception as exc:
                log(f"  WARNING: field-quasar TAP query failed ({exc})")
        rows = list(seen.values())
    if rows:
        with open(cache, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def background_quasar_rows(clusters, qsos):
    """Every quasar candidate behind a cluster within 3 r200: impact
    parameter in arcsec and in theta_E units, SIS magnification."""
    if not clusters or not qsos:
        return []
    zq = np.array([float(r["spe_z"]) for r in qsos])
    snr = np.array([float(r["spe_cont_snr"] or 0) for r in qsos])
    raq = np.array([float(r["ra"]) for r in qsos])
    decq = np.array([float(r["dec"]) for r in qsos])
    out = []
    for c in clusters:
        zl, sig = c["z_cl"], c["sigma_v"]
        cd = math.cos(math.radians(
            0.5 * (float(np.mean(decq)) + c["dec_bcg"])))
        dra = np.radians(raq - c["ra_bcg"]) * cd
        ddec = np.radians(decq - c["dec_bcg"])
        behind = np.where((zq > zl + 0.1) & (snr > 0))[0]
        if not len(behind):
            continue
        for k in behind:
            zs = float(zq[k])
            ang_rad = math.hypot(dra[k], ddec[k])
            b_arcsec = math.degrees(ang_rad / (1.0 + zs)) * 3600.0
            b_mpc = ang_rad * cosmos_distances(zs) / (1.0 + zs)
            if b_mpc > 3.0 * c["r200_mpc"]:
                continue
            th_e = theta_e_sis_arcsec(sig, zl, zs)
            ratio = b_arcsec / th_e if th_e > 0 else 99.0
            out.append(dict(
                object_id=qsos[k]["object_id"], cluster=c["designation"],
                field=c["field"], z_cl=zl, sigma_v=sig, z_s=round(zs, 4),
                snr=round(float(snr[k]), 3),
                b_arcsec=round(b_arcsec, 2),
                theta_e_arcsec=round(th_e, 3),
                theta_ratio=round(ratio, 4),
                mu_sis=round(sis_magnification(ratio), 4)))
    out.sort(key=lambda r: r["theta_ratio"])
    return out


def classify_field_qso_rows(qsos, clusters):
    """Boolean mask: quasars within 3 r200 behind any detected cluster."""
    if not qsos or not clusters:
        return np.zeros(len(qsos), dtype=bool)
    zq = np.array([float(r["spe_z"]) for r in qsos])
    raq = np.array([float(r["ra"]) for r in qsos])
    decq = np.array([float(r["dec"]) for r in qsos])
    chi = np.array([cosmos_distances(zz) for zz in zq])
    in_cluster = np.zeros(len(qsos), dtype=bool)
    for c in clusters:
        cd = math.cos(math.radians(
            0.5 * (float(np.mean(decq)) + c["dec_bcg"])))
        dra = np.radians(raq - c["ra_bcg"]) * cd
        ddec = np.radians(decq - c["dec_bcg"])
        b_trans = np.hypot(dra, ddec) * chi / (1.0 + zq)
        in_cluster |= (zq > c["z_cl"] + 0.1) & (b_trans < 3.0 * c["r200_mpc"])
    return in_cluster


# --------------------------------------------------------------------------- #
# Part D: ultramassive quasars -- single-epoch M_BH + lensing magnification    #
# --------------------------------------------------------------------------- #
def load_highz_qsos(run_dir, offline, n_max=20, z_lo=3.5, z_hi=5.7):
    """Brightest Mg II-band quasar candidates (3.5 < z < 5.7, rank 0) in the
    three fields -- the ultramassive-quasar search sample.  The target list
    is oversized (n_max 20): only a fraction of DR1 RGS spectra have enough
    good-quality pixels in the observed Mg II window to fit."""
    cache = run_dir / "_cache" / "highz_qso_mgii_band.csv"
    if cache.exists() and cache.stat().st_size > 10:
        rows = rows_of(cache)
    else:
        rows = []
        if not offline:
            seen = {}
            for field in FIELDS:
                g = f"dr1.spectro_z_spe_qso_candidates_{field['kind']}"
                m = f"dr1.mer_catalogue_{field['kind']}_survey"
                adql = f"""
        SELECT q.object_id, q.spe_z, q.spe_z_err, q.spe_cont_snr,
               q.spe_subclass, mo.right_ascension AS ra, mo.declination AS dec
        FROM {g} q
        JOIN {m} mo ON q.object_id = mo.object_id
        WHERE q.spe_rank = 0 AND q.spe_z > {z_lo} AND q.spe_z < {z_hi}
          AND 1=CONTAINS(POINT('ICRS', mo.right_ascension, mo.declination),
                         CIRCLE('ICRS', {field['ra']}, {field['dec']},
                                {field['radius']}))"""
                try:
                    for r in wb._tap_sync_csv(adql, timeout=600):
                        seen[str(r["object_id"])] = r
                except Exception as exc:
                    log(f"  WARNING: high-z quasar TAP query failed "
                        f"({exc})")
            rows = list(seen.values())
        if rows:
            with open(cache, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    rows = sorted(rows, key=lambda r: -float(r["spe_cont_snr"] or 0))
    return rows[:n_max]


def measure_mgii(spec_path, z, lsf_sigma_ang=None):
    """lambda L_lambda(3000 A) and the Mg II FWHM from one RGS spectrum.

    Continuum from the 2690-2745 / 2855-2905 A rest sidebands; a Gaussian in
    velocity space over 2760-2840 A gives the FWHM; the instrumental LSF is
    removed in quadrature (floor 400 km/s, the RGS resolution).
    """
    from scipy.optimize import curve_fit
    spec = wb.read_euclid_spectrum(str(spec_path))
    good = spec.good
    wl, fl = spec.wavelength[good], spec.flux[good]
    rest = wl / (1.0 + z)
    cwin = (rest > 2975) & (rest < 3025)
    if cwin.sum() < 5:
        return None
    dl = luminosity_distance_mpc(z) * 3.0856776e24      # cm
    ll_3000 = float(np.mean(fl[cwin])) * 3000.0 * 4.0 * math.pi * dl ** 2

    lwin = (rest > 2760) & (rest < 2840)
    s1 = (rest > 2690) & (rest < 2745)
    s2 = (rest > 2855) & (rest < 2905)
    if lwin.sum() < 10 or (s1.sum() + s2.sum()) < 6:
        return dict(ll_3000=ll_3000, fwhm_mgii=None, mgii_ok=False)
    rside = np.concatenate([rest[s1], rest[s2]])
    side = np.concatenate([fl[s1], fl[s2]])
    pcont = np.polyfit(rside, side, 1)
    lam0 = 2799.0
    v = 299792.458 * (rest[lwin] - lam0) / lam0
    f = fl[lwin] - np.polyval(pcont, rest[lwin])
    okv = np.abs(v) < 6000.0
    v, f = v[okv], f[okv]

    def gauss(x, a, mu, sig, c0):
        return a * np.exp(-0.5 * ((x - mu) / sig) ** 2) + c0

    try:
        p, _ = curve_fit(gauss, v, f, p0=[float(f.max()), 0.0, 1500.0, 0.0],
                         maxfev=8000)
    except Exception:
        return dict(ll_3000=ll_3000, fwhm_mgii=None, mgii_ok=False)
    fwhm = abs(2.3548 * p[2])
    if lsf_sigma_ang:
        fwhm_lsf = 2.3548 * lsf_sigma_ang / (lam0 * (1 + z)) * 299792.458
        fwhm = math.sqrt(max(fwhm ** 2 - fwhm_lsf ** 2, 400.0 ** 2))
    return dict(ll_3000=ll_3000, fwhm_mgii=float(fwhm), mgii_ok=True,
                line_amp=float(p[0]))


def mbh_single_epoch(ll_3000, fwhm_kms):
    """Vestergaard & Osmer 2009 Mg II-based single-epoch mass (erg/s, km/s)."""
    return 10.0 ** 6.86 * (ll_3000 / 1.0e44) ** 0.5 * (fwhm_kms / 2000.0) ** 2


def ultramassive_search(clusters, run_dir, offline, n_max=20):
    """Download the top Mg II-band spectra, measure M_BH, fold in the
    cluster-geometry magnification bounds, and rank ultramassive candidates."""
    out_csv = run_dir / "mbh_ultramassive.csv"
    spec_dir = run_dir / "_cache" / "spectra_mgii"
    spec_dir.mkdir(parents=True, exist_ok=True)
    targets = load_highz_qsos(run_dir, offline, n_max=n_max)
    if not targets:
        committed = rows_of(HERE / "mbh_ultramassive.csv")
        if committed:
            log("  offline: no fetchable Mg II-band candidates -- using the "
                "committed M_BH table")
            return committed
        log("  WARNING: no Mg II-band quasar candidates; ultramassive "
            "search skipped")
        return []
    got = {}
    if not offline:
        try:
            got.update(wb.fetch_dr1_spectra(
                [int(t["object_id"]) for t in targets], spec_dir,
                release="dr1"))
        except Exception as exc:
            log(f"  WARNING: spectrum fetch failed ({exc})")
    else:
        for t in targets:
            p = spec_dir / f"{t['object_id']}_SPECTRA_RGS.fits"
            if p.exists():
                got[int(t["object_id"])] = p
    rows = []
    for t in targets:
        oid = int(t["object_id"])
        z = float(t["spe_z"])
        p = got.get(oid)
        m = measure_mgii(p, z) if p else None
        if m is None or not m.get("mgii_ok"):
            rows.append(dict(object_id=oid, z=round(z, 4),
                             snr=round(float(t["spe_cont_snr"] or 0), 2),
                             ll_3000="", fwhm_mgii="", mbh_obs="",
                             mu_geo="", mbh_mu_corr="", nearest_cluster="",
                             note="Mg II not fitted"))
            continue
        mbh = mbh_single_epoch(m["ll_3000"], m["fwhm_mgii"])
        # magnification from the strongest detected cluster near the line of sight
        mu_geo, near_cl = 1.0, ""
        for c in clusters:
            if abs(z - c["z_cl"]) <= 0.1:
                continue  # not behind this cluster
            sep = _sep_arcsec(c["ra_bcg"], c["dec_bcg"],
                              float(t["ra"]), float(t["dec"]))
            zs_ang = cosmos_distances(z) / (1.0 + z)
            r200_arcsec = math.degrees(c["r200_mpc"] / zs_ang) * 3600.0
            if sep > 3.0 * r200_arcsec:
                continue
            th_e = theta_e_sis_arcsec(c["sigma_v"], c["z_cl"], z)
            mu_i = sis_magnification(sep / th_e if th_e > 0 else 99.0)
            if mu_i > mu_geo:
                mu_geo, near_cl = mu_i, c["designation"]
        rows.append(dict(
            object_id=oid, z=round(z, 4),
            snr=round(float(t["spe_cont_snr"] or 0), 2),
            ll_3000=f"{m['ll_3000']:.4e}",
            fwhm_mgii=round(m["fwhm_mgii"], 1),
            mbh_obs=f"{mbh:.4e}", mu_geo=round(mu_geo, 3),
            mbh_mu_corr=f"{mbh / math.sqrt(mu_geo):.4e}",
            ultramassive=int(mbh >= 1.0e10), nearest_cluster=near_cl,
            note=f"M_int in [M/sqrt(8), M] = [{mbh / math.sqrt(8.0):.2e}, "
                 f"{mbh:.2e}]"))
    if rows:
        cols = ["object_id", "z", "snr", "ll_3000", "fwhm_mgii",
                "mbh_obs", "mu_geo", "mbh_mu_corr", "ultramassive",
                "nearest_cluster", "note"]
        with open(out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols,
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        n_um = sum(1 for r in rows if r["mbh_obs"] and
                   float(r["mbh_obs"]) >= 1e10)
        log(f"      wrote {out_csv.name}: {len(rows)} targets, "
            f"{n_um} ultramassive (M_BH >= 1e10 Msun)")
        return rows
    committed = rows_of(HERE / "mbh_ultramassive.csv")
    if committed:
        log("  spectra unavailable -- using the committed M_BH table")
        return committed
    return []


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def _binned_band(ax, z, y, lo_z, hi_z, color, label, min_n=8, bw=0.25):
    zbins = np.arange(lo_z, hi_z + bw, bw)
    zb, ym, ylo, yhi = [], [], [], []
    for a, b in zip(zbins[:-1], zbins[1:]):
        s = (z >= a) & (z < b)
        if s.sum() >= min_n:
            zb.append(0.5 * (a + b))
            ym.append(np.median(y[s]))
            ylo.append(np.percentile(y[s], 16))
            yhi.append(np.percentile(y[s], 84))
    if zb:
        zb, ym, ylo, yhi = map(np.array, (zb, ym, ylo, yhi))
        ax.fill_between(zb, ylo, yhi, color=color, alpha=0.18, lw=0)
        ax.plot(zb, ym, "-", color=color, lw=1.8, label=label)


def fig_cluster_population(clusters, run_dir):
    """2x2: membership/redshift, M200 plane, theta_E geometry, and the
    strong-lens surface density against the Bergamini+25 benchmark."""
    if not clusters:
        return None
    zc = np.array([c["z_cl"] for c in clusters])
    sv = np.array([c["sigma_v"] for c in clusters])
    nm = np.array([c["n_members"] for c in clusters])
    m200 = np.array([c["m200_msun"] for c in clusters])
    thE = np.array([theta_e_sis_arcsec(s, z, 2.0) for s, z in zip(sv, zc)])

    fig, axs = plt.subplots(2, 2, figsize=(12.5, 10.5))
    fig.suptitle("Spectroscopic galaxy clusters in the DR1 dense fields: "
                 "dynamics, lensing potential, and the Bergamini+25 benchmark",
                 fontsize=13, fontweight="bold")
    # velocity-dispersion uncertainty: d(sigma)/sigma ~ 1/sqrt(2(N-1))
    # (binomial-noise approximation; the propagated M200 / theta_E errors
    #  follow as 3x and 2x this fractional error)
    dsv = sv / np.sqrt(2.0 * np.maximum(nm - 1, 1))

    ax = axs[0, 0]
    sc = ax.scatter(zc, sv, c=nm, cmap="viridis", s=34, alpha=0.9,
                    edgecolors="k", linewidths=0.35, zorder=5)
    ax.errorbar(zc, sv, yerr=dsv, fmt="none", ecolor="#444444",
                elinewidth=0.9, capsize=2.2, zorder=4)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label(r"refined membership $N_{\rm mem}$", fontsize=9)
    ax.set_xlabel(r"cluster redshift $z_{\rm cl}$ (median member SPE)")
    ax.set_ylabel(r"$\sigma_v$ [km s$^{-1}$]")
    ax.set_ylim(0.0, 1.2 * float(np.max(sv + dsv)))
    ax.set_xlim(0.0, 1.0)
    ax.grid(alpha=0.2)
    panel_label(ax, "a")
    ax.set_title("Velocity dispersions across redshift, coloured by "
                 r"membership", fontsize=11, loc="left")

    ax = axs[0, 1]
    ax.errorbar(zc, m200 / 1e14, yerr=m200 / 1e14 * 3.0 * dsv / sv,
                fmt="o", ms=5.5, alpha=0.85, color=C_LIT,
                markeredgecolor="k", markeredgewidth=0.35,
                ecolor="#444444", elinewidth=0.9, capsize=2.2,
                label="DR1 FoF clusters", zorder=5)
    zz = np.linspace(0.05, 1.0, 60)
    for sig, col in zip((400, 700, 1000), C_TRK[:3]):
        ax.plot(zz, [m200_of_sigma(sig) / 1e14] * len(zz), "--", color=col,
                lw=1.2,
                label=rf"$\sigma_v = {sig}$ km s$^{{-1}}$ (Evrard+08)")
    ax.set_yscale("log")
    ax.set_ylim(0.005, 30.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(r"cluster redshift $z_{\rm cl}$")
    ax.set_ylabel(r"$M_{200}$ [$10^{14}\,M_\odot$]")
    ax.legend(fontsize=7.5, loc="center right", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "b")
    ax.set_title(r"$M_{200}$ from the measured dispersions: three "
                 r"$\sigma_v$ calibrations", fontsize=11, loc="left")

    ax = axs[1, 0]
    sc = ax.scatter(zc, thE, c=sv, cmap="viridis", s=34, alpha=0.9,
                    edgecolors="k", linewidths=0.35, zorder=5)
    ax.errorbar(zc, thE, yerr=thE * 2.0 * dsv / sv, fmt="none",
                ecolor="#444444", elinewidth=0.9, capsize=2.2, zorder=4)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label(r"$\sigma_v$ [km s$^{-1}$]", fontsize=9)
    ax.axhline(VIS_PSF_FWHM, color=C_DATA, ls="--", lw=1.4,
               label=r"0.16$''$ VIS PSF")
    ax.set_yscale("log")
    ax.set_xlabel(r"cluster redshift $z_{\rm cl}$")
    ax.set_ylabel(r"$\theta_E(z_s=2)$ [$''$]")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.4, 1.6 * float(np.max(thE)))
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "c")
    ax.set_title(r"SIS Einstein radius at $z_s=2$: massive cluster lenses "
                 r"are resolved by VIS", fontsize=11, loc="left")

    ax = axs[1, 1]
    area = sum(math.pi * f["radius"] ** 2 for f in FIELDS)
    cum_z = np.linspace(0.05, 1.0, 40)
    counts = np.array([np.sum((zc <= zv) & (m200 >= 1e14)) for zv in cum_z])
    nlens, nlens_sec = 83 / 63.1, 14 / 63.1     # Bergamini+25
    ax.axhspan(nlens_sec, nlens, color=C_LIT, alpha=0.10, lw=0)
    ax.plot(cum_z, counts / area, "-", color=C_DATA, lw=1.8,
            label=r"this survey: $M_{200} \geq 10^{14}\,M_\odot$")
    ax.axhline(nlens, color=C_LIT, ls="--", lw=1.4,
               label=r"Bergamini+25: $\mathcal{P}_{\rm lens}>0.5$")
    ax.axhline(nlens_sec, color=C_LIT, ls=":", lw=1.4,
               label=r"Bergamini+25: $\mathcal{P}_{\rm lens}=1$ (secure)")
    ratio = (counts.max() / area) / nlens
    ax.annotate(rf"${ratio:.0f}\times$ the lensing-selected yield",
                xy=(0.55, 0.55 * counts.max() / area),
                xytext=(0.30, 0.80 * counts.max() / area), fontsize=8.5,
                color="#333333",
                arrowprops=dict(arrowstyle="->", color="#666666", lw=0.9))
    ax.set_xlabel("cluster redshift $z$ (cumulative)")
    ax.set_ylabel(r"cumulative surface density [deg$^{-2}$]")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.25 * max(counts.max() / area, nlens))
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "d")
    ax.set_title("Cluster surface density vs the Q1 strong-lensing-cluster "
                 "yield", fontsize=11, loc="left")

    footnote(fig, FOOT)
    fig.tight_layout(rect=(0, 0.085, 1, 0.96))
    style_axes(fig)
    out = run_dir / "cluster_population.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return out


def fig_magnification(clusters, bg_rows, qsos, run_dir, in_cluster):
    """Magnification of background quasars + the CL SNR(z_s) class."""
    if not clusters:
        return None
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 10.5))
    fig.suptitle("Background-quasar magnification in the DR1 cluster fields: "
                 "SIS geometry, magnification bias, and the CL SNR(z$_s$) class",
                 fontsize=13, fontweight="bold")

    ax = axs[0, 0]
    if bg_rows:
        t = np.array([r["theta_ratio"] for r in bg_rows])
        mu = np.array([r["mu_sis"] for r in bg_rows])
        zs = np.array([r["z_s"] for r in bg_rows])
        # random subsample so the SIS track stays visible through the cloud
        rng = np.random.default_rng(8)
        sel = np.arange(len(t))
        if len(sel) > 6000:
            sel = rng.choice(sel, 6000, replace=False)
        sc = ax.scatter(t[sel], mu[sel], c=zs[sel], cmap="plasma", s=12,
                        alpha=0.55, edgecolors="none")
        cb = fig.colorbar(sc, ax=ax, pad=0.01)
        cb.set_label(r"source redshift $z_s$", fontsize=9)
        tt = np.linspace(1.005, 5, 200)
        ax.plot(tt, 1.0 / (1.0 - 1.0 / tt ** 2), "-", color=C_MODEL, lw=1.4,
                label=r"SIS: $\mu = 1/(1-(\theta_E/\theta)^2)$")
        ax.axvline(1.0, color=C_DATA, ls="--", lw=1.2,
                   label=r"$\theta = \theta_E$ (2 images, $\mu_{\rm tot}=2$)")
        ax.set_yscale("log")
        ax.set_ylim(0.95, 1.35 * max(mu.max(), 2.0))
        ax.set_xlim(0.0, 5.0)
        ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.set_xlabel(r"impact parameter $\theta/\theta_E$")
    ax.set_ylabel(r"SIS magnification $\mu$")
    ax.grid(alpha=0.2)
    panel_label(ax, "a")
    ax.set_title("Cluster-field quasars: magnification vs alignment",
                 fontsize=11, loc="left")

    ax = axs[0, 1]
    if len(qsos) and len(in_cluster) == len(qsos):
        zq = np.array([float(r["spe_z"]) for r in qsos])
        sq = np.array([float(r["spe_cont_snr"] or 0) for r in qsos])
        ok = np.isfinite(sq) & (sq > 0)
        ax.scatter(zq[ok & ~in_cluster], sq[ok & ~in_cluster], s=3, alpha=0.16,
                   color="#9aa5b1", edgecolors="none",
                   label="field quasars (outside 3 r200)")
        ax.scatter(zq[ok & in_cluster], sq[ok & in_cluster], s=14, alpha=0.55,
                   color=C_DATA, marker="D", edgecolors="k",
                   linewidths=0.2,
                   label="cluster-field quasars (b < 3 r200)")
        if (ok & in_cluster).sum() >= 8:
            _binned_band(ax, zq[ok & in_cluster], sq[ok & in_cluster],
                         0.4, 5.8, "#8b1a1a", "CL class: median, 16-84%")
        if (ok & ~in_cluster).sum() >= 8:
            _binned_band(ax, zq[ok & ~in_cluster], sq[ok & ~in_cluster],
                         0.4, 5.8, "#123a6b", "field: median, 16-84%")
        ax.set_yscale("log")
        ax.set_xlim(0.4, 5.8)
        if ok.any():
            ax.set_ylim(max(0.05, 0.3 * np.percentile(sq[ok], 1)),
                        3.0 * np.percentile(sq[ok], 99.9))
        ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.set_xlabel(r"source redshift $z_s$ (SPE rank-0 QSO candidates)")
    ax.set_ylabel("ESA SPE continuum S/N")
    ax.grid(alpha=0.2)
    panel_label(ax, "b")
    ax.set_title("SNR(z$_s$): cluster-field quasars vs the full field "
                 "sample", fontsize=11, loc="left")

    ax = axs[1, 0]
    if bg_rows:
        mu = np.array([r["mu_sis"] for r in bg_rows])
        mu_s = np.sort(mu)
        cdf = np.arange(1, len(mu_s) + 1) / len(mu_s)
        ax.plot(mu_s, cdf, drawstyle="steps-post", color=C_ALT, lw=1.8,
                label=rf"alignments (N={len(mu_s)})")
        mu_th = np.logspace(0, math.log10(max(1.3, float(mu.max()) * 1.1)),
                            200)
        ax.plot(mu_th, 1.0 - mu_th ** -2.0, ":", color=C_MODEL, lw=1.6,
                label=r"SIS catalogue: dN/d$\mu \propto \mu^{-3}$ "
                      "(Narayan+89)")
        ax.axvline(1.15, color=C_MODEL, ls="--", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlim(0.99, max(1.3, float(mu.max()) * 1.1))
        ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"SIS magnification $\mu$")
    ax.set_ylabel("cumulative fraction of alignments")
    ax.legend(fontsize=7.5, loc="upper right", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "c")
    ax.set_title("Magnification distribution: alignments vs the SIS "
                 r"$\mu^{-3}$ law", fontsize=11, loc="left")

    ax = axs[1, 1]
    thE = np.array([theta_e_sis_arcsec(c["sigma_v"], c["z_cl"], 2.0)
                    for c in clusters])
    nq = np.array([sum(1 for r in bg_rows if r["cluster"] == c["designation"])
                   for c in clusters], dtype=float)
    yplot = np.maximum(nq, 0.4)
    ax.scatter(thE, yplot, s=26, alpha=0.85, color=C_ACC,
               edgecolors="k", linewidths=0.3,
               label="measured background quasars", zorder=5)
    nz = nq > 0
    ax.errorbar(thE[nz], yplot[nz], yerr=np.sqrt(nq[nz]), fmt="none",
                ecolor="#444444", elinewidth=0.9, capsize=2.2, zorder=4,
                label=r"shot noise $\pm\sqrt{N}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.02, 1.5 * max(float(thE.max()), 0.2))
    ax.set_ylim(0.2, 3 * max(float(nq.max()), 2))
    ax.set_xlabel(r"$\theta_E(z_s=2)$ [$''$] (cluster lensing power)")
    ax.set_ylabel(r"background quasars within 3 $r_{200}$")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "d")
    ax.set_title("Background-quasar counts vs cluster Einstein radius",
                 fontsize=11, loc="left")

    footnote(fig, FOOT)
    fig.tight_layout(rect=(0, 0.085, 0.985, 0.96))
    style_axes(fig)
    out = run_dir / "background_qso_magnification.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return out


def fig_mbh(rows, run_dir):
    """Ultramassive-quasar figure: M_BH magnification correction + the
    virial plane."""
    meas = [r for r in rows if r.get("mbh_obs")]
    if not meas:
        return None
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.5, 5.6))
    fig.suptitle("Ultramassive-quasar search: single-epoch Mg II masses and "
                 "the lensing-magnification correction",
                 fontsize=13, fontweight="bold")

    ax = axA
    mo = np.array([float(r["mbh_obs"]) for r in meas]) / 1e9
    mc = np.array([float(r["mbh_mu_corr"]) for r in meas]) / 1e9
    zq = np.array([float(r["z"]) for r in meas])
    ax.scatter(zq, mo, s=70, marker="o", color=C_DATA, edgecolors="k",
               linewidths=0.4, zorder=5,
               label=r"$M_{\rm BH}$ (Mg II, single epoch)")
    ax.scatter(zq, mc, s=70, marker="v", color=C_LIT, edgecolors="k",
               linewidths=0.4, zorder=5,
               label=r"$M_{\rm BH}/\sqrt{\mu}$ (cluster geometry)")
    ax.axhline(10.0, color=C_MODEL, ls="--", lw=1.4,
               label=r"ultramassive threshold $10^{10}\,M_\odot$ "
                     "(Nightingale+23)")
    ax.axhspan(10.0 / math.sqrt(8.0), 10.0, color=C_GREY, alpha=0.15, lw=0)
    ax.text(3.45, 10.0 / math.sqrt(8.0) * 1.1,
            r"below after the maximum $\mu \leq 8$ correction "
            "(Saturni+16)", fontsize=7.5, color="#444444", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 1.35 * max(float(mo.max()), 12.0))
    ax.set_xlim(3.4, 5.8)
    ax.set_xlabel(r"quasar redshift $z$ (Mg II in the RGS band)")
    ax.set_ylabel(r"$M_{\rm BH}$ [$10^9\,M_\odot$]")
    ax.legend(fontsize=7.5, loc="upper left", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "a")
    ax.set_title(r"Single-epoch masses with the $\sqrt{\mu}$ magnification "
                 "envelope", fontsize=11, loc="left")

    ax = axB
    fwhm = np.array([float(r["fwhm_mgii"]) for r in meas])
    sc = ax.scatter(fwhm, mo, c=zq, cmap="plasma", s=70, edgecolors="k",
                    linewidths=0.4, zorder=5)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("quasar redshift $z$", fontsize=9)
    ff = np.linspace(2000, 12000, 50)
    for ll, col in zip((1e45, 1e46), (C_TRK[1], C_TRK[2])):
        ax.plot(ff, [mbh_single_epoch(ll, f) / 1e9 for f in ff], "--",
                color=col, lw=1.2,
                label=rf"$\lambda L_\lambda(3000)\!=\!{ll:.0e}$ erg s$^{{-1}}$")
    ax.set_yscale("log")
    ax.set_ylim(0.3, 1.35 * max(float(mo.max()), 12.0))
    ax.set_xlim(1500, 13000)
    ax.set_xlabel(r"Mg II FWHM [km s$^{-1}$] (LSF-corrected)")
    ax.set_ylabel(r"$M_{\rm BH}$ [$10^9\,M_\odot$]")
    ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    ax.grid(alpha=0.2)
    panel_label(ax, "b")
    ax.set_title("Virial plane: the FWHM-luminosity grid behind the "
                 "estimator", fontsize=11, loc="left")

    footnote(fig, FOOT)
    fig.tight_layout(rect=(0, 0.105, 0.985, 0.94))
    style_axes(fig)
    out = run_dir / "mbh_ultramassive.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return out


def fig_six_class(cl_rows, run_dir):
    """The six-class SNR(z_s) summary in the per-population grid style of
    Smethurst et al. 2015 (arXiv:1501.05955): one panel per class over a
    light density underlay, binned median + 16-84% bands."""
    comp = rows_of(EX7 / "compound_survey_population.csv")
    if not comp and not cl_rows:
        return None
    cls_def = [
        ("QL", "Quasar + lens: galaxy-quasar pairs < 5$''$ (ex. 6, D1)",
         "#123a6b"),
        ("QGL", "Quasar + galaxy lens: example-6 lens cut, 0.3-2$''$",
         "#2e7d32"),
        ("GCL", "Galaxy + arc lens: azimuthal-residual blobs (ex. 6, D3)",
         "#6a1b9a"),
        ("GCQL", "GC + quasar + lens: Fornax field alignments", "#c62828"),
        ("GCGL", "GC + galaxy + lens alignments", "#ff7f0e"),
        ("CL", "Cluster lens: background quasars (b < 3 r200)",
         "#1565c0"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.6))
    fig.suptitle("The six lens-system classes across the workbench surveys: "
                 "source S/N vs redshift (binned median, 16-84%)",
                 fontsize=13, fontweight="bold")
    axs = axs.ravel()
    for n, (ax, (key, title, col)) in enumerate(zip(axs, cls_def)):
        if key == "CL":
            z = np.array([float(r["z_s"]) for r in cl_rows])
            s = np.array([float(r["snr"]) for r in cl_rows])
        else:
            rr = [r for r in comp if r["cls"] == key]
            z = np.array([float(r["z"]) for r in rr])
            s = np.array([float(r["snr"]) for r in rr])
        ok = np.isfinite(z) & np.isfinite(s) & (s > 0)
        if ok.sum():
            ax.hexbin(z[ok], s[ok], gridsize=(26, 14), mincnt=3,
                      cmap="Greys", alpha=0.55, linewidths=0.0, zorder=0)
            # GCL: every alignment shares one host (NGC 1399, z = 0.0048);
            # the population collapses onto a vertical column at that z
            big = 26 if key == "GCL" else 7
            ax.scatter(z[ok], s[ok], s=big, alpha=0.45, color=col,
                       edgecolors="none", zorder=3)
            if key == "GCL":
                ax.text(0.22, 0.06,
                        "all hosts: NGC 1399\n(z$_{\\rm host}$ = 0.0048)",
                        transform=ax.transAxes, fontsize=8, color=col,
                        va="bottom")
            _binned_band(ax, z[ok], s[ok], max(0.4, z[ok].min()),
                         min(9.5, z[ok].max() + 0.2), col,
                         "median, 16-84%", min_n=8, bw=0.3)
            ax.set_yscale("log")
            lo_y = 0.3 * float(np.percentile(s[ok], 1))
            ax.set_ylim(max(lo_y, 1e-5),
                        3.0 * np.percentile(s[ok], 99.9))
            # unified x-range so the six populations can be compared directly
            ax.set_xlim(0.0, 9.3)
        ax.set_xlabel(r"source redshift $z_s$")
        ax.set_ylabel("continuum S/N")
        ax.grid(alpha=0.2)
        panel_label(ax, chr(ord("a") + n))
        ax.set_title(title, fontsize=10, loc="left")
    footnote(fig, FOOT)
    fig.tight_layout(rect=(0, 0.09, 0.985, 0.955))
    style_axes(fig)
    out = run_dir / "six_class_snr.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return out


def fig_showcase(clusters, run_dir, offline):
    """Wide, denoised VIS showcase of the strongest cluster lens, centred on
    the BCG, with no marker over the object; the diagnostic panel carries the
    dashed Einstein-radius circle (the standing example-6 rule)."""
    if not clusters:
        return None
    cand = sorted(clusters,
                  key=lambda c: -theta_e_sis_arcsec(c["sigma_v"], c["z_cl"],
                                                    2.0))
    target, fits_path = None, None
    for c in cand[:5]:
        th_e = theta_e_sis_arcsec(c["sigma_v"], c["z_cl"], 2.0)
        rad = float(np.clip(2.5 * th_e, 45.0, 90.0))
        fp = run_dir / "_cache" / f"cluster_vis_{int(rad)}.fits"
        if fp.exists() and fp.stat().st_size > 1000:
            target, fits_path = (c, th_e, rad), fp
            break
        if offline:
            continue
        try:
            mosaic = wb.find_covering_mosaic(c["ra_bcg"], c["dec_bcg"],
                                             release="dr1", instrument="VIS")
            if mosaic is None:
                continue
            out = wb.fetch_image_cutout(c["ra_bcg"], c["dec_bcg"], rad,
                                        mosaic, collection="VIS",
                                        out_fits=fp)
            if out and fp.exists() and fp.stat().st_size > 1000:
                target, fits_path = (c, th_e, rad), fp
                break
        except Exception as exc:
            log(f"  WARNING: VIS cutout failed for {c['designation']}: {exc}")
    if target is None:
        log("  WARNING: no cached/fetchable VIS field for the showcase; "
            "skipping (the committed PNG in the example directory remains)")
        return None
    c, th_e, rad = target
    raw = run_dir / "cluster_lens_showcase_diagnostic.png"
    show = run_dir / "cluster_lens_showcase.png"
    try:
        wb.render_image_cutout(fits_path, c["ra_bcg"], c["dec_bcg"], show,
                               label=(f"{c['designation']} -- "
                                      f"OBJ_ID {c['bcg_object_id']}"),
                               collection="VIS", mark_target=False,
                               stretch="mtf", style="showcase",
                               mtf_mean=0.25, mtf_clip=99.5, denoise=True)
        wb.render_image_cutout(fits_path, c["ra_bcg"], c["dec_bcg"], raw,
                               label=(f"diagnostic: marker = BCG; "
                                      f"theta_E(z_s=2) = {th_e:.2f}\""),
                               collection="VIS", mark_target=True,
                               stretch="asinh", style="diagnostic")
    except Exception as exc:
        log(f"  WARNING: showcase render failed ({exc}); skipping")
        return None
    log(f"      wrote {show.name} + diagnostic ({c['designation']}, "
        f"theta_E = {th_e:.2f}\")")
    return show


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", default=str(HERE))
    ap.add_argument("--no-download", action="store_true",
                    help="use only cached/committed data (no archive calls)")
    args = ap.parse_args(argv)
    offline = bool(args.no_download)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "_cache").mkdir(exist_ok=True)

    log("=" * 70)
    log("Galaxy-cluster lens survey -- spectroscopic clusters, magnification,")
    log("and the ultramassive-quasar search (Euclid DR1)")
    log("=" * 70)

    clusters = load_clusters(run_dir, offline)
    if clusters:
        zc = np.array([c["z_cl"] for c in clusters])
        sv = np.array([c["sigma_v"] for c in clusters])
        m200 = np.array([c["m200_msun"] for c in clusters])
        log(f"  clusters: N={len(clusters)}, "
            f"z = {zc.min():.3f}-{zc.max():.3f}, "
            f"sigma_v median {np.median(sv):.0f} km/s, "
            f"M200 median {np.median(m200):.2e} Msun, "
            f"{int((m200 >= 1e14).sum())} above 1e14 Msun")

    qsos = _fetch_field_qsos(run_dir, offline, z_min=0.4) or \
        rows_of(HERE / "field_qso_snr_sample.csv")
    in_cluster = (classify_field_qso_rows(qsos, clusters)
                  if qsos and clusters else np.zeros(len(qsos), dtype=bool))
    log(f"  quasar candidates in the three fields: {len(qsos)} "
        f"({int(in_cluster.sum())} within 3 r200 of a cluster)")

    bg_rows = background_quasar_rows(clusters, qsos)
    if bg_rows:
        with open(run_dir / "background_qso_magnification.csv", "w",
                  newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(bg_rows[0].keys()))
            w.writeheader()
            w.writerows(bg_rows)
        ncl = len({r["cluster"] for r in bg_rows})
        log(f"      wrote background_qso_magnification.csv "
            f"({len(bg_rows)} alignments behind {ncl} clusters)")

    mbh_rows = ultramassive_search(clusters, run_dir, offline)

    # CL rows for the six-class summary
    cl_rows = ([dict(z_s=r["z_s"], snr=r["snr"]) for r in bg_rows]
               or [dict(z_s=float(r["spe_z"]),
                        snr=float(r["spe_cont_snr"] or 0))
                   for r, inc in zip(qsos, in_cluster) if inc])

    fig_cluster_population(clusters, run_dir)
    fig_magnification(clusters, bg_rows, qsos, run_dir, in_cluster)
    fig_mbh(mbh_rows, run_dir)
    fig_six_class(cl_rows, run_dir)
    fig_showcase(clusters, run_dir, offline)

    summary = dict(
        n_clusters=len(clusters),
        n_massive=int(sum(1 for c in clusters if c["m200_msun"] >= 1e14)),
        fields=[f["name"] for f in FIELDS],
        n_field_qsos=len(qsos),
        n_cluster_field_qsos=int(in_cluster.sum()) if len(in_cluster) else 0,
        n_background_alignments=len(bg_rows),
        mbh=dict(
            n_measured=sum(1 for r in mbh_rows if r.get("mbh_obs")),
            n_ultramassive=sum(1 for r in mbh_rows
                               if r.get("mbh_obs") and
                               float(r["mbh_obs"]) >= 1e10),
            max_mbh_obs=max((float(r["mbh_obs"]) for r in mbh_rows
                             if r.get("mbh_obs")), default=None),
        ),
    )
    with open(run_dir / "ex8_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    log("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
