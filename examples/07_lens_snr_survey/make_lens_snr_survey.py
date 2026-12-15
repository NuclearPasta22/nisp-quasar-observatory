"""Lens SNR survey: the example-4 quasar SNR(z) methodology applied to lenses.

The quasar survey (``nisp_quasar_workbench --snr-survey``, example 4) works in
four steps: (1) a redshift-stratified *population* from the ESA catalogue,
(2) the catalogue signal-to-noise of every member, (3) an independent
re-measurement of real NISP spectra with this workbench, and (4) a
*sensitivity ladder* that compares the measured signals against the published
instrument limits.  This example applies exactly that methodology to the
three lens classes found blind in example 6:

  class Q -- quasar lenses:     galaxy-quasar close pairs (example 6, part D1);
                                the source-quasar SPE continuum S/N vs z_s,
                                binned medians + 16-84% bands, workbench
                                re-measurement of the flagship spectra
  class G -- galaxy lenses:     arc-search residual blobs (example 6, part D3);
                                blob SNR vs deflector redshift, >8-sigma
                                detection fraction, theta_E geometry
  class C -- globular-cluster lenses: the blind GC sample (example 6, part D2);
                                per-cluster lensing signal vs the VIS depth,
                                showing why GC lensing is a stacking science

plus a VIS noise-reduction QC figure: sky removal + PSF-matched filtering
(Akhlaghi & Ichikawa 2015, arXiv:1505.01664; McCracken et al. 2025,
arXiv:2503.15303) applied to the flagship arc field, with the blob SNR
re-measured on the filtered significance map.

Run (network only needed to refresh the example-6 caches / spectra):

    python examples/07_lens_snr_survey/make_lens_snr_survey.py --run-dir <dir>
    # offline: add --no-download (uses the committed example-6 catalogues and
    # the committed re-measurement table)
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
EX6 = HERE.parent / "06_extragalactic_clusters"

# house style (same palette as the other examples)
C_DATA, C_LIT, C_GREY = "#c62828", "#1565c0", "#9e9e9e"
C_MODEL, C_ACC, C_ALT = "#212121", "#2ca02c", "#ff7f0e"

# --- instrument constants (all cited on the figures) ----------------------- #
VIS_PSF_FWHM = 0.16          # arcsec, Q1 VIS stacked images (McCracken+25)
VIS_10SIG_DEPTH = 25.6       # I_E, 10 sigma in 1.23" apertures (McCracken+25)
Z_GC_HOST = 0.0048           # Fornax/NGC 1399 (cz = 1442 km/s)
Z_SRC_ARC = 1.5              # assumed arc-source redshift (unconstrained)
SIG_SIS = 220.0              # km/s, same fiducial elliptical as example 6
GC_BETA = 1.04               # arcsec, the flagship GC-source alignment sep

FOOT = ("Methods: population/ladder design follows the example-4 quasar SNR survey "
        "(Gabarra+23, arXiv:2303.07561 framework; Le Brun+25, arXiv:2503.15308).  "
        "VIS noise handling: noise-based sky (Akhlaghi & Ichikawa 2015, arXiv:1505.01664), "
        "PSF FWHM 0.16\" and 10-sigma depth I_E = 25.6 (McCracken+25, arXiv:2503.15303), "
        "correlated-noise caveat (Jimenez Munoz+21, arXiv:2104.12752).  "
        "GC lensing statistics: He+18 (arXiv:1707.01849).")


def log(msg):
    print(msg, flush=True)


def rows_of(path):
    if not path.exists() or path.stat().st_size < 10:
        return []
    return list(csv.DictReader(open(path)))


def panel_label(ax, letter, color="#212121"):
    ax.text(0.012, 0.985, letter, transform=ax.transAxes, fontsize=13,
            fontweight="bold", va="top", ha="left", color=color)


def footnote(fig, text, x=0.055, y=0.012, width=150):
    """Footnote block, wrapped so it can never run off the canvas."""
    import textwrap
    lines = textwrap.wrap(text, width=width) or [text]
    for i, ln in enumerate(lines):
        fig.text(x, y + 0.014 * (len(lines) - 1 - i), ln, fontsize=7.5,
                 color="#555555", va="bottom")


# --------------------------------------------------------------------------- #
# Part A: the three lens populations                                          #
# --------------------------------------------------------------------------- #
def theta_e_sis_arcsec(sigma_kms, z_l, z_s):
    chi_l, chi_s = cosmos_distances(z_l), cosmos_distances(z_s)
    d_s = chi_s / (1.0 + z_s)
    d_ls = (chi_s - chi_l) / (1.0 + z_s)
    return 4.0 * math.pi * (sigma_kms / 299792.458) ** 2 * (d_ls / d_s) * 206264.806


def theta_e_point_mass(mass_solar, z_l, z_s):
    chi_l, chi_s = cosmos_distances(z_l), cosmos_distances(z_s)
    d_l = chi_l / (1.0 + z_l)
    d_s = chi_s / (1.0 + z_s)
    d_ls = (chi_s - chi_l) / (1.0 + z_s)
    four_gm_over_c2_mpc = 5.906 * float(mass_solar) / 3.0856776e19
    th = math.sqrt(max(four_gm_over_c2_mpc * d_ls / (d_l * d_s), 0.0))
    return math.degrees(th) * 3600.0


def cosmos_distances(z):
    """Flat Lambda-CDM (Planck18) comoving radial distance in Mpc."""
    from scipy.integrate import quad
    Om, Ol = 0.3153, 0.6847
    Ez = lambda zz: 1.0 / math.sqrt(Om * (1 + zz) ** 3 + Ol)  # noqa: E731
    return quad(Ez, 0, z)[0] * 299792.458 / 67.36


def _sep_arcsec(ra1, dec1, ra2, dec2):
    cd = math.cos(math.radians(0.5 * (dec1 + dec2)))
    return math.hypot((ra1 - ra2) * 3600.0 * cd, (dec1 - dec2) * 3600.0)


def load_pair_population(run_dir, offline):
    """Class Q: all galaxy-quasar pairs within 5" from the example-6 caches.

    Falls back to the committed pair_population.csv (built by this same
    search on the DR1 deep field) when the caches are absent.  A live TAP
    refresh is delegated to example 6, which owns the D1 search.
    """
    cache = run_dir / "_cache"
    ex6_cache = EX6 / "_cache"
    qso = (rows_of(cache / "search_qso_z_gt_1p5.csv")
           or rows_of(ex6_cache / "search_qso_z_gt_1p5.csv"))
    gal = (rows_of(cache / "search_gal_0p2_1p0_m21p5.csv")
           or rows_of(ex6_cache / "search_gal_0p2_1p0_m21p5.csv"))
    if not qso or not gal:
        committed = rows_of(HERE / "pair_population.csv")
        if committed:
            for r in committed:            # CSV round-trip: restore types
                for k in ("sep_arcsec", "gal_z", "gal_vis_mag", "qso_z",
                          "qso_snr", "theta_e_sis220", "sep_over_thetae"):
                    r[k] = float(r[k])
                r["in_ex6_lens_cut"] = int(float(r["in_ex6_lens_cut"]))
            log(f"  class Q: {len(committed)} pairs from the committed catalogue")
            return committed
        log("  WARNING: class Q population unavailable (no caches)")
        return []
    log(f"  class Q: cross-matching {len(qso)} quasar x {len(gal)} deflector candidates ...")
    zq = np.array([float(r["spe_z"]) for r in qso])
    rq = np.array([float(r["ra"]) for r in qso])
    dq = np.array([float(r["dec"]) for r in qso])
    sq = np.array([float(r["spe_cont_snr"] or 0) for r in qso])
    zg = np.array([float(r["spe_z"]) for r in gal])
    rg = np.array([float(r["ra"]) for r in gal])
    dg = np.array([float(r["dec"]) for r in gal])
    fg = np.array([float(r["flux_detection_total"] or 0) for r in gal])
    pairs = []
    for i in range(len(gal)):
        cd = math.cos(math.radians(0.5 * (dg[i] + dq.mean())))
        dx = (rq - rg[i]) * 3600.0 * cd
        dy = (dq - dg[i]) * 3600.0
        sep = np.hypot(dx, dy)
        for j in np.where(sep < 5.0)[0]:
            pairs.append(dict(
                sep_arcsec=round(float(sep[j]), 3), gal_object_id=gal[i]["object_id"],
                gal_z=round(zg[i], 4), gal_vis_mag=round(23.9 - 2.5 * math.log10(max(fg[i], 1e-6)), 3),
                qso_object_id=qso[j]["object_id"], qso_z=round(zq[j], 4),
                qso_snr=round(sq[j], 2),
                theta_e_sis220=round(theta_e_sis_arcsec(SIG_SIS, zg[i], zq[j]), 4)))
    for p in pairs:
        p["sep_over_thetae"] = round(p["sep_arcsec"] / p["theta_e_sis220"], 3)
        p["in_ex6_lens_cut"] = int(0.3 <= p["sep_arcsec"] <= 2.0)
    pairs.sort(key=lambda p: p["sep_arcsec"])
    log(f"      {len(pairs)} pairs within 5\" "
        f"({sum(p['in_ex6_lens_cut'] for p in pairs)} inside the example-6 lens cut)")
    return pairs


def load_arc_population():
    """Class G: the example-6 arc-search residual candidates."""
    arcs = rows_of(EX6 / "lens_search_arc_candidates.csv")
    for a in arcs:
        a["theta_e_sis220_zs15"] = round(
            theta_e_sis_arcsec(SIG_SIS, float(a["deflector_z"]), Z_SRC_ARC), 3)
    log(f"  class G: {len(arcs)} arc-search residual candidates (example 6, part D3)")
    return arcs


def load_gc_population():
    """Class C: the blind NGC 1399 GC sample with point-mass theta_E(z_s=1)."""
    gcs = rows_of(EX6 / "gc_lensing_catalogue.csv")
    log(f"  class C: {len(gcs)} globular clusters (NGC 1399, z = {Z_GC_HOST})")
    return gcs


# --------------------------------------------------------------------------- #
# Part B: per-class signal-to-noise definitions                               #
# --------------------------------------------------------------------------- #
def vis_snr_of_mag(m):
    """S/N of a point-like source in the Q1 VIS stack, from the 10-sigma depth."""
    return 10.0 * 10 ** (-0.4 * (float(m) - VIS_10SIG_DEPTH))


def gc_lensing_snrs(gc):
    """Per-GC lensing signal estimates for a source at impact parameter beta.

    Point-mass lens: mu - 1 ~ (theta_E / beta)^2 in the weak regime, so the
    *photometric* lensing SNR is (mu-1) x S/N_VIS(source); the astrometric
    shift of the source is theta_E^2 / beta.
    """
    th = float(gc["theta_e_arcsec_zs1"])
    snr_vis = vis_snr_of_mag(24.5)                     # faint source near the depth
    mu_minus_1 = (th / GC_BETA) ** 2
    snr_phot = mu_minus_1 * snr_vis
    shift_mas = 1000.0 * th ** 2 / GC_BETA
    return snr_phot, shift_mas, mu_minus_1


# --------------------------------------------------------------------------- #
# Part C: spectroscopy -- workbench re-measurement (as in example 4)          #
# --------------------------------------------------------------------------- #
SPECTRA = {   # the example-6 flagship systems
    "pair deflector (z=0.763)": 2690522872661859732,
    "pair source quasar (z=6.071)": 2690532203661862668,
    "arc deflector (z=0.419)": 2694469876661119153,
}
# flagship arc field (example 6, part D3 showcase NQO J175747.3+660643)
ARC_FIELD = dict(ra=269.4469877, dec=66.1119370, label="arcshow_wide")


def remeasure_spectra(run_dir, offline):
    """Download (or reuse) the flagship RGS spectra and re-measure them with
    the workbench's own per-bin S/N -- the same step the quasar survey does."""
    out_csv = run_dir / "lens_spectra_remeasure.csv"
    spec_dir = run_dir / "_cache" / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    got = {}
    if not offline:
        for label, oid in SPECTRA.items():
            try:
                g = wb.fetch_dr1_spectra([oid], spec_dir, release="q1")
                if oid not in g:
                    g = wb.fetch_dr1_spectra([oid], spec_dir, release="dr1")
                got.update(g)
            except Exception as exc:
                log(f"  WARNING: spectrum fetch failed for {oid}: {exc}")
    else:
        for oid in SPECTRA.values():
            for rel in ("q1", "dr1"):
                p = spec_dir / f"{oid}_SPECTRA_RGS.fits"
                if p.exists():
                    got[oid] = p
                    break
    rows = []
    if got:
        measured = {m["object_id"]: m for m in wb._snr_survey_measure(got)}
        for label, oid in SPECTRA.items():
            m = measured.get(oid)
            if m is None:
                continue
            rows.append(dict(system=label, object_id=oid,
                             grism=m.get("grism", ""), n_good_bins=m.get("n_good_bins", ""),
                             workbench_median_bin_snr=m.get("pipeline_median_bin_snr", "")))
            log(f"      {label}: workbench median per-bin S/N = "
                f"{m.get('pipeline_median_bin_snr')}")
    else:
        committed = rows_of(HERE / "lens_spectra_remeasure.csv")
        if committed:
            log("  spectra unavailable -- using the committed re-measurement table")
            rows = committed
    if rows:
        with open(out_csv, "w", newline="") as fh:
            wcsv = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(rows)
    return rows


# --------------------------------------------------------------------------- #
# Part D: figures                                                             #
# --------------------------------------------------------------------------- #
def _binned_band(ax, z, y, lo_z, hi_z, color, label, min_n=8, bw=0.25):
    edges = np.arange(lo_z, hi_z + bw, bw)
    mids, meds, p16, p84 = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (z >= a) & (z < b)
        if sel.sum() >= min_n:
            mids.append(0.5 * (a + b))
            meds.append(np.median(y[sel]))
            p16.append(np.percentile(y[sel], 16))
            p84.append(np.percentile(y[sel], 84))
    if mids:
        mids, meds = np.array(mids), np.array(meds)
        p16, p84 = np.array(p16), np.array(p84)
        ax.fill_between(mids, p16, p84, color=color, alpha=0.18)
        ax.plot(mids, meds, color=color, lw=2.0, label=label)
        return True
    return False


def fig_population(pairs, arcs, gcs, run_dir):
    """SNR(z) for the three lens classes -- the example-4 panel layout."""
    fig, (axA, axB, axC) = plt.subplots(3, 1, figsize=(12.5, 14.5))
    fig.suptitle("Lens-candidate signal-to-noise across redshift: the three "
                 "blind-search classes of example 6", fontsize=13, fontweight="bold")

    # (a) class Q: source-quasar SPE S/N vs z_s
    zq = np.array([p["qso_z"] for p in pairs])
    sq = np.array([p["qso_snr"] for p in pairs])
    inlens = np.array([bool(p["in_ex6_lens_cut"]) for p in pairs])
    ok = np.isfinite(sq) & (sq > 0)
    axA.scatter(zq[ok & ~inlens], sq[ok & ~inlens], s=4, alpha=0.20,
                color="#4878b0", edgecolors="none", label="all pairs < 5\u2033")
    axA.scatter(zq[ok & inlens], sq[ok & inlens], s=14, alpha=0.9,
                color=C_DATA, edgecolors="k", linewidths=0.3,
                label="example-6 lens cut (0.3\u20132\u2033)")
    axA.set_yscale("log")
    _binned_band(axA, zq[ok], sq[ok], 1.5, 9.0, "#123a6b",
                 "median (binned) + 16\u201384%")
    axA.set_xlabel("source redshift $z_s$ (SPE rank-0 quasar candidate)")
    axA.set_ylabel("ESA SPE continuum S/N of the source")
    axA.set_xlim(1.5, 9.0)
    if ok.any():
        axA.set_ylim(max(0.05, 0.3 * np.percentile(sq[ok], 1)),
                     3.0 * np.percentile(sq[ok], 99.9))
    axA.axvspan(5.0, 9.0, color="#2e8b57", alpha=0.08)
    axA.text(7.0, 60, "z > 5 tail:\nVIS dropouts, no RGS line in-band",
             fontsize=8, color="#1f5c3d", ha="center")
    axA.legend(fontsize=8, loc="upper right", frameon=False)
    axA.grid(alpha=0.2)
    panel_label(axA, "a")
    axA.set_title("Class Q \u2014 quasar lenses: how well do we know each source?",
                  fontsize=11, loc="left")

    # (b) class G: arc-blob SNR vs deflector z
    zg = np.array([float(a["deflector_z"]) for a in arcs])
    sg = np.array([float(a["blob_snr"]) for a in arcs])
    rg = np.array([float(a["blob_r_arcsec"]) for a in arcs])
    axB.scatter(zg, sg, s=30 + 90 * (rg - rg.min()) / max(np.ptp(rg), 0.1),
                color=C_ALT, edgecolors="k", linewidths=0.4, zorder=5,
                label="residual blobs (marker area ~ blob radius)")
    axB.axhline(8.0, color=C_DATA, ls="--", lw=1.4,
                label="8\u03c3 blob-detection threshold")
    n8 = int((sg >= 8).sum())
    axB.text(0.985, 0.06, f"{n8}/{len(sg)} candidates above 8\u03c3",
             transform=axB.transAxes, fontsize=9, ha="right", color=C_DATA)
    axB.set_xlabel("deflector redshift $z_l$ (SPE)")
    axB.set_ylabel("azimuthal-residual blob S/N")
    axB.set_xlim(0.2, 0.6)
    axB.set_ylim(0, max(1.15 * sg.max(), 20))
    axB.legend(fontsize=8, loc="lower left", frameon=False)
    axB.grid(alpha=0.2)
    panel_label(axB, "b")
    axB.set_title("Class G \u2014 galaxy lenses: strength of the arc-search residual",
                  fontsize=11, loc="left")

    # (c) class C: per-GC photometric lensing SNR vs GC apparent magnitude
    mg = np.array([float(g["vis_ab_mag"]) for g in gcs])
    snr_lens = np.array([gc_lensing_snrs(g)[0] for g in gcs])
    axC.scatter(mg, snr_lens, s=5, alpha=0.35, color="#4878b0",
                edgecolors="none", label=f"{len(gcs)} blind GC candidates")
    axC.axhline(3.0, color=C_DATA, ls="--", lw=1.4,
                label="3\u03c3 single-object detection")
    axC.set_yscale("log")
    axC.set_ylim(1e-4, 30)
    axC.set_xlim(21.0, 24.5)
    axC.text(0.985, 0.10,
             "all candidates \u226a 3\u03c3 individually:\nGC lensing is a stacking science "
             "(He+18, arXiv:1707.01849)",
             transform=axC.transAxes, fontsize=8.5, ha="right", color=C_MODEL)
    axC.set_xlabel("GC apparent magnitude $m_{VIS}$")
    axC.set_ylabel("photometric lensing S/N $=(\\mu-1)\\times$S/N$_{src}$")
    axC.legend(fontsize=8, loc="upper left", frameon=False)
    axC.grid(alpha=0.2)
    panel_label(axC, "c")
    axC.set_title("Class C \u2014 globular-cluster lenses: the signal that stacking hunts",
                  fontsize=11, loc="left")

    footnote(fig, FOOT)
    fig.tight_layout(rect=(0, 0.075, 1, 0.965))
    out = run_dir / "lens_snr_population.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return out


def fig_geometry(pairs, arcs, gcs, run_dir):
    """The geometric ladder: separation/Einstein radius vs the VIS PSF."""
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # (a) observed separation vs the SIS theta_E implied by the pair geometry
    sepp = np.array([p["sep_arcsec"] for p in pairs])
    tep = np.array([p["theta_e_sis220"] for p in pairs])
    inlens = np.array([bool(p["in_ex6_lens_cut"]) for p in pairs])
    axA.scatter(tep[~inlens], sepp[~inlens], s=5, alpha=0.25, color="#4878b0",
                edgecolors="none", label="all pairs < 5\u2033")
    axA.scatter(tep[inlens], sepp[inlens], s=14, color=C_DATA, alpha=0.9,
                edgecolors="k", linewidths=0.3, label="example-6 lens cut")
    grid = np.linspace(0.05, 4.0, 100)
    axA.plot(grid, 2 * grid, color=C_MODEL, lw=1.6,
             label=r"sep $= 2\theta_E$ (SIS image separation)")
    axA.plot(grid, grid, color=C_GREY, lw=1.2, ls=":",
             label=r"sep $= \theta_E$")
    axA.fill_between(grid, 0, 2 * grid, color=C_ACC, alpha=0.07)
    axA.text(1.7, 0.35, "source inside the\nEinstein radius", fontsize=8,
             color="#1f5c3d", ha="center")
    ra = [float(a["blob_r_arcsec"]) for a in arcs]
    ta = [float(a["theta_e_sis220_zs15"]) for a in arcs]
    axA.scatter(ta, ra, marker="s", s=42, color=C_ALT, edgecolors="k",
                linewidths=0.5, zorder=6, label="arc blobs (r vs $\\theta_E$, $z_s$=1.5)")
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlim(0.05, 4.0); axA.set_ylim(0.15, 6.0)
    axA.set_xlabel(r"SIS $\theta_E$ ($\sigma$ = 220 km/s) [\u2033]")
    axA.set_ylabel("observed separation / blob radius [\u2033]")
    axA.legend(fontsize=8, loc="upper left", frameon=False)
    axA.grid(alpha=0.2, which="both")
    panel_label(axA, "a")
    axA.set_title("Which pairs are geometrically consistent with lensing?",
                  fontsize=11, loc="left")

    # (b) the resolution wall: theta_E distributions per class vs the VIS PSF
    thg = np.array([float(g["theta_e_arcsec_zs1"]) for g in gcs])
    _mpl = tuple(int(v) for v in matplotlib.__version__.split(".")[:2])
    _orient = ({"orientation": "horizontal"} if _mpl >= (3, 11)
               else {"vert": False})
    bp = axB.boxplot([thg * 1000.0, [1000.0 * r for r in ra], tep],
                     widths=0.55, patch_artist=True, showfliers=True,
                     flierprops=dict(markersize=3, alpha=0.5), **_orient)
    for patch, col in zip(bp["boxes"], (C_ALT, C_DATA, "#4878b0")):
        patch.set_facecolor(col); patch.set_alpha(0.45); patch.set_edgecolor("k")
        patch.set_linewidth(0.8)
    for med in bp["medians"]:
        med.set_color("k"); med.set_linewidth(1.4)
    axB.axvline(VIS_PSF_FWHM * 1000.0, color=C_MODEL, lw=1.8)
    axB.text(VIS_PSF_FWHM * 1000.0 * 1.15, 3.35,
             "VIS PSF FWHM = 0.16\u2033\n(McCracken+25, arXiv:2503.15303)",
             fontsize=8, color=C_MODEL)
    axB.set_yticklabels(["GC lenses\n(point mass, $z_s$=1)", "arc blobs",
                         "pairs\n(SIS, $\\sigma$=220)"], fontsize=9)
    axB.set_xscale("log")
    axB.set_xlabel(r"lensing angular scale [$10^{-3}$\u2033]")
    axB.set_xlim(1, 5000)
    axB.grid(alpha=0.2, which="both")
    panel_label(axB, "b")
    axB.set_title("The resolution wall: GC lensing is mas-scale by construction",
                  fontsize=11, loc="left")

    footnote(fig, FOOT)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    out = run_dir / "lens_geometry_guide.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return out


def ensure_arc_cutout(run_dir, offline):
    """A VIS cutout of the flagship arc field for the denoise QC: reuse any
    valid cached field of the same name (this example's or example 6's cache)
    and fetch a fresh 60\" field otherwise (archive-down -> skip cleanly)."""
    import re
    target = run_dir / "_cache" / "arcshow_wide_vis_60.fits"
    if target.exists() and target.stat().st_size > 1000:
        return target
    for base in (EX6 / "_cache",):
        for p in sorted(base.glob("arcshow_wide_vis_*.fits")):
            m = re.search(r"_(\d+)\.fits$", p.name)
            if p.exists() and p.stat().st_size > 1000 and m:
                log(f"      reusing example-6 cached field ({m.group(1)}\")")
                return p
    if offline:
        log("  WARNING: no cached VIS field for the denoise QC; skipping")
        return None
    try:
        mosaic = wb.find_covering_mosaic(ARC_FIELD["ra"], ARC_FIELD["dec"],
                                         release="dr1", instrument="VIS")
        if mosaic is None:
            raise RuntimeError("no VIS mosaic covers the field")
        out = wb.fetch_image_cutout(ARC_FIELD["ra"], ARC_FIELD["dec"], 60.0,
                                    mosaic, collection="VIS", out_fits=target)
        if out is None or not target.exists() or target.stat().st_size < 1000:
            raise RuntimeError("cutout fetch failed")
        return target
    except Exception as exc:
        log(f"  WARNING: arc-field cutout unavailable ({exc}); denoise QC skipped")
        return None


def fig_denoise_qc(run_dir, arc_fp):
    """Noise-reduction QC on the flagship arc field (or a cached cutout)."""
    from astropy.io import fits as afits
    fits_path = Path(arc_fp) if arc_fp else None
    if fits_path is None or not fits_path.exists() or fits_path.stat().st_size < 1000:
        log("  WARNING: no VIS cutout cached for the denoise QC; skipping")
        return None
    with afits.open(fits_path) as h:
        hdu = next(x for x in h if x.data is not None and getattr(x.data, "ndim", 0) == 2)
        data = np.asarray(hdu.data, float)
        hdr = hdu.header.copy()
    pix = abs(float(hdr.get("CD1_1", 0.1))) * 3600.0
    den, snr, sig = wb.denoise_vis_snr_map(data, pix_scale=pix)
    # per-beam noise: the matched filter concentrates the PSF-core photons of
    # a resolution element, so the per-beam significance of PSF-scale features
    # (arcs, lensed images) improves by 1/sqrt(sum k^2) over raw per-pixel S/N
    sigma_k = VIS_PSF_FWHM / 2.354820045 / pix
    beam_gain = 1.0 / math.sqrt(1.0 / (4.0 * math.pi * sigma_k ** 2))
    sigma_beam = sig / beam_gain
    log(f"      denoise QC: sky noise {sig:.2e} per pixel -> {sigma_beam:.2e} per "
        f"VIS beam ({beam_gain:.2f}x significance gain for PSF-scale features)")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 6.4))
    shown = wb.mtf_display_scale(data, mean_target=0.30, clip_percentile=99.9)
    axA.imshow(shown, origin="lower", cmap="gray", aspect="equal",
               vmin=0, vmax=1)
    axA.set_xticks([]); axA.set_yticks([])
    for sp in axA.spines.values():
        sp.set_color("#bbbbbb"); sp.set_linewidth(0.8)
    axA.set_title("raw DR1 VIS stack (MTF display)", fontsize=11)
    vmax = 20.0
    im = axB.imshow(np.clip(snr, -vmax, vmax), origin="lower", cmap="RdBu_r",
                    aspect="equal", vmin=-vmax, vmax=vmax)
    axB.set_xticks([]); axB.set_yticks([])
    for sp in axB.spines.values():
        sp.set_color("#bbbbbb"); sp.set_linewidth(0.8)
    axB.set_title("PSF-matched significance map ($\\pm$20$\\sigma$)", fontsize=11)
    # the example-6 arc-search annulus (0.6-3.5"; dashed, diagnostic panel only)
    th = np.linspace(0, 2 * np.pi, 200)
    ny, nx = data.shape
    cy, cx = ny // 2, nx // 2
    for rr in (0.6 / pix, 3.5 / pix):
        axB.plot(cx + rr * np.cos(th), cy + rr * np.sin(th), color=C_ACC,
                 ls="--", lw=0.9, alpha=0.8)
    cb = fig.colorbar(im, ax=axB, fraction=0.046, pad=0.03)
    cb.set_label("significance [$\\sigma$]", fontsize=9)
    for ax in (axA, axB):
        bar = 2.0 / pix
        x0, y0 = 0.07 * nx, 0.07 * ny
        ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=2)
        ax.text(x0 + bar / 2, y0 + 0.02 * ny, "2\u2033", color="white",
                ha="center", va="bottom", fontsize=10)
    panel_label(axA, "a", color="white")
    panel_label(axB, "b", color="white")
    fig.suptitle("VIS noise reduction for lens searches: sky + PSF-matched filtering",
                 fontsize=13, y=0.97)
    footnote(fig,
             f"Sky: sigma-clipped median (Akhlaghi & Ichikawa 2015, arXiv:1505.01664); filter matched to the "
             f"VIS PSF FWHM = {VIS_PSF_FWHM}\u2033 (McCracken+25, arXiv:2503.15303): per-beam noise "
             f"{sigma_beam:.1e} = {sig:.1e}/{beam_gain:.2f}, a {beam_gain:.2f}$\\times$ significance gain for "
             "PSF-scale features (correlated pixel noise not modelled, arXiv:2104.12752).  "
             "Dashed circles: the example-6 arc-search annulus (0.6-3.5\u2033).",
             width=155)
    fig.tight_layout(rect=(0, 0.095, 1, 0.93))
    out = run_dir / "vis_denoise_qc.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    log(f"      wrote {out.name}")
    return dict(sigma_pix=sig, sigma_beam=sigma_beam, beam_gain=beam_gain)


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
    log("Lens SNR survey -- the example-4 methodology applied to lensing")
    log("=" * 70)

    pairs = load_pair_population(run_dir, offline)
    arcs = load_arc_population()
    gcs = load_gc_population()

    # per-class CSV
    rows = [dict(cls="Q", z=p["qso_z"], snr=p["qso_snr"], aux1=p["sep_arcsec"],
                 aux2=p["theta_e_sis220"], note=f"pair with OBJ {p['gal_object_id']}")
            for p in pairs]
    rows += [dict(cls="G", z=float(a["deflector_z"]), snr=float(a["blob_snr"]),
                  aux1=float(a["blob_r_arcsec"]),
                  aux2=float(a["theta_e_sis220_zs15"]),
                  note=f"deflector OBJ {a['field_object_id']}") for a in arcs]
    rows += [dict(cls="C", z=Z_GC_HOST,
                  snr=round(gc_lensing_snrs(g)[0], 5),
                  aux1=float(g["theta_e_arcsec_zs1"]),
                  aux2=round(gc_lensing_snrs(g)[1], 4),
                  note=f"GC m_VIS={g['vis_ab_mag']}") for g in gcs]
    with open(run_dir / "lens_snr_population.csv", "w", newline="") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=["cls", "z", "snr", "aux1", "aux2", "note"])
        wcsv.writeheader()
        wcsv.writerows(rows)
    log(f"      wrote lens_snr_population.csv ({len(rows)} rows)")

    spec_rows = remeasure_spectra(run_dir, offline)

    summary = dict(
        n_pairs=len(pairs),
        n_pairs_ex6_cut=sum(p["in_ex6_lens_cut"] for p in pairs),
        qso_snr_median_by_class={
            "Q_source": float(np.median([p["qso_snr"] for p in pairs])) if pairs else None,
            "G_blob": float(np.median([float(a["blob_snr"]) for a in arcs])) if arcs else None,
            "C_photometric_max": float(max(gc_lensing_snrs(g)[0] for g in gcs)) if gcs else None,
        },
        spectra_remeasured=spec_rows,
    )
    arc_fp = ensure_arc_cutout(run_dir, offline)
    qc = fig_denoise_qc(run_dir, arc_fp)
    if qc:
        summary["vis_denoise_qc"] = dict(
            sigma_pix=qc["sigma_pix"], sigma_beam=qc["sigma_beam"],
            beam_gain=qc["beam_gain"])

    fig_population(pairs, arcs, gcs, run_dir)
    fig_geometry(pairs, arcs, gcs, run_dir)

    with open(run_dir / "ex7_summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    log("done.")


if __name__ == "__main__":
    main()
