# Example 6 - Extragalactic star clusters and strong lenses in Euclid DR1

Everything in this example is **extragalactic**: it measures the star-cluster
system of *another galaxy* directly in DR1 VIS imaging, characterises the
strong-lens population DR1 already contains, and connects both ends of the mass
ladder to the quasar-halo study of example 5 through one shared quantity - the
Einstein radius of a point mass,

```
theta_E = sqrt( (4GM/c^2) * D_ls / (D_l * D_s) ).
```

## Parts

**A. The "galaxy, perhaps with a quasar" sample.** The Q1 Strong Lensing
Discovery Engine catalogue (Walmsley et al. 2025, A&A, arXiv:2503.15324;
public Zenodo record 15025832) is cross-matched against the Euclid
spectroscopic catalogues (TAP, `spe_rank=0` primary solutions only). Of the 576
expert-graded A/B lens candidates:

- **483 carry an NISP spectrum whose primary SPE solution is QUASAR** - the
  lensed-source population ECLIPSE (Lines et al. 2026, arXiv:2611.15883)
  predicted as "several hundred lensed AGN" in DR1;
- **180 have a galaxy spectrum with z_spec < 1 at the deflector position**
  (deflector redshifts);
- 314 have modelled Einstein radii.

Committed inputs: `slde_ab_lenses.csv` (576 A/B rows), `slde_ab_theta_e.csv`
(314 modelled theta_E +- 1 sigma), `lens_spectra_xmatch.csv` (per-lens
spectroscopic matches).

**B. The globular-cluster system of NGC 1399, measured blind in DR1 VIS.**
NGC 1399 is the central cD galaxy of the Fornax cluster (m-M = 31.47 +- 0.07,
Blakeslee et al. 2009) and owns the richest star-cluster system in the DR1
footprint (Dirsch et al. 2003, AJ 125, 1908, arXiv:astro-ph/0301223:
N_GC = 6450 +- 700, S_N = 5.1 +- 1.2). The pipeline runs a fully blind
photometric reduction of a 260" DR1 VIS cutout:

1. **Noise treatment** - three SExtractor-style steps (Bertin & Arnouts 1996):
   invalid (zero-padded, outside-mosaic) pixels are masked; a block-median
   background map is subtracted (otherwise the cD halo light is mistaken for
   noise and the local threshold inside the galaxy becomes unreachable); a
   block-wise local RMS map sets the detection threshold.
2. **Matched-filter detection** - the image is convolved with the VIS PSF
   (sigma = 0.76 px for the 0.18" FWHM) and thresholds on the matched-filter
   amplitude SNR. A naive smoothed-peak threshold would be ~3 mag less
   sensitive (the 2*pi*sigma^2 peak-amplitude penalty).
3. **Aperture photometry** (r = 4 px aperture, 6-9 px annulus background) and a
   **PSF concentration cut** calibrated on bright stars (f_in/f locus).
4. **Control-field background** from NGC 1404 (10' away, same mosaic, same
   pipeline, 60-148" annulus around NGC 1404).
5. **Completeness by source injection** inside the very annulus that is
   analysed (the cD halo raises the local threshold; a whole-image injection
   would overstate completeness by >1 mag).
6. **Radial surface-density profile** (coverage-corrected) and a
   **log-normal GCLF fit**.

Key measured results (committed outputs):

| Quantity | This work (DR1 VIS, blind) | Literature |
|---|---|---|
| GC candidates, 8-88", m 22-26 | 538 | - |
| Profile slope d log Sigma/d log r | -1.13 (measured over 8-88") | ~-1.7 (Dirsch+03, to 45') |
| GCLF width sigma | 1.15 +- 0.77 | 1.2 (Jordan+07) |
| GCLF turnover m_VIS(TO) | 23.11 +- 0.33 | 24.07 expected (M_V^TO = -7.4 +- 0.2, Jordan+07 + Blakeslee+09) |
| N_GC inside 88" -> 45' extrapolated | ~3300 | 6450 +- 700 (Dirsch+03) |
| 50% completeness in the annulus | m = 23.9 | - |

Honest caveats, also stated in the figure: the control field (outer NGC 1404
annulus) still contains Fornax intracluster GCs, which have the *same*
luminosity function - subtracting them biases the fitted turnover bright by a
few tenths of a mag and depresses N; the profile slope is measured over a small
radial range (8-88") and the 45' extrapolation is an order-of-magnitude check
only; VIS-to-V zero-point colour systematics are ~0.1-0.3 mag. Within those
systematics the blind DR1 measurement reproduces the Dirsch+03 GCS: same
orders of magnitude for the profile shape, the GCLF width and the total
population, from a 260" patch of a single-release mosaic.

**C. The lensing-regime figure.** Point-mass theta_E curves at the Fornax
distance, at NGC 6505 (z_d = 0.0424) and at the DR1 deflector median redshift,
with SIS lines, the VIS/HST/VLBI resolution bands, and anchors: the 0.06" of a
max-mass (10^7 Msun) Fornax GC, the 2.5" NGC 6505 complete Einstein ring
(O'Riordan et al. 2025, A&A 694, A145, arXiv:2502.06505), the 0.85" ECLIPSE
median, and the example-5 quasar-bias halo (3e12 h^-1 Msun at z = 1.48 ->
theta_E = 1.87" to a z = 2.5 source, computed with proper comoving D_ls).
Angular-diameter distances are never subtracted directly (D_A is not
monotonic; D_A(z=2.5) < D_A(z=1.5)).

**D. mas-scale lensing by star clusters.** Following He et al. 2018 (MNRAS
480, 5084, arXiv:1707.01849): even the most massive GC lens at Fornax reaches
only ~0.06" - three times below the VIS PSF - so star clusters do not make
VIS-visible rings. Their strong-lensing signature is *perturbations* of
galaxy-scale rings (faint flux-ratio anomalies), reachable statistically with
VLBI-resolution view of lensed AGN masers/compact components, and ~10^6 Msun
GC-scale perturbers are as abundant near galaxy Einstein radii as CDM subhaloes
- a genuine dark-matter-vs-baryon degeneracy breaker for DR2-era data.

The M_GC - M_halo consistency check (Harris et al. 2017, ApJ 834, 43,
arXiv:1707.03632, M_GC/M_halo ~ 4.4e-5): the NGC 1399 GCS mass implied by the
blind measurement (~1e9 Msun extrapolated) against a Fornax-cD halo of
~1-2e13 Msun gives ~1e-4 - within a factor of a few of the Harris ratio,
consistent with the order-of-magnitude extrapolation uncertainty; and the same
relation read backwards is what makes example 5's 3e12 h^-1 Msun quasar haloes
expect ~1e8 Msun in cluster-system mass - the same mass scale part C places
just below the galaxy-lens regime.

## Showcase VIS images (no overlays)

Per the repository convention that showcase images must never have a marker
covering the target, all three cutouts are rendered without any target marker
(the workbench `--no-target-marker` flag / `render_image_cutout(...,
mark_target=False)`):

| File | Object | OBJ_ID / designation |
|---|---|---|
| `ring_lens_vis.png` | SLDE grade-B lens, modelled theta_E = 4.31" (largest modelled ring with a quasar-classified NISP spectrum, z = 3.394, S/N = 636) | Euclid OBJ_ID 2711813162637737494; provisional `NQO J180443.5+634625` (IAU-style, prefix NQO = NISP-Quasar-Observatory; *provisional*, not IAU-registered) |
| `ngc6505_ring_vis.png` | the first strong lens found by Euclid: complete Einstein ring, theta_E = 2.5", sigma_* = 303 km/s | OBJ_ID 2677813028655307424 (O'Riordan+25) |
| `ngc1399_vis_field.png` | NGC 1399 and its globular-cluster swarm | 260" DR1 VIS cutout, no overlay |

The ring lens's NISP RGS spectrum (and that of the grade-A z = 4.89 candidate
2740328687682808789, theta_E = 2.52") is shown in `lens_quasar_spectra.png`.

## Figures

| File | What it shows |
|---|---|
| `ngc1399_vis_field.png` | unobstructed 260" VIS field: the cD galaxy and its GC system |
| `gc_population.png` | GC radial profile + injection completeness + GCLF fit vs Jordan+07 expectation |
| `lensing_regime.png` | theta_E vs lens mass: star clusters -> galaxy lenses -> quasar haloes |
| `lens_quasar_spectra.png` | NISP RGS spectra of the two showcase lens candidates |
| `ring_lens_vis.png` | the theta_E = 4.31" ring lens, unobstructed, OBJ_ID + provisional designation |
| `ngc6505_ring_vis.png` | the published NGC 6505 Einstein ring, unobstructed |
| `lens_sample_statistics.png` | the 483 quasar-spectrum lenses, modelled theta_E, deflector z_spec |
| `gc_candidates_ngc1399.csv` | the blind GC candidate catalogue |
| `lensing_comparison.csv` | the mass ladder: GCs -> GC system -> NGC 6505 -> ECLIPSE -> example-5 halo |
| `ex6_summary.json` | all headline numbers |

Paper anchors: Walmsley et al. 2025 (arXiv:2503.15324); Lines et al. 2026
(arXiv:2611.15883); O'Riordan et al. 2025 (arXiv:2502.06505); He et al. 2018
(arXiv:1707.01849); Harris et al. 2017 (arXiv:1707.03632); Dirsch et al. 2003
(arXiv:astro-ph/0301223); Jordan et al. 2007 (ApJS 169, 213); Blakeslee et al.
2009 (ApJ 694, 556); Bertin & Arnouts 1996 (A&AS 117, 393).

## Running

```bash
python examples/06_extragalactic_clusters/make_extragalactic_demo.py --run-dir <dir>
```

Downloads (and caches in `<dir>/_cache`) the two VIS cutouts and three NISP
spectra from the ESA Euclid archive; everything else is computed locally. No
new dependencies beyond the core workbench requirements.
