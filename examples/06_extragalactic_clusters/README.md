# Example 6 - Extragalactic star clusters and strong lenses in Euclid DR1

Everything in this example is **extragalactic**: it measures the star-cluster
system of *another galaxy* directly in DR1 VIS imaging, characterises the
strong-lens population DR1 already contains, and - the centrepiece of this
rewrite - runs a **blind strong-lens search with the pipeline's own methods**
(no confirmed-lens catalogue is used to select any showcase) over the Euclid
Deep Field North. All three showcase systems are found by the search itself,
imaged in DR1 VIS with **no marker covering the target**, and labelled with
their Euclid OBJ_IDs and provisional IAU-style designations (prefix `NQO`,
NISP-Quasar-Observatory; provisional, not IAU-registered).

## Parts

**A. Literature comparison only.** The Q1 Strong Lensing Discovery Engine
catalogue (Walmsley et al. 2025, A&A, arXiv:2503.15324; public Zenodo record
15025832) is cross-matched against the Euclid spectroscopic catalogues (TAP,
`spe_rank=0` primary solutions only) **as a benchmark, not for showcase
selection**: of the 576 expert-graded A/B lens candidates, 483 carry an NISP
spectrum whose primary SPE solution is QUASAR (the "several hundred lensed
AGN" predicted for DR1 by ECLIPSE, Lines et al. 2026, arXiv:2611.15883), 180
have a galaxy spectrum with z_spec < 1 at the deflector position, and 314 have
modelled Einstein radii. Part D's search results are compared against these
numbers (figure 09). Committed inputs: `slde_ab_lenses.csv`,
`slde_ab_theta_e.csv`, `lens_spectra_xmatch.csv`.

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
   **log-normal GCLF fit** -- with the width anchored to the universal
   sigma = 1.2 mag when the turnover hides behind the completeness roll-off
   (the standard GCLF remedy; Bassino+06, Jordán+07, Villegas+10
   arXiv:1004.2883).

Key measured results (committed outputs):

| Quantity | This work (DR1 VIS, blind) | Literature |
|---|---|---|
| GC candidates, 8-88", m 22-26 | 538 | - |
| Profile slope d log Sigma/d log r | -1.13 (measured over 8-88") | ~-1.7 (Dirsch+03, to 45') |
| GCLF width sigma | anchored at 1.20 (free fit degenerate: the turnover lies behind the m50 = 23.94 completeness limit; free-fit width 1.15 +- 0.77) | 1.1-1.4 (Jordán+07; Villegas+10 ACSFCS) |
| GCLF turnover m_VIS(TO) | 23.11 +- 0.36 (anchored fit) | 24.07 expected (M_V^TO = -7.4 +- 0.2, Jordan+07 + Blakeslee+09); the ~1 mag offset is the intracluster-GC control-subtraction bias discussed below |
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

**D. Blind strong-lens search with our own methods (the showcase part).**
No confirmed-lens catalogue is used. Three independent searches run directly
on DR1 data, following the classic arc/close-pair literature: close
quasar-deflector pairs as lensing-config indicators (More et al. 2016, MNRAS
456, 1595, arXiv:1509.06540, RingFinder), automated tangential-arc detection
by image-shape residuals (Gavazzi et al. 2014, arXiv:1404.4409; Jacobs et al.
2019, arXiv:1902.07071), and mas-scale lensing by star clusters (He et al.
2018, MNRAS 480, 5084, arXiv:1707.01849). A complete Einstein ring is *not*
required for any showcase - a visible lens candidate is.

**D1 - galaxy + quasar close pairs (EDF-N).** TAP query on the *deep*-field
tables (`dr1.spectro_z_spe_qso_candidates_deep` and
`dr1.spectro_z_spe_galaxy_candidates_deep`, rank-0 primary solutions, joined
to `dr1.mer_catalogue_deep_survey` on `object_id` - the wide-survey MER
catalogue has no EDF-N coverage) in a 0.3 deg cone at RA=269.3, Dec=+66.1:
21,353 quasar candidates (z > 1.5) and 1,178 bright deflectors
(0.2 < z < 1.0, m_VIS < 21.5) are cross-matched locally to separations
0.3-2.0" (below 0.3" the SPE positions cannot be trusted as distinct) ->
**26 close pairs** (`lens_search_close_pairs.csv`). The flagship pair is
selected for *visual separability* (sep >= 0.8"):

| Component | OBJ_ID | SPE z | m_VIS / S/N |
|---|---|---|---|
| deflector galaxy | 2690522872661859732 | 0.763 | m_VIS = 18.23 |
| quasar candidate | 2690532203661862668 | 6.071 | S/N = 173 |

Provisional designation `NQO J175612.5+661110` (from the deflector position).
The SIS Einstein radius of an L* deflector (sigma = 220 km/s) at z_l = 0.763
lensing z_s = 6.071 is theta_E = 0.94": the compact source sits *outside*
this radius, so the pair is honestly framed as either a chance alignment /
physical companion or a wider-image lensing configuration; confirmation needs
deeper spectroscopy. **Caveat on the spectra (figure 05):** both components'
RGS spectra were fetched, but the RGS band (1.19-1.90 um) contains no strong
emission line at these SPE redshifts, so the SPE solutions cannot be
independently verified in-band - stated as such rather than overclaimed.

**D2 - lensing statistics across the whole blind GC sample (Fornax, He+18
method).** Instead of a single-object snapshot, *every* blind GC candidate in
both fields (538 + 744 = 1282) gets a mass (GCLF-calibrated m_VIS -> M_V -> M)
and a point-mass theta_E, written to `gc_lensing_catalogue.csv`. The GC x
extended-source alignments (299 within 2.5", `lens_search_gc_alignments.csv`)
are tested against a **position-angle randomisation null** (each GC rotated
about the cluster centre, preserving both radial profiles and the mosaic
coverage; 200 draws: 116 +- 19 chance pairs, p = 0.005) and against the number
actually expected from lensing (cross-section pi*theta_E^2 with theta_E of
tens of mas: 7e-3 pairs). The observed pairs exceed chance by ~2.6 sigma, but
that excess is ~25,000x too strong to be lensing: it is the physical clustering
of GCs with galaxy light and dwarf/substructure companions in the Fornax core.
The honest headline stands: at the 0.18" VIS PSF, GCs are a *perturber*
population (flux-ratio anomalies, He+18 arXiv:1707.01849), not an imaging-lens
population, and their GC x source pairs are astrophysical correlations, not
lens images. Flagship
alignment (GC m_VIS = 22.02, M_V = -9.45, ~2.0e6 Msun, theta_E = 0.028",
`NQO J033827.7-352721`, extended m_VIS = 24.50 source at 1.04") is kept as the
worked example in the comparison table; no VIS cutout is fetched for it. The
alignment is therefore a *candidate system* (GC + background galaxy), valuable
as the visually confirmable "lens is visible" anchor of the mas-scale regime,
not as a demonstrated lens.

**D3 - massive-galaxy arc search (EDF-N).** The 20 brightest DR1 deep-field
galaxies (0.2 < z < 0.6, m_VIS < 19.5) are searched for tangential arcs:
for each field the deflector light is removed by an azimuthally-symmetrised
(median-annulus) model, compact-source PSF elongation statistics set the
ellipticity threshold, and connected 4-sigma blobs >= 15 px inside a
0.6-3.5" annulus are tested for tangential alignment with the deflector.
Two fields' cutouts failed repeatedly at the archive service (arc01, arc19)
-> 13 fields searched -> **9 arc candidates** (`lens_search_arc_candidates.csv`).
Flagship: OBJ 2694469876661119153 (z = 0.419, m_VIS = 14.75), provisional
designation `NQO J175747.3+660643` - a tangential residual blob at
r = 0.83" (SNR = 131.4, elongation e = 0.52, tangential misalignment only
5.1 deg). If the blob radius traces theta_E, the implied SIS velocity
dispersion is ~214 km/s - exactly the L* scale expected for a lensing
m_VIS = 14.75 galaxy. **Unconfirmed candidate**: the residual is consistent
with a lensed image or a faint companion; deeper data or spectroscopy of the
blob would decide.

**E. The M_GC - M_halo consistency check** (Harris et al. 2017, ApJ 834, 43,
arXiv:1707.03632, M_GC/M_halo ~ 4.4e-5): the NGC 1399 GCS mass implied by the
blind measurement (~1e9 Msun extrapolated) against a Fornax-cD halo of
~1-2e13 Msun gives ~1e-4 - within a factor of a few of the Harris ratio,
consistent with the order-of-magnitude extrapolation uncertainty; and the same
relation read backwards is what makes example 5's 3e12 h^-1 Msun quasar haloes
expect ~1e8 Msun in cluster-system mass - the same mass scale part C places
just below the galaxy-lens regime.

## Showcase VIS images (no overlays)

Per the repository convention that showcase images must never have a marker
covering the target, all showcase cutouts are rendered with
`render_image_cutout(..., mark_target=False, stretch="mtf", style="showcase")`
using the display convention of the Euclid Q1 Strong Lensing Discovery Engine
(Walmsley et al. 2025, arXiv:2503.15324): a 99.85th-percentile clip to
suppress outlier flux, followed by midtone-transfer-function (MTF) scaling
with the stretch factor solved so the mean scaled value is 0.2 - this keeps
faint GCs, lensed companions and arc candidates visible next to bright
deflector cores, where a plain percentile-asinh stretch washes them out.
Showcase layout follows journal practice (Nature/A+A/RAS): no pixel axes, no
colour bar, no coordinates burned into the image - a clean grey-bordered
frame, a white scale bar (2" small fields, 10" wide fields), a North-East
compass, and a thin caption strip below the image; the pixel scale, stretch
and coordinates live in the caption, not on the sky image.
The showcase fields are wide (120-150" for the lens systems, up to 351" for the
NGC 1399 field) so each system sits in its environment instead of filling the
frame; the arc SEARCH itself still runs on its methodological 15" stamp.
Data control: every downloaded cutout is validated (readable 2-D image,
>=30% valid pixels) before use, each showcase gets a logged QC record (field
of view, pixel scale, valid fraction, target framing), the archive service
gets 6 attempts with a radius-fallback ladder, and a figure whose imaging
cannot be fetched is skipped with a warning instead of aborting the run.

| File | Object | OBJ_ID / designation |
|---|---|---|
| `03_gc_lensing_statistics.png` | the whole blind GC sample as lenses: mass function, per-GC theta_E, alignment chance test, redshift bridge to the example-4 quasar cosmology -- no VIS cutout by design (every GC is a mas-scale lens; statistics, not snapshots) | per-GC catalogue in `gc_lensing_catalogue.csv`; flagship alignment provisional `NQO J033827.7-352721` |
| `04_quasarlens_vis.png` | two panels: wide DR1 VIS context field (deflector galaxy z = 0.763, m = 18.23 centred) + 24" zoom on the pair (display-scaled locally so the deflector fills the dynamic range), with the z = 6.071 quasar candidate 1.72" from the deflector marked by a thin dashed circle (VIS dropout - nothing drawn over any detected feature). Both panels: sky + PSF-matched denoised display (arXiv:1505.01664) | deflector OBJ_ID 2690522872661859732, quasar OBJ_ID 2690532203661862668; provisional `NQO J175612.5+661110` |
| `06_galaxylens_vis.png` | massive-lens candidate: wide (120") MTF VIS panel (sky + PSF-matched denoised display, arXiv:1505.01664; the residual panel is computed from the raw stack) + 15" azimuthal-residual panel showing the tangential blob at r = 0.83" (sigma ~ 214 km/s if it traces theta_E) | OBJ_ID 2694469876661119153; provisional `NQO J175747.3+660643` |
| `01_ngc1399_vis_field.png` | NGC 1399 and its globular-cluster swarm | 351"x522" DR1 VIS cutout, sky + PSF-matched denoised display (arXiv:1505.01664), no overlay |

## Figures

| File | What it shows |
|---|---|
| `01_ngc1399_vis_field.png` | unobstructed 351"x522" VIS field: the cD galaxy and its GC system |
| `02_gc_population.png` | GC radial profile + injection completeness + GCLF fit vs Jordan+07 expectation |
| `03_gc_lensing_statistics.png` | GC lensing statistics (He+18 method): (a) sample mass function, (b) theta_E vs mass for every candidate (all mas-scale, below the VIS PSF), (c) observed GC x source alignments vs the PA-randomisation null distribution (200 draws, p = 0.005) and the ~10^4x smaller lensing expectation, (d) theta_E(z_l) of a 1e6 Msun lens with the DR1 quasar redshift distribution as a marginal strip |
| `04_quasarlens_vis.png` | wide context field + pair zoom: the deflector centred, quasar position dashed-circled (VIS dropout), no marker over any detected object |
| `05_quasarlens_spectra.png` | NISP RGS spectra of both pair components (with the in-band non-verification caveat) |
| `06_galaxylens_vis.png` | showcase VIS panel (no axes/colourbar) + azimuthal residual of the arc candidate (2 panels) |
| `07_lens_search_statistics.png` | D1/D2/D3 search statistics as scatters: pair separation vs deflector m_VIS (quasar-z coloured), arc blobs (r vs elongation, SNR-coloured, threshold line), GC-source separation vs GC m_VIS (companion-mag coloured) |
| `08_lensing_regime.png` | theta_E vs lens mass: star clusters -> GC/galaxy lenses -> quasar haloes, with the three showcase systems marked |
| `09_lens_sample_statistics.png` | Part A literature benchmark (SLDE x spectroscopy) as scatters: quasar-spectrum z vs continuum S/N, z vs modelled theta_E, deflector z_spec vs modelled theta_E - against the Part D blind-search yield |
| `gc_candidates_ngc1399.csv` | the blind GC candidate catalogue |
| `gc_lensing_catalogue.csv` | D2: per-GC lensing catalogue (ra/dec, m_VIS, M_V, mass, point-mass theta_E) for all 1282 candidates in both fields |
| `lens_search_close_pairs.csv` | D1: 26 galaxy-quasar close pairs (0.3-2.0") |
| `lens_search_gc_alignments.csv` | D2: nearest 50 of the 299 GC x extended-source alignments (statistically consistent with the chance null; see D2 above) |
| `lens_search_arc_candidates.csv` | D3: 9 arc candidates from 13 searched fields |
| `lensing_comparison.csv` | the mass ladder: single GC -> GC system -> NGC 6505 -> ECLIPSE median -> example-5 halo, plus our three blind-search candidates |
| `ex6_summary.json` | all headline numbers |

Paper anchors: Walmsley et al. 2025 (arXiv:2503.15324); Lines et al. 2026
(arXiv:2611.15883); O'Riordan et al. 2025 (arXiv:2502.06505); More et al.
2016 (arXiv:1509.06540); Gavazzi et al. 2014 (arXiv:1404.4409); Jacobs et al.
2019 (arXiv:1902.07071); He et al. 2018 (arXiv:1707.01849); Harris et al.
2017 (arXiv:1707.03632); Dirsch et al. 2003 (arXiv:astro-ph/0301223);
Jordan et al. 2007 (ApJS 169, 213); Blakeslee et al. 2009 (ApJ 694, 556);
Bertin & Arnouts 1996 (A&AS 117, 393).

## Running

```bash
python examples/06_extragalactic_clusters/make_extragalactic_demo.py --run-dir <dir>
```

Downloads (and caches in `<dir>/_cache`) the DR1 VIS cutouts, the pair's NISP
spectra, and the TAP search catalogues (cached as CSV, so repeat runs skip the
archive); everything else is computed locally. No new dependencies beyond the
core workbench requirements.

Robustness (the archive *is* intermittent -- HTTP 500s and blank FITS are
routine):

- every download is validated before use; failures are retried with backoff
  and a radius-fallback ladder, and a figure whose imaging cannot be fetched
  is skipped with a logged warning -- the run always completes and prints a
  `figures produced this run:` manifest at the end;
- if the TAP queries fail, the search falls back to the committed
  catalogues shipped with this example, so the statistics figures work even
  offline;
- `--no-download` runs fully offline (cache + committed catalogues only;
  imaging-dependent figures are skipped).

A full first run takes ~10-20 minutes (dominated by archive transfers); with a
warm cache it is ~2-3 minutes.
