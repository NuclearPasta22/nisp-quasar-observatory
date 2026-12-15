# Worked Examples

Six end-to-end walkthroughs of the pipeline in this repository, on **real
Euclid data** (plus one clearly-labelled synthetic lens demonstration), with
the actual output files committed so you can see exactly what the tool
produces before running anything.

All outputs here were produced with the exact commands shown; nothing is
hand-edited.

---

## Example 1 — One quasar, everything the tool can do (`01_single_quasar/`)

**Target:** Euclid Q1 source `2689353840663761572`, a verified quasar from
Fu et al. 2026 (A&A 711, A285) at **z = 1.495** (lookback 9.51 Gyr,
D_L = 11.15 Gpc). Median per-bin S/N ≈ 5.5 — deliberately chosen because it is
a *realistic faint Q1 quasar*, not a textbook bright one.

```bash
python nisp_quasar_workbench.py <id>_SPECTRA_RGS.fits \
    --obj-id 2689353840663761572 --release q1 \
    --match-templates --z 1.495 --vis-cutout --cutout-size 10 --art
```

**Key results in the committed outputs:**

| File | What it shows |
|---|---|
| `01_observed_spectrum.png` | The real NISP red-grism spectrum (11900–19000 Å) with fitted lines overplotted |
| `06_template_match.png` | Template-match χ² landscape; best quasar fit z=1.495, classified AMBIGUOUS (Δχ²=+0.80, quasar-favoured but under the strict ±5 bar at S/N≈5.5) |
| `line_redshift_consistency.csv` | **Independent confirmation:** Hα centroid → z=1.4953 (+40 km/s), Hβ → +123 km/s. The lines independently agree with the template redshift |
| `emission_line_measurements.csv` | Hα FWHM ≈ 2000 km/s → log₁₀ M_BH = 7.97 (Greene & Ho 2005) |
| `quasar_derived_properties.csv` | M_BH ≈ 9.2×10⁷ M☉, L_bol ≈ 7.1×10⁴⁴ erg/s, **Eddington ratio 0.06** (sub-Eddington flag), E(B−V) ≈ 0.05 |
| `vis_cutout.png` | **A real Euclid VIS image of the quasar** (10″ cutout, asinh stretch, target marked). Nuclear-dominated point source — exactly what Fu et al. 2026 predict for 0.5 < z < 2 |
| `quasar_artistic_render.png` | Physically-motivated art render: accretion disc, torus and narrow-line region coloured from the derived parameters |

**Science notes printed by the confidence system:**
- median per-bin S/N = 5.51 (no depth warning, but close to the S/N~5 regime where Fu et al. 2026 say secure IDs decline);
- "Hα falls inside the NISP red-grism window at this z — redshifts here are the most robust";
- a BAL-like Hα trough flag (treat cautiously — it is a single-flag diagnostic).

---

## Example 2 — Many quasars: batch verification from the live archive (`02_multiple_quasars/`)

**Data:** 11 verified Q1 quasars fetched **live from the ESA Euclid archive**
(the 12th requested id has no published spectrum and is reported honestly).

```bash
# verified_ids.txt = source_ids, one per line (first column of CSVs also works)
python nisp_quasar_workbench.py --batch-verify verified_ids.txt \
    --fetch-obj-ids verified_ids.txt --release q1 --fetch-max 12
```

**Result (committed in `batch_template_verification.csv`):**

| Classification | Count | Notes |
|---|---|---|
| QUASAR | 4/11 | includes **two real z > 5 quasars: z=5.30 and z=5.155**, and one z=3.96 |
| AMBIGUOUS (quasar-favoured, Δχ² > 0) | 7/11 | all have χ²_quasar < χ²_star; none classified as star |

**Why this is the honest calibration story, not a failure:** at the Q1
spectroscopic depth (J_E ≲ 21.5, H_E ≲ 21.3), many verified quasars have
per-bin S/N near 5, where the strict Δχ² ≥ 5 bar is deliberately
conservative. Every AMBIGUOUS object here is still quasar-favoured — the
classifier never prefers a star — and the two high-z detections show the
Lyα/Lyman-break extension working on real data. Cross-check any AMBIGUOUS
candidate with the line-consistency table and the VIS cutout before
promoting it.

The spectra themselves are committed under `euclid_q1_spectra/` so the CSV is
fully reproducible offline.

---

## Example 3 — Strong-lens screening (`03_strong_lens/`) — SYNTHETIC data

> ⚠️ **This tile is synthetic** (`synthetic_lens_tile.fits`, generated mocks,
> not archive data). It demonstrates the lens machinery end-to-end; run the
> same commands on real DR1/Q1 tiles for science.

**Setup:** three objects in one tile — A (quasar z=3.5 carrying a foreground
absorber system at z_abs=2.5, RA 150.0 Dec 62.0), B (an identical spectrum
×0.85, 1.2″ away — the second image), C (an unrelated z=2.0 quasar 3′ away).

```bash
# absorber screen on one object (foreground Mg II / Fe II / Mg I / Ca II / Na D)
python nisp_quasar_workbench.py synthetic_lens_tile.fits --hdu 1 \
    --match-templates --lens-screen

# close-pair search across the whole tile
python nisp_quasar_workbench.py synthetic_lens_tile.fits --lens-pairs
```

**What the committed outputs show:**

| File | What it shows |
|---|---|
| `lens_absorbers.csv` + console | Mg II detected at z_abs=2.4936 (S/N=19.0, 8.2σ depth), **consistently with Ca II H&K at the same redshift** — the multi-line gate that suppresses single-feature aliases |
| console | SIS Einstein radii if the absorber is the deflector: θ_E = 0.13″/0.22″/0.32″ for σ_v = 180/230/280 km/s (Planck18 cosmology) |
| `07_lens_pair_1.png` | Image-to-image spectral comparison of the pair |
| `lens_pairs.csv` | `CANDIDATE_LENS_PAIR: sep=1.19″, z=3.500/3.500, Δv=0 km/s, correlation=0.902` |
| console | **CURIOS SCIENCE RESULT** message: two spectra consistent with two images of one source; check VIS imaging for the deflector between the images |

Object C (same tile, different z) is correctly **not** paired with A/B. This
strategy is validated by the Q1 strong-lens spectroscopy programme
(arXiv 2604.02726): NISP slitless spectra characterised ~80% of the 579 Q1
strong-lens candidates.

### Real-lens demo: NGC 6505 — Altieri's lens (REAL archive data)

`03_strong_lens/` also carries real Euclid data of the first strong lens ever
found by Euclid: the complete Einstein ring around the elliptical galaxy
**NGC 6505** (z=0.0424, source at z=0.4058; O'Riordan et al. 2025,
A&A 694, A145 / arXiv 2502.06505 — nicknamed "Altieri's lens" after the
Euclid archive scientist who spotted it).

| File | What it is |
|---|---|
| `real_lens_NGC6505_VIS.png` | Real **DR1 VIS** cutout, 60″ field, centered on the galaxy (asinh stretch, target marker, scale bar) |
| `real_lens_NGC6505_ring_zoom.png` | ~22″ zoom of the same DR1 mosaic — the faint curved **Einstein ring** around the core is visible |
| `real_lens_NGC6505_VIS.fits` | The raw cutout pixels (FITS) for your own stretch |
| `real_lens_group_spectrum_2677813028655307424_RGS.fits` | Real **Q1 NISP RGS** spectrum of a source ~24″ from the nucleus |
| `real_lens_group_spectrum_template_matches.csv` + `*_01_observed.png` + `*_06_template_match.png` | Its workbench analysis: best quasar template at **z≈0.040**, consistent with the published lens redshift z=0.0424 (the Q1 catalogue sources near the nucleus are group members at the lens redshift) |

Reproduce the image from any of the committed spectra (the `--cutout-ra/dec`
overrides center the cutout on the lens galaxy instead of the spectrum
source):

```bash
python nisp_quasar_workbench.py \
    examples/03_strong_lens/real_lens_group_spectrum_2677813028655307424_RGS.fits \
    --obj-id 2677813028655307424 --release q1 \
    --vis-cutout --cutout-ra 267.7903 --cutout-dec 65.52526 --cutout-size 30
```

This downloads a real Euclid VIS mosaic cutout (tile 102158889, covered by
both Q1 and DR1) from the ESA archive and renders it. The committed PNGs
above were rendered from the DR1 mosaic (`--release dr1`); with the spectrum's
own release the Q1 mosaic is fetched instead — same scene, different pipeline
version. Try the same on other classic lenses
(RX J1131-1231, HE 0435-1223, SDSS J1004+4112, ...) with
`--cutout-ra/--cutout-dec`; coverage depends on the release footprint.

---

## Example 4 - How far can Euclid go? The SNR/instrument-limits survey (`04_snr_survey/`)

**Data:** the *entire* Q1 SPE quasar-candidate catalogue, stratified across
two 500 objects per redshift bin (17 500 rank-1 QSO candidates with extracted
spectra, joined to `spectra_source`), plus a stratified subsample of **70 real
spectra downloaded from the archive and re-measured by this workbench**. This
is the survey to show colleagues who ask "what can NISP actually deliver on
quasars?"

```bash
python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
```

**Key results in the committed outputs:**

| File | What it shows |
|---|---|
| `snr_limits_guide.png` | The three-panel guide: **(A)** population S/N(z) - 17 500 objects, binned median + 16-84% band, with the H-alpha target window (0.9 < z < 1.8) and the red-grism line desert (1.88 < z < 3.31) shaded; **(B)** where each defining quasar line (Ly-alpha, C IV, C III], Mg II, [Ne V], [O II], H beta, [O III], H-alpha) crosses the RGS band as z grows; **(C)** the continuum sensitivity ladder - re-measured quasars (orange diamonds, H_E from MER photometry) sitting above the 3.5-sigma disk-galaxy limits of Gabarra et al. 2023, with the Q1 extraction cut (H_E = 22.5) and the EWS NISP 5-sigma depth (~24.4) marked |
| `snr_survey_catalogue.csv` | The full 17 500-object population sample (object_id, z, ESA `spe_cont_snr`, primary defining line at that z) |
| `snr_survey_objects.csv` | The 70 re-measured spectra: workbench per-bin S/N, continuum-detected flag, median flux, H_E (AB) |
| `euclid_q1_snr_survey_sample/` | 10 of the 70 downloaded spectra (rest re-fetchable with the command above) |
| `faint_tail_inspection.png` | Separate inspection of the very faintest detected continua (the 10$^{-2}$ S/N decade at H≈22): zoom of that region plus each object's raw spectrum, error band, 20-bin boxcar and expected line marker. Built by `make_faint_tail_figure.py <run_dir>` |
| `make_faint_tail_figure.py` | The script that builds the inspection figure from a survey run directory |
| `bright_faint_comparison.png` | The confirmed extremes: the 3 photometrically brightest (H_E = 9.9-12.9) and 3 lowest-S/N quasars **per redshift bin**, all re-measured. Two comparison panels plus raw spectra of both tails at low/mid/high z. Built by `make_bright_faint_comparison.py <run_dir>` |
| `make_bright_faint_comparison.py` + `bright_faint_extremes.csv` | The script and the measured extremes table |
| `quasar_cosmology.png` | Cosmology from the survey: the full catalogue's demographic history (every rank-1 QSO candidate counted, not a capped sample), comoving number density with Planck18 on z and lookback-time axes, and the flux-limit funnel against constant-luminosity lines. Built by `make_cosmology_demo.py <run_dir>` |
| `make_cosmology_demo.py` + `quasar_cosmology_counts.csv` | The script and the full-catalogue counts per 0.5 z bin |
| `quasar_clustering.png` | **Quasar clustering cosmology**: the first-look angular two-point correlation function w(theta) of ALL 538,806 Q1 QSO candidates with 0.9 <= z < 1.9, with the Limber-inverted correlation length, the linear bias against the literature (Laurent+17, Eftekharzadeh+15, Ross+09), the implied host halo mass, the footprint inset, and the xi(r) bias comparison. Built by `make_clustering_demo.py <run_dir>` |
| `make_clustering_demo.py` + `quasar_clustering_wtheta.csv` + `quasar_clustering_results.csv` | The script and the measured w(theta) with jackknife errors + derived parameters |

**The three headline findings (all visible in the figure):**

1. **S/N(z) is non-monotonic and selection-driven.** Median ESA S/N: 181 at
   z < 0.9, dropping to ~18 in the H-alpha target window (0.9 < z < 1.8),
   peaking at ~104 at z = 2.5-3.5, settling ~45-60 beyond. Sensitivity does
   not improve at z = 2.5-4 - flux-limited selection just picks brighter
   quasars there. Do not read the curve as an instrument performance curve.
2. **Half the subsample has no detected continuum** (35/70: median flux <= 0
   in the red grism; the lines are seen, the continuum is not). This is the
   Q1 SPE paper's "continuum barely detected at H_E = 21.5" made concrete,
   and it is the single biggest remaining limitation for host-galaxy and
   BAL-style continuum work in the red grism.
3. **Point-like quasars beat the published continuum limits.** The
   re-measured quasars sit above the Wide-survey 3.5-sigma H = 19.5
   0.4"-disk curve (Gabarra et al. 2023, A&A 676, A34) - aperture allows
   point sources to go ~1.2 dex deeper - but they cluster near the
   extraction cut H_E = 22.5, far shallower than the NISP 5-sigma
   *photometric* depth (~24.4). 20 of the 35 plotted detections crowd into
   H = 21.5-22.5 at per-bin S/N < 1, and several stack at the same plotted
   point because MER templfit magnitudes pile up at the extraction limit -
   the faint cluster is denser than it looks (a 20-bin boxcar would lift it
   back by ~4.5x). The gap between what NISP can *image* and
   what its slitless spectra can currently *deliver* is the roadmap: deeper
   combined extractions (DR2's planned deeper visits) and BGS coverage move
   the walls in panel C.

**What the faint-tail inspection shows** (`faint_tail_inspection.png`): the
five objects in the 10$^{-2}$ S/N decade are, in practice, information-free
extractions. Even a 20-bin boxcar shows no emission bump at the expected
defining line (best cases: Hα at +1.75σ for z=0.99, Mg II at +1.35σ for
z=3.47; the z=7.67 object's line window is *negative*), and for two of them
the quality flags masked out the line region entirely (only ~100 of 531 bins
survive). Their ESA catalogue S/N (0.4-0.9) is not reproducible from the
delivered pixels. These five set the practical floor of the Q1 SPE quasar
sample: template matches with essentially no measurable spectral content.

**Bright vs faint tails** (`bright_faint_comparison.png`): the extremes span
**more than 5 orders of magnitude** in delivered spectral quality. The bright
tail (H_E = 9.9-12.9, ESA S/N 2 568-32 574) shows obvious emission lines and
visible continuum in every bin; the workbench re-measurement saturates at its
conservative 20 cap (the 5% systematic floor). The faint tail (ESA S/N ≈
0.05-0.18) is the mirror image: 12 of 21 have zero usable continuum, and the
rest measure 0.03-2.7 per bin. Notably one bright quasar (H = 12.75, z = 1.8)
still yields 0 usable bins - brightness does not guarantee a clean extraction
in slitless data. Between the tails sits everything the survey measures: the
instrument delivers usable quasar spectroscopy over a dynamic range of
~600 000x in continuum S/N, and the faint tail defines exactly where future
data releases must push.

**What the cosmology demo shows** (`quasar_cosmology.png`):

1. **The reliable demography peaks at z ≈ 1.75** (10.1 Gyr lookback): the
   comoving density of Q1 quasar candidates rises from z = 0 to ~12 900
   deg⁻² Gpc⁻³ at z = 1.75 in the range where SPE redshifts are robust
   (89% success in 0.9 < z < 1.8, the SPE paper's "target redshift range for
   cosmology"). This is the tail of the classical quasar-era peak.
2. **The raw high-z catalogue is spurious-dominated, and cosmology proves
   it.** The raw counts imply 544 746 z > 6 candidates — but the known
   number of z > 6 quasars in Q1 is a handful (NISP found exactly one
   landmark at z = 5.404, Bañados et al. 2025). Comoving volume grows as
   (1+z)³, so a real luminosity function would *plummet* — flat counts
   beyond z ≈ 2.5 are single-feature aliases, quantified here for the first
   time in this form. This is the SPE paper's warning turned into a number.
3. **The flux-limit funnel is the bridge to quasar cosmology.** The
   H_E < 22.5 cut selects, at every z, only quasars above a
   Planck18-computed constant-luminosity line; turning quasars into real
   standard candles needs the non-linear X-ray–UV relation (Risaliti &
   Lusso 2019) or Mg II (Bisogni et al. 2018), whose reported >1.5-z
   Hubble-diagram tension (and its degeneracy with luminosity evolution,
   arXiv 2504.02040) is exactly what DR2-scale Euclid quasar samples are
   sized to test.

**What the clustering demo shows** (`quasar_clustering.png`) - the "other
comsological angle": instead of counting quasars, it measures how they
*clump* on the sky, which is the observable that connects directly to dark
matter and to Euclid's f_sigma8 mandate:

1. **A genuine clustering detection from a NIR slitless catalogue.** All
   538,806 rank-1 QSO candidates in the H-alpha window (0.9 <= z < 1.9;
   Fornax 320,558 + EDF-North 218,248) yield a clean power-law w(theta)
   from 0.05 to ~3 deg (`A_w = 0.0085 deg^(1-gamma)`, free-slope
   gamma = 1.72, gamma fixed 1.8 for the headline). No Q1 clustering
   measurement existed before this (Fu et al. 2026, arXiv 2512.08803,
   proposed exactly this use of the sample) - this is a first look at the
   machinery the 14,000 deg^2 EWS will run at full scale.
2. **The bias lands on the literature quasar sequence, at its upper edge.**
   Limber inversion with the measured dN/dz gives r0 = 9.8 h^-1 Mpc at
   z_eff = 1.48, hence b = 3.4 and a Sheth-Tormen host halo mass of
   ~3e12 h^-1 M_sun - the classical quasar host scale (Eftekharzadeh+15:
   ~2e12; Ross+09: (3.0 +- 1.6)e12). Being *above* Laurent+17's b = 2.45
   at nearly the same redshift is the expected contamination signature:
   interloping lower-z galaxies/aliases cluster more strongly in angle and
   inflate w(theta). The figure therefore does double duty - a cosmology
   preview AND a quantitative purity diagnostic for the candidate sample.
3. **The large-scale floor is the DR2 message.** Beyond ~3-4 deg w(theta)
   falls to zero/negative: footprint systematics and selection
   inhomogeneities (the exact systematics Laurent+17 had to weight against
   in eBOSS, here unweighted) take over. The BAO scale in this window is
   theta ~ 1.9 deg (r_d = 147 Mpc at chi ~ 4.4 Gpc) - so the figure pins
   down, in data, the angle where Euclid's own survey uniformity becomes
   the limiting apparatus. Everything needed for the RSD/f_sigma8 chain
   (bias x galaxy clustering) is present in DR1; what DR2 adds is the
   uniformity beyond that floor.

Caveats carried in the figure itself: candidate contamination dilutes and
distorts w(theta); convex-hull + occupancy-masked randoms idealise the
footprint; the matter P(k) is BBKS+Sugiyama (no-wiggle, ~10-20% shape
systematic on xi_m); Limber and gamma = 1.8 fixed follow the literature
convention for comparability.

Paper anchors: Laurent et al. 2017 (arXiv 1705.04718); Eftekharzadeh et al.
2015 (arXiv 1507.08380); Ross et al. 2009 (arXiv 0903.3230); White et al.
2012 (halo-mass picture); Fu et al. 2026 (arXiv 2512.08803, Q1 SPE).

---

## Example 5 - Quasars as dark-matter tracers: the three-way bias chain (`05_dark_matter/`)

**The question example 4 leaves open:** the autocorrelation bias b = 3.4
is only ever "something x matter power" - survey systematics inflate it
silently. This example closes the loop with a three-way bias comparison
chain on the same 538,806 Q1 quasar candidates: autocorrelation (Phase L,
upper envelope), cross-correlation with 1,956,737 rank-1 SPE galaxies
(galaxy-relative), and cross-correlation with the Planck 2015 CMB-lensing
convergence (absolute - immune to everything the Euclid selection does).

```bash
cd examples/05_dark_matter
python make_dm_crosscorr_demo.py <run_dir>   # caches + outputs; Planck lensing products auto-download once
```

**Key results in the committed outputs:**

| File | What it shows |
|---|---|
| `dm_crosscorr.png` | w_qk vs flat-sky Limber theory and the Han+19 (eBOSSxPlanck) bias; null-test points; the three-bias comparison |
| `dm_crosscorr_results.csv` | b_qq = 3.38, b_qgal = 5.22 +- 2.16, b_qkappa = -0.16 +- 1.21 (analytic); Delta-b^2 = 11.4 +- 8.2 systematic excess; galaxy-vs-lensing difference 2.2 sigma (shared SPE selection systematics) |
| `dm_crosscorr_wtheta.csv` | w(theta) + jackknife errors for all four correlations (qq, qg, gg, qk) |

Built honestly for DR1 depth: the lensing route does not yet *detect* the
signal (S/N 2.0 on the literature bias) but passes the 8-shift null test
(chi2/dof = 0.22), validates its kappa-kappa theory against Planck's own
nlkk data at the 12% level, and demonstrates exactly the pipeline that
becomes a real absolute-bias measurement at DR2 area (~30x, analytic error
~ +-0.2). Includes a documented explanation of why the jackknife is a naive
lower bound for w_qk (kappa modes larger than the patch never resample) and
why the null test uses the empirical shift-scatter (SPE selection structure
dominates the quasar map variance). No new dependencies; Planck klm alms
are synthesised to maps without healpy.

Paper anchors: Han et al. 2019 (arXiv 1809.04196); Geach et al. 2019
(arXiv 1902.06955); Planck 2015 XV (A&A 594, A15); Risso et al.
(arXiv 2504.10482).

---

## Example 6 - Extragalactic star clusters and strong lenses in Euclid DR1 (`06_extragalactic_clusters/`)

**The question:** examples 1-5 work the far end of the lensing regime
(cosmological hosts, galaxy Einstein rings, ~3e12 h^-1 Msun haloes). This
example works the rest of the ladder with DR1 data only - and its centrepiece
is a **blind strong-lens search with the pipeline's own methods**: no
confirmed-lens catalogue is used to select any showcase. The three showcase
systems (a lens around an *entire globular cluster*, a galaxy-with-quasar
close pair, and a massive-galaxy arc candidate) are found by the search
itself in DR1 data, imaged in VIS with no marker covering the target, and
labelled with OBJ_IDs + provisional IAU-style designations (prefix NQO).

Five parts (full science discussion in the example README):

1. **SLDE lenses x Euclid spectroscopy (literature benchmark only)** - of the
   576 expert-graded A/B candidates from the Q1 Strong Lensing Discovery
   Engine catalogue (Walmsley et al. 2025, arXiv:2503.15324; Zenodo 15025832),
   483 carry an NISP spectrum whose primary SPE solution is QUASAR (the
   "several hundred lensed AGN" predicted for DR1 by ECLIPSE, Lines et al.
   2026, arXiv:2611.15883). Used to contextualise the blind search (fig. 09),
   never to pick showcases.
2. **Blind globular-cluster photometry of NGC 1399** - SExtractor-style local
   background + local-RMS maps, matched-filter detection with the VIS PSF,
   concentration cut calibrated on stars, control field (NGC 1404),
   source-injection completeness inside the analysis annulus, coverage-
   corrected radial profile and a log-normal GCLF fit: 538 GC candidates,
   profile slope -1.1, GCLF width sigma = 1.15 +- 0.77 (Jordan+07: 1.2),
   ~3300 clusters extrapolated to the Dirsch+03 survey radius (6450 +- 700).
3. **Blind lens search D1 - close pairs (EDF-N)** - 21,353 deep-field quasar
   candidates (z > 1.5) x 1,178 bright deflectors (0.2 < z < 1.0) -> 26
   close pairs at 0.3-2.0" (More et al. 2016, arXiv:1509.06540). Flagship
   showcase (figs. 04/05): deflector OBJ 2690522872661859732 (z = 0.763,
   m = 18.23) + quasar candidate OBJ 2690532203661862668 (z = 6.071, S/N =
   173) at 1.72", provisional NQO J175612.5+661110; honestly framed (SIS
   theta_E = 0.94" for sigma = 220 km/s, so the source sits outside it), and
   the RGS band contains no strong line at these SPE z - stated, not
   overclaimed.
4. **Blind lens search D2/D3 - a GC lens and an arc candidate** - the 538 GCs
   x extended sources give 299 alignments < 2.5"; flagship: a m_VIS = 22.02
   (~2.0e6 Msun) globular cluster, NQO J033827.7-352721, with an extended
   m = 24.50 source 1.04" away (fig. 03) - the lens is visible, while its
   theta_E = 0.028" is mas-scale (He et al. 2018, arXiv:1707.01849). The arc
   search (azimuthal-subtraction + tangential-blob detection, Gavazzi+14
   arXiv:1404.4409; Jacobs+19 arXiv:1902.07071) over 13 bright EDF-N fields
   gives 9 candidates; flagship OBJ 2694469876661119153 (z = 0.419,
   NQO J175747.3+660643): tangential blob at r = 0.83" ~ theta_E for
   sigma ~ 214 km/s (fig. 06, unconfirmed candidate).
5. **The lensing regime and the M_GC-M_halo check** - theta_E vs mass from
   10^5 Msun clusters through NGC 6505 (O'Riordan et al. 2025,
   arXiv:2502.06505) and the ECLIPSE median (0.85") to the example-5 quasar
   halo (3e12 h^-1 Msun at z=1.48 -> 1.87"); M_GC/M_halo ~ 1e-4 for NGC 1399
   vs the Harris et al. 2017 (arXiv:1707.03632) ratio 4.4e-5, within the
   extrapolation uncertainty.

```bash
python examples/06_extragalactic_clusters/make_extragalactic_demo.py --run-dir <dir>
```

**Key results in the committed outputs:**

| File | What it shows |
|---|---|
| `01_ngc1399_vis_field.png` | unobstructed 260" DR1 VIS field: NGC 1399 and its GC swarm (no marker overlay) |
| `02_gc_population.png` | blind GC radial profile + injection completeness + GCLF fit vs the Jordan+07 expectation |
| `03_gclens_vis.png` | the globular-cluster lens candidate + its extended background source, unobstructed (NQO J033827.7-352721) |
| `04_quasarlens_vis.png` | the galaxy + z = 6.07 quasar candidate close pair at 1.72", unobstructed (NQO J175612.5+661110) |
| `05_quasarlens_spectra.png` | NISP RGS spectra of both pair components (in-band non-verification caveat stated) |
| `06_galaxylens_vis.png` | raw VIS + azimuthal residual of the arc candidate (NQO J175747.3+660643) |
| `07_lens_search_statistics.png` | blind-search statistics: pair separations, arc blobs, GC alignments |
| `08_lensing_regime.png` | theta_E vs lens mass across 8 decades, with the three showcase systems marked |
| `09_lens_sample_statistics.png` | SLDE literature benchmark vs the blind-search yield |
| `lens_search_close_pairs.csv` | D1: 26 galaxy-quasar close pairs |
| `lens_search_gc_alignments.csv` | D2: nearest 50 of 299 GC x extended-source alignments |
| `lens_search_arc_candidates.csv` | D3: 9 arc candidates from 13 searched fields |
| `gc_candidates_ngc1399.csv` | the blind GC candidate catalogue |
| `lensing_comparison.csv` | the mass ladder: single GC -> GC system -> NGC 6505 -> ECLIPSE median -> example-5 halo + our three candidates |

Paper anchors: Walmsley et al. 2025 (arXiv:2503.15324); Lines et al. 2026
(arXiv:2611.15883); O'Riordan et al. 2025 (arXiv:2502.06505); More et al.
2016 (arXiv:1509.06540); Gavazzi et al. 2014 (arXiv:1404.4409); Jacobs et al.
2019 (arXiv:1902.07071); He et al. 2018 (arXiv:1707.01849); Harris et al.
2017 (arXiv:1707.03632); Dirsch et al. 2003 (arXiv:astro-ph/0301223);
Jordan et al. 2007 (ApJS 169, 213); Blakeslee et al. 2009 (ApJ 694, 556);
Bertin & Arnouts 1996 (A&AS 117, 393).
## Example 7 - Lens SNR survey: the example-4 methodology applied to lenses (`07_lens_snr_survey/`)

**The question:** example 4 established *how well Euclid actually measures
quasars*; example 6 found three classes of lens systems blind in DR1 data.
This example closes the loop - it runs the **example-4 methodology (stratified
population -> catalogue S/N -> workbench re-measurement -> sensitivity ladder)
on the three lens classes**, and adds the VIS noise-reduction step that arc
searches are built on. Full methodology in the example README.

The three populations come from example 6's own blind searches (no
confirmed-lens catalogue is used): **Q** = 841 galaxy-quasar pairs < 5" from
the DR1 deep-field cross-match (source-quasar ESA SPE continuum S/N vs z_s);
**G** = 10 arc-search residual candidates from 13 bright EDF-N fields (blob
S/N vs deflector z, 8-sigma threshold); **C** = 1,282 blind GC candidates
around NGC 1399 (per-cluster photometric lensing signal (mu-1).S/N_src with
mu-1 ~ (theta_E/beta)^2).

```bash
python examples/07_lens_snr_survey/make_lens_snr_survey.py --run-dir <dir>
```

**Key results in the committed outputs:**

| File | What it shows |
|---|---|
| `lens_snr_population.png` | (a) class-Q source S/N vs z_s with binned median + 16-84% bands and the example-6 lens cut; (b) class-G blob S/N vs z (8-sigma line); (c) class-C photometric lensing S/N vs m_VIS - every candidate far below 3 sigma |
| `lens_geometry_guide.png` | (a) separation vs SIS theta_E with the sep = 2 theta_E and sep = theta_E loci; (b) the resolution wall: theta_E of the three classes against the 0.16" VIS PSF |
| `vis_denoise_qc.png` | flagship arc field raw vs PSF-matched significance map (2.41x per-beam gain), arc-search annulus marked |
| `compound_classes_snr.png` | the wide compound survey: SNR(z) for the five compound classes (Q+L, GC+L, GC+Q+L, Q+G+L, GC+G+L) |
| `compound_survey_population.csv` | the compound-survey population table |
| `fornax_qso_population.csv` | committed fallback: 1,417 wide-SPE quasar candidates within 5' of NGC 1399 |
| `lens_snr_population.csv` | the three-class population table |
| `lens_spectra_remeasure.csv` | workbench per-bin S/N of the flagship NISP spectra (z = 6.071 source: 10.6/bin; arc deflector z = 0.419: 19.9/bin; pair deflector: non-detection, recorded) |
| `pair_population.csv` | committed class-Q fallback (841 pairs) |

Headline: class Q is **source-limited** (S/N falls with z_s as in example 4;
by z > 5 the lens evidence must be geometric), class G is **detection-limited**
(all blobs > 8 sigma, radii imply sigma_SIS ~ 200-250 km/s), and class C is
**unreachable per object, reachable in aggregate** (brightest GC: ~0.03 sigma
photometric, ~0.1 mas astrometric - the quantitative case for GC-lens
stacking, He et al. 2018, arXiv:1707.01849). The VIS denoising step follows
the classical recipe - sigma-clipped noise-based sky (Akhlaghi & Ichikawa
2015, arXiv:1505.01664) + a Gaussian filter matched to the 0.16" VIS PSF with
exact noise propagation - implemented as
`nisp_quasar_workbench.denoise_vis_snr_map` and applied to the example-6
showcase VIS displays (figures 01/04/06 there, captioned as denoised).

**The wide compound survey** (`compound_classes_snr.png`): five compound
lens-system classes, each with its own SNR(z) study - (1) quasar + lens (the
841 pairs), (2) GC + lens (alignments flat in z_l), (3) GC + quasar + lens:
the Fornax field IS in DR1 (1,417 wide-SPE quasar candidates within 5' of
NGC 1399), giving 2 GC x quasar alignments < 5" (closest 3.59", lensing
S/N << 1 sigma; PA-randomised null 1.4 +/- 1.2, p = 0.41 - chance, as the
mas-scale expectation demands), (4) quasar + nearby-galaxy lens (the 26
lens-cut pairs; the galaxy lens boosts the quasar S/N by ~60% median via
mu = 1 + 2 theta_E/beta), and (5) GC + nearby galaxy + lens (the NGC 1399
compound: the sigma = 340 km/s halo carries the signal, the GC system
perturbs it at the 1e-5 level).

Paper anchors: McCracken et al. 2025 (arXiv:2503.15303); Le Brun et al. 2025
(arXiv:2503.15308); Gabarra et al. 2023 (A&A 676, A34); Akhlaghi & Ichikawa
2015 (arXiv:1505.01664); Jimenez Munoz et al. 2021 (arXiv:2104.12752); He et
al. 2018 (arXiv:1707.01849); Walmsley et al. 2025 (arXiv:2503.15324).

## Example 8 - Galaxy-cluster lens survey: spectroscopic clusters, magnification, and the ultramassive-quasar search (`08_cluster_lens_survey/`)

**The question:** examples 6-7 went down the deflector mass function
(galaxies, globular clusters). Example 8 goes back up, to the deflectors that
dominate the strong-lensing optical depth: galaxy clusters. It builds a
cluster catalogue blind from the DR1 spectroscopic catalogues (no cluster
input catalogue, no confirmed-lens selection), measures halo masses, cross-
matches every background quasar candidate onto every halo, and uses the
alignments twice - as the sixth compound class of the SNR(z) survey and as
the geometric magnification prior for the ultramassive-quasar search.
Full methodology in the example README.

The pipeline: FoF in overlapping redshift slices (900 km/s, 0.40 Mpc link
with percolation control in the dense EDF-N deep field), biweight sigma_v,
M200 from Evrard et al. 2008 (arXiv:0805.2416), r200 from Carlberg et al.
1997 (astro-ph/9706015), SIS theta_E and mu per alignment; then the top-20
Mg II-band quasars (3.5 < z < 5.7) get single-epoch M_BH from their real RGS
spectra (Vestergaard & Osmer 2009, arXiv:0904.4692) with the cluster
magnification bounding the intrinsic mass to [M/sqrt(8), M] (Saturni et al.
2016, arXiv:1512.03195). The six-class summary figure follows the
per-population grid style of Smethurst et al. 2015 (arXiv:1501.05955).

```bash
python examples/08_cluster_lens_survey/make_cluster_lens_survey.py --run-dir <dir>
# or fully offline from the committed catalogues:
python examples/08_cluster_lens_survey/make_cluster_lens_survey.py --run-dir <dir> --no-download
```

**Key results in the committed outputs:**

| File | What it shows |
|---|---|
| `cluster_population.png` | FoF membership vs z (colour sigma_v), M200 vs z with the Evrard calibrations, theta_E(z_s=2) vs the VIS PSF, and the surface density vs the Bergamini+25 Q1 strong-lensing-cluster yield (arXiv:2503.15330) |
| `background_qso_magnification.png` | the alignment plane mu vs theta/theta_E, SNR(z_s) of cluster-field vs field quasars, the mu pile-up, counts vs theta_E |
| `mbh_ultramassive.png` | single-epoch M_BH vs z with the sqrt(mu) envelope and the 1e10 Msun ultramassive line; the virial plane |
| `six_class_snr.png` | the six compound classes (ex-7 five + cluster lens) in one SNR(z_s) grid |
| `cluster_lens_showcase.png` (+`_diagnostic`) | wide, centred, denoised VIS cutout of the strongest cluster lens, NQO CL J055543.0-445011 (theta_E = 9.84" at z_s = 2); circle only on the diagnostic |
| `cluster_candidates.csv` | the 20-cluster catalogue |
| `field_qso_snr_sample.csv` | committed fallback (5,000 of 56,176 field quasars) |
| `mbh_ultramassive.csv` | the Mg II M_BH table (6 measured, 1 ultramassive at 2.3e10 Msun) |
| `bergamini_q1_cluster_lenses.csv` | number-density benchmark excerpt (14 unique P_lens = 1 rows) |
| `ex8_summary.json` | survey summary |

Headline: 20 spectroscopic cluster candidates (z = 0.06-0.99, median M200 =
1.1e14 Msun, 11 above 1e14), 40,856 cluster-quasar alignments, and one
ultramassive candidate - OBJ -546056330354136604 (z = 4.134) at M_BH =
2.3e10 Msun (recorded caveat: FWHM = 12,909 km/s extrapolates the single-
epoch calibration; candidate, not confirmation). The blind cluster number
density (~27 deg^-2 for sigma_v > 120 km/s) sits two orders of magnitude
above the strong-lensing-selected yield of Bergamini et al. 2025 - strong
lensing is a rare projection of the halo population, not a separate one.

## Reproducing from scratch

```bash
git clone https://github.com/aGnRechter22/nisp-quasar-observatory
cd nisp-quasar-observatory
pip install -r requirements_nisp.txt
# then the commands above; Examples 1, 2, 4, 5 and 6 need network access to
# eas.esac.esa.int (TAP + cutout + spectrum services) and, for Example 5,
# the ESA Planck archive (lensing products, downloaded once and cached);
# Example 7 runs offline (committed catalogues) and downloads only the
# flagship spectra + one VIS cutout when run in full
```

See the top-level README for the full feature documentation,
literature grounding of every confidence note, and the current limitations
(no quantitative PSF–host decomposition; cutouts require mosaic coverage of
the position; red-grism redshifts outside the Hα window are continuum-driven).
