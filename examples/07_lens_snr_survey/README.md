# Example 7 — Lens SNR survey: the example-4 quasar methodology applied to lenses

**The question:** example 4 established *how well Euclid actually measures
quasars* — a redshift-stratified population from the ESA catalogue, an
independent re-measurement of real NISP spectra with this workbench, and a
sensitivity ladder against the published instrument limits. This example runs
the **same four-step methodology on the three lens classes that example 6
found blind in DR1 data**, and adds the VIS noise-reduction step that arc and
lensed-image searches are built on.

The three populations (all from example 6's own blind searches — no
confirmed-lens catalogue is used):

| class | system | population | signal measured |
|---|---|---|---|
| **Q** | quasar lenses | 841 galaxy–quasar pairs < 5″ (21,353 SPE quasar candidates z > 1.5 × 1,178 bright deflectors 0.2 < z < 1.0 in the DR1 deep field) | ESA SPE continuum S/N of the *source* vs z_s; separation vs SIS θ_E (σ = 220 km/s) |
| **G** | galaxy lenses | 10 arc-search residual candidates (13 bright EDF-N fields, azimuthal-subtraction + tangential-blob detection) | blob S/N vs deflector z; blob radius vs θ_E at an assumed z_s = 1.5 |
| **C** | globular-cluster lenses | 1,282 blind GC candidates around NGC 1399 (z = 0.0048) | per-cluster photometric lensing signal (μ−1)·S/N_src and the mas-scale astrometric shift θ_E²/β |

## The survey, step by step (this is the "how to" — then it is applied)

1. **Stratified population.** Cross-match the example-6 search catalogues
   (class Q live from the TAP caches, classes G/C from the committed
   catalogues) and record, per member, the redshifts, the catalogue S/N and
   the geometric scale (separation, blob radius, Einstein radius).
2. **Signal-to-noise per class.** Each class has a physically different
   observable, so the S/N definition differs:
   - *Q*: the source must be spectroscopically confirmable → ESA SPE
     continuum S/N (binned median + 16–84% bands, exactly the example-4
     panel-A treatment);
   - *G*: the arc must be detectable against the deflector's azimuthally
     symmetric light → residual-blob S/N (8σ detection threshold, as in
     example 6's D3 search);
   - *C*: the lensing signal is a magnification excess
     (μ−1 ≈ (θ_E/β)² for a point mass) times the source S/N → per-cluster
     photometric S/N, with the astrometric shift θ_E²/β as the second
     (even less reachable) observable.
3. **Workbench re-measurement.** The flagship systems' real NISP RGS spectra
   are downloaded and re-measured with the workbench's own per-bin S/N
   (identical to the quasar survey): source quasar z = 6.071 → S/N 10.6/bin,
   arc deflector z = 0.419 → S/N 19.9/bin; the pair deflector's continuum
   sits below the noise in the pipeline bins (recorded as a non-detection,
   not dropped).
4. **Sensitivity ladder.** The measured signals are compared against the
   published limits: VIS PSF FWHM = 0.16″ and 10σ depth I_E = 25.6 (Q1 VIS
   processing, McCracken et al. 2025, arXiv:2503.15303), the NISP red-grism
   Hα flux limit 2 × 10⁻¹⁶ erg/s/cm² and the 89% success window 0.9 < z < 1.8
   (Le Brun et al. 2025, arXiv:2503.15308), and the 3.5σ continuum limits
   H = 19.5/20.8 (Gabarra et al. 2023).
5. **VIS noise reduction.** Arc searches live or die on the noise handling.
   `nisp_quasar_workbench.denoise_vis_snr_map` implements the classical
   recipe: sigma-clipped, noise-based sky removal (NoiseChisel principle,
   Akhlaghi & Ichikawa 2015, arXiv:1505.01664), then a Gaussian filter
   **matched to the VIS PSF** (0.16″ FWHM), with exact noise propagation
   (√Σk²) so the returned map is a calibrated per-pixel significance. For the
   Q1 VIS sampling this is a **2.41× significance gain per resolution
   element** for PSF-scale features. Honest caveat baked into the docstring
   and the figure: the dither-stacked MER frames have weakly correlated pixel
   noise which is *not* modelled (for the correlation treatment in the
   Euclid detectors see Jimenez Munoz et al. 2021, arXiv:2104.12752), so the
   map is a detection/QC product, not a photometric uncertainty.

## Part 2: the wide compound survey (five lens-system classes)

Example 6's blind searches define five compound lens systems, and each gets
its own SNR(z) study in the example-4 panel treatment (scatter + binned
median + 16-84% bands, figure `compound_classes_snr.png`):

| # | class | population | SNR(z) observable | headline |
|---|---|---|---|---|
| 1 | **Q+L** quasar + lens | 841 galaxy-quasar pairs < 5" | source-quasar SPE S/N vs $z_s$ | S/N declines with $z_s$; the lens cut concentrates the geometrically consistent pairs |
| 2 | **GC+L** GC + lens | 50 committed GC x extended-source alignments (299 in the run) | photometric lensing S/N vs $z_l$ | flat in $z_l$ by construction ($D_{ls}/D_l$ frozen at Fornax) |
| 3 | **GC+Q+L** GC + quasar + lens | **1,417 SPE quasar candidates (wide tables, z > 1.5) within 5' of NGC 1399** x 1,282 GCs | quasar S/N vs $z_s$ + per-pair lensing S/N | the channel is OPEN in DR1: 2 alignments < 5" (closest 3.59"), both with lensing S/N << 1 sigma; PA-randomised null 1.4 +- 1.2 (p = 0.41) -- chance alignments, as the mas-scale lensing expectation demands |
| 4 | **Q+G+L** quasar + nearby-galaxy lens | the 26 lens-cut close pairs | observed S/N vs $z_s$ + SIS-magnified S/N (mu = 1 + 2$\theta_E$/beta) | the galaxy lens boosts the quasar S/N by ~60% (median) |
| 5 | **GC+G+L** GC + nearby galaxy + lens | the NGC 1399 compound (sigma = 340 km/s halo + GC system) | halo lensing S/N vs $z_s$ at beta = 5" | the halo carries the signal; the GCs perturb it at the 1e-5 level |

Class 3 is the surprise: the Fornax field IS in the DR1 footprint (wide
spectro tables, unlike the deep fields of class 1), so the GC-lensed-quasar
channel can actually be tested - and the test says the alignments are
chance, quantitatively consistent with the He+18 (arXiv:1707.01849)
resolution-wall expectation.

## What the survey says (headline science)

- **Class Q is source-limited, not geometry-limited.** The pairs split cleanly
  at sep ≈ 2θ_E: most < 5″ pairs are *projectal coincidences* (source far
  outside the Einstein radius), while the example-6 lens cut (0.3–2″) already
  concentrates the geometrically consistent pairs. The source S/N declines
  with z_s exactly as in the quasar survey — by z ≳ 5 the sources are
  VIS dropouts whose lensing evidence must come from imaging geometry, not
  spectroscopy.
- **Class G is detection-limited.** All 10 residual blobs clear 8σ (median
  ~129σ), but their radii (0.7–1.0″) only imply σ_SIS ~ 200–250 km/s —
  consistent with massive ellipticals; none is individually a confirmed ring.
- **Class C is unreachable per object, reachable in aggregate.** The brightest
  blind GC candidate gives a photometric lensing signal of ~0.03σ and an
  astrometric shift of ~0.1 mas — 3 orders of magnitude below the VIS PSF.
  This is the quantitative statement behind example 6's stacking approach
  (He et al. 2018, arXiv:1707.01849): for GC lensing the population
  *statistics* are the observable.

## Files

| File | What it shows |
|---|---|
| `lens_snr_population.png` | (a) class-Q source S/N vs z_s with binned median + 16–84% bands and the example-6 lens cut highlighted; (b) class-G blob S/N vs deflector z with the 8σ threshold; (c) class-C per-GC photometric lensing S/N vs m_VIS — every candidate ≪ 3σ |
| `lens_geometry_guide.png` | (a) observed separation vs SIS θ_E with the sep = 2θ_E and sep = θ_E loci (pairs + arc blobs); (b) the resolution wall: θ_E distributions of the three classes against the 0.16″ VIS PSF |
| `vis_denoise_qc.png` | the flagship arc field raw (MTF display) vs PSF-matched significance map, with the 2.41× per-beam gain and the arc-search annulus marked |
| `compound_classes_snr.png` | the wide compound survey: five panels (a-e), one SNR(z) study per compound class (Q+L, GC+L, GC+Q+L, Q+G+L, GC+G+L) |
| `compound_survey_population.csv` | the compound-survey population table (class QL/QGL/GCL/GCQL/GCGL, z, S/N, geometry, note) |
| `fornax_qso_population.csv` | committed fallback: the 1,417 wide-SPE quasar candidates within 5' of NGC 1399 |
| `lens_snr_population.csv` | the full three-class population table (class, z, S/N, geometry, note) |
| `lens_spectra_remeasure.csv` | workbench per-bin S/N of the flagship spectra |
| `pair_population.csv` | committed class-Q fallback (841 pairs, built from the DR1 deep-field SPE × MER cross-match) |

## Running

```bash
# full run (needs the example-6 caches for the pair cross-match; downloads
# the flagship spectra + one VIS cutout of the arc field)
python examples/07_lens_snr_survey/make_lens_snr_survey.py --run-dir <dir>

# offline: committed catalogues + committed re-measurement table; the
# denoise QC figure is skipped cleanly if no VIS cutout is cached
python examples/07_lens_snr_survey/make_lens_snr_survey.py --run-dir <dir> --no-download
```

Paper anchors: McCracken et al. 2025 (arXiv:2503.15303); Le Brun et al. 2025
(arXiv:2503.15308); Gabarra et al. 2023 (A&A 676, A34); Akhlaghi & Ichikawa
2015 (arXiv:1505.01664); Jimenez Munoz et al. 2021 (arXiv:2104.12752);
He et al. 2018 (arXiv:1707.01849); Walmsley et al. 2025 (arXiv:2503.15324);
More et al. 2016 (arXiv:1509.06540); Gavazzi et al. 2014 (arXiv:1404.4409).
