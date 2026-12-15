# Example 8 — Galaxy-cluster lens survey: spectroscopic clusters, magnification, and the ultramassive-quasar search

**The question:** examples 6 and 7 pushed the lens search down to galaxy and
globular-cluster scale deflectors. This example goes back **up** the halo mass
function, to the deflector class that dominates the strong-lensing optical
depth: galaxy clusters. It builds a cluster catalogue *from scratch* out of
the DR1 spectroscopic catalogues (no cluster input catalogue, no confirmed-lens
selection), measures each halo's mass scale, points every background quasar
candidate in the same fields at every halo, and then uses the alignments twice:
as a magnification survey (the sixth compound class from example 7) and as a
*geometry prior* for the ultramassive-quasar search — single-epoch black-hole
masses for the brightest Mg II-band quasars in DR1, with the cluster
magnification bounding the intrinsic mass.

## The survey, step by step

1. **Cluster finding (blind, spectroscopic).** Per field (Fornax wide,
   EDF-S wide, EDF-N deep; radius 0.28°), all SPE galaxies with
   `spe_z_err < 0.0025` and 0.02 < z < 1.0 are FoF-linked in overlapping
   redshift slices (Δz = 2 × 900 km/s / c × (1+z), link 0.40 Mpc; the link is
   halved when one component percolates more than half the slice — the dense
   EDF-N deep field needs this percolation control). Components sharing
   members across slices are merged; two refinement passes apply |Δv| <
   1500 km/s about the median and R < 1 Mpc about the brightest member (the
   BCG candidate); survivors keep N ≥ 8, σ_v > 120 km/s, and are rejected as
   unbound supergroups if the raw velocity std exceeds 1500 km/s.
2. **Halo mass scale.** σ_v is the biweight scale (Beers, Flynn & Gebhardt
   1990, AJ 100, 32); M200 = 1.15 × 10¹⁵ (σ_v/1082 km/s)³ M☉ comes from the
   Evrard et al. (2008, arXiv:0805.2416) calibration (h-rescaled to the
   workbench cosmology), r200 = √3 σ_v / (10 H(z)) from Carlberg, Yee &
   Ellingson (1997, astro-ph/9706015). θ_E follows from the SIS model
   (Narayan & Bartelmann 1996, astro-ph/9606001): θ_E = 4π (σ_v/c)² D_ls/D_s.
3. **Background-quasar alignments.** Every rank-0 quasar candidate (z > 0.4)
   in the three fields is projected onto every cluster; sources with
   z_s > z_cl + 0.1 and transverse impact parameter b < 3 r200 enter the
   magnification survey with b in arcsec, θ/θ_E and the SIS magnification
   μ = 1/(1 − (θ_E/b)²) (μ_tot = 2 inside the critical curve).
4. **Ultramassive-quasar search.** The 20 brightest rank-0 quasars with
   3.5 < z < 5.7 (Mg II λ2799 inside the RGS 1.206–1.892 μm band) have their
   real RGS spectra downloaded; λLλ(3000 Å) is measured from the continuum and
   the Mg II FWHM from a Gaussian in velocity space (LSF removed in
   quadrature). M_BH = 10^6.86 (λLλ/10⁴⁴)⁰·⁵ (FWHM/2000 km/s)² is the
   Vestergaard & Osmer (2009, arXiv:0904.4692) single-epoch estimator; the
   strongest cluster within 3 r200 of the line of sight provides a geometric
   magnification μ, bounding the intrinsic mass to [M_BH/√8, M_BH]
   (Saturni et al. 2016, arXiv:1512.03195). The ultramassive threshold
   M_BH ≥ 10¹⁰ M☉ follows Nightingale et al. (2023, arXiv:2303.15514); the
   z = 8.13 lensed quasar of arXiv:2611.31385 shows why DR1 lensing
   systematics matter at the top of the mass function.
5. **The six-class combination.** The example-7 compound classes (Q+L, Q+G+L,
   G+arc, GC+Q+L, GC+G+L) plus the new cluster class are drawn in one
   Smethurst-style per-population grid (scatter + Greys hexbin density +
   binned median with 16–84% bands; Smethurst et al. 2015,
   arXiv:1501.05955).

## Files

| File | What it shows |
|---|---|
| `cluster_population.png` | (a) FoF membership vs z, coloured by σ_v; (b) M200 vs z with the three Evrard+08 σ_v calibrations; (c) θ_E(z_s=2) vs z against the 0.16″ VIS PSF; (d) cumulative surface density vs the Bergamini+25 Q1 yield |
| `background_qso_magnification.png` | (a) μ vs θ/θ_E for the alignments; (b) SNR(z_s): cluster-field quasars vs the full field; (c) the μ distribution against the SIS pile-up; (d) background-quasar counts vs cluster θ_E |
| `mbh_ultramassive.png` | (a) single-epoch M_BH vs z with the √μ envelope and the 10¹⁰ M☉ line; (b) the virial plane (FWHM–λLλ grid) behind the estimator |
| `six_class_snr.png` | the six compound classes, source S/N vs z_s, in the Smethurst-style grid |
| `cluster_lens_showcase.png` (+`_diagnostic`) | wide, centred, denoised VIS cutout of the strongest cluster lens (θ_E = 9.84″ at z_s = 2); the dashed circle lives only on the diagnostic panel |
| `cluster_candidates.csv` | the 20-cluster catalogue (BCG coordinates, OBJ ID, σ_v, M200, r200) |
| `field_qso_snr_sample.csv` | committed fallback: 5,000 of the 56,176 field-quasar candidates |
| `background_qso_magnification.csv` | the full alignment table (written to the run dir live) |
| `mbh_ultramassive.csv` | the 20-target Mg II sample: λLλ(3000), FWHM, M_BH, μ bound, ultramassive flag |
| `bergamini_q1_cluster_lenses.csv` | number-density benchmark: 14 unique P_lens = 1 rows excerpted from the Bergamini+25 Q1 catalogue tables (arXiv:2503.15330) |
| `ex8_summary.json` | one-line survey summary |

## Headline results

- **20 spectroscopic cluster candidates** (Fornax 5, EDF-S 11, EDF-N 4),
  z = 0.06–0.99, median σ_v = 507 km/s, median M200 = 1.1 × 10¹⁴ M☉,
  **11 above 10¹⁴ M☉** (richest: NQO CL J055543.8−444810, σ_v = 865 km/s,
  M200 = 5.6 × 10¹⁴ M☉ at z = 0.857). The showcase is the strongest-θE
  system, NQO CL J055543.0−445011 (θ_E = 9.84″ at z_s = 2). Number density
  ≈ 20/0.74 deg² ≈ 27 deg⁻² for σ_v > 120 km/s — two orders of magnitude above
  the *strong-lensing-selected* yield of Bergamini et al. 2025
  (arXiv:2503.15330): 83 lenses with P_lens > 0.5 over 63.1 deg² ≈ 1.3 deg⁻²,
  14 secure ≈ 0.22 deg⁻² — consistent with strong lensing being a rare
  projection of the halo population this survey finds blindly.
- **40,856 cluster–quasar alignments** (22,868 of 56,176 field quasars lie
  within 3 r200 of at least one detected cluster). The strongest-lensing
  systems are the low-z, high-σ_v clusters, exactly as the SIS scaling
  predicts; the θ/θ_E–μ plane follows the SIS curve with the expected pile-up
  near the critical curves.
- **One ultramassive candidate**: OBJ −546056330354136604 (z = 4.134) gives
  M_BH = 2.3 × 10¹⁰ M☉ (FWHM = 12,909 km/s, λLλ(3000) = 5.9 × 10⁴⁷ erg/s),
  above the 10¹⁰ M☉ ultramassive threshold *before* any magnification
  correction; no detected cluster sits on that line of sight (μ = 1), so the
  intrinsic mass is the observed one. The caveat is real and recorded: at
  FWHM ≈ 13,000 km/s the single-epoch estimator is extrapolating beyond its
  calibration sample (Vestergaard & Osmer 2009), and DR1 RGS line profiles at
  these z are broad-line diagnostics only — this is a *candidate* for
  follow-up, not a confirmation.

## Honest caveats

- The clusters are **unconfirmed SPE-rank FoF candidates**, not X-ray or
  weak-lensing-selected clusters; contamination (chance alignments along the
  line of sight, filament segments) is expected at the tens-of-percent level
  for N ≈ 8 systems. σ_v for the smallest groups is uncertain by ~30%.
- The SIS magnifications are **geometric** (single halo, spherical, no
  external shear, no mass-sheet degeneracy); Saturni et al. 2016 quantify the
  μ uncertainty of such estimates at up to ~1 dex for individual systems.
- The M_BH values are **single-epoch estimates on DR1 RGS spectra**: the Mg II
  line is in-band but the RGS resolution understates the LSF correction at
  FWHM ≲ 1000 km/s, and only 6 of the 20 brightest targets have enough
  good-quality pixels in the observed Mg II window to fit (the remainder are
  recorded as "Mg II not fitted", never dropped).
- The Bergamini+25 catalogue is used **only as a number-density benchmark**
  (its published excerpt is committed as
  `bergamini_q1_cluster_lenses.csv`); no confirmed lens was selected,
  per the workbench rule.

Paper anchors: Beers, Flynn & Gebhardt 1990 (AJ 100, 32); Evrard et al. 2008
(arXiv:0805.2416); Carlberg, Yee & Ellingson 1997 (astro-ph/9706015); Narayan
& Bartelmann 1996 (astro-ph/9606001); Bergamini et al. 2025 (arXiv:2503.15330);
McCracken et al. 2025 (arXiv:2503.15303); Vestergaard & Osmer 2009
(arXiv:0904.4692); Saturni et al. 2016 (arXiv:1512.03195); Nightingale et al.
2023 (arXiv:2303.15514); Smethurst et al. 2015 (arXiv:1501.05955).

```bash
python examples/08_cluster_lens_survey/make_cluster_lens_survey.py --run-dir <dir>
# offline (committed catalogues + committed M_BH table, no archive calls):
python examples/08_cluster_lens_survey/make_cluster_lens_survey.py --run-dir <dir> --no-download
```
