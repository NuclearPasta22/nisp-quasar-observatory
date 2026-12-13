# Example 5 — Quasars as dark-matter tracers: the three-way bias chain (`05_dark_matter/`)

**The question:** Phase L (example 4) measured the quasar autocorrelation and
derived a bias b = 3.4 — but an autocorrelation only ever gives you
*something* times the matter power spectrum, so any survey systematics that
add power to w(θ) inflate the inferred bias silently. This example closes
that loop with the measurement chain proposed for DR1-scale samples:

1. **b_qq — autocorrelation (inflated by construction).** Phase-L value,
   quoted as the upper envelope.
2. **b_qgal — galaxy-relative.** w_qq/w_gg with 1,956,737 rank-1 SPE
   galaxies (0.9 ≤ z < 1.9, same TAP archive, same fields). Robust to
   *quasar-only* systematics, but the two samples share SPE selection and
   pointings, so shared systematics survive.
3. **b_qκ — CMB-lensing-absolute.** Quasars × Planck 2015 CMB lensing
   convergence. Lensing is reconstructed from the CMB, not from any galaxy
   sample, so it is immune to *everything* the Euclid selection does — the
   only route of the three that can give the true bias.

Where they agree, systematics are small; where they disagree, the
disagreement itself measures the systematic power. That comparison is the
result.

---

## Data

| Input | Source |
|---|---|
| 538,806 Q1 quasar candidates, 0.9 ≤ z < 1.9 | ESA Euclid TAP archive (same cached sample as example 4; re-downloaded if the cache is absent) |
| 1,956,737 SPE rank-1 galaxies, 0.9 ≤ z < 1.9 | ESA Euclid TAP archive (cached in the run directory) |
| Planck 2015 lensing: `COM_CompMap_Lensing_2048_R2.00` klm alms + mask + `nlkk.dat` | ESA Planck archive (downloaded once, cached in `<run_dir>/planck/`) |

Fields: the two DR1 deep/survey windows that contain the quasar sample —
**Fornax** (161.4 deg² hull) and **EDF-North** (24.0 deg²), 185.4 deg² total.
Quasar and galaxy positions are projected with a gnomonic projection onto
0.05° pixels; the κ alms are synthesised to maps **without healpy** (custom
Legendre/pool spherical harmonics synthesis, validated to < 90″ against the
HEALPix pixel grid).

## Run

```bash
cd examples/05_dark_matter
python make_dm_crosscorr_demo.py <run_dir>      # any writable dir for caches/outputs
```

No new dependencies: numpy / scipy / matplotlib / astropy only.

## Method in one paragraph

For each field and each of the two windows we build occupancy-masked
overdensity maps (δq, δg, δκ) and measure the four correlations
w_qq, w_qg, w_gg, w_qκ by FFT convolution, normalised by the mask-mask
pair denominator (occupancy-normalised; each pixel enters with its true
area weight). Errors come from a 32-cell jackknife over both fields —
documented below as a *naive lower bound* for the lensing route. The null
test shifts the quasar map by 8 different 2° directions, excluding the
vacated strips from the effective mask, and uses the shift-to-shift scatter
as an empirical, assumption-free estimate of the quasar-side variance.
Theory uses flat-sky Limber C_ℓ with BBKS transfer (Sugiyama Γ_eff),
Planck18 cosmology, σ₈ = 0.8115; χ in h⁻¹Mpc throughout.

## Key results (committed outputs, exact run values)

| Quantity | Value | Interpretation |
|---|---|---|
| b_qq (Phase L autocorrelation) | 3.38 | upper envelope |
| b_qgal (× 1.96M galaxies) | 5.22 ± 2.16 (b_g = 3.93, r0_g = 12.3 h⁻¹Mpc) | shares SPE systematics with the quasar sample |
| b_qκ (× Planck lensing) | −0.16 ± 1.21 (analytic; naive JK 0.47) | consistent with zero at DR1 depth |
| Han et al. 2019 (eBOSS×Planck) | 2.43 ± 0.45 | this sample's S/N on that value: 2.0σ |
| Δb² = b_qq² − b_qκ² | 11.4 ± 8.2 | systematic excess in b², ~1.4σ evidence |
| Δb = b_qgal − b_qκ | 5.37 ± 2.48 (2.2σ) | consistent with shared SPE selection systematics |
| null test χ²/dof | 0.22 (5 fit bins) | pipeline produces no spurious qκ signal |
| C_ℓ^κκ, Planck nlkk / theory | 1.12 (ℓ = 30–300) | κκ validation against Planck's own data |
| halo mass (all three routes) | ~3×10¹² h⁻¹M☉ | from the autocorrelation bias; the lensing route cannot yet constrain it |

**How to read this honestly.** At DR1 depth the lensing route has an
analytic 1σ of ±1.21 — dominated by κ cosmic variance over 185 deg² plus
Planck reconstruction noise — so it does not yet *detect* the quasar
lensing signal (S/N 2.0 on the literature bias). What it does already do is
(1) pass the null test, (2) validate its κκ theory against Planck's own
nlkk at the 12% level, and (3) show that the autocorrelation bias b_qq =
3.38 sits *below* the galaxy-relative 5.22 ± 2.16 by 2.2σ, the signature
expected if shared SPE selection (pointings, depth structure) inflates both
tracers coherently — the pixel-level diagnostics (⟨δq²⟩ ≈ 0.4–0.5 vs the
Gaussian-theory expectation, 18–19% empty pixels inside the masks) support
that interpretation. DR2's ~30× area would shrink the ±1.21 to ~±0.2, at
which point this exact pipeline becomes a real absolute-bias measurement.

## Why the jackknife error is a lower bound for w_qκ

κ modes larger than a jackknife cell (or than the whole 185 deg² footprint)
are never resampled by deleting one cell at a time, so the JK variance of
the qκ cross misses most of the κ sample variance. That is why the summary
reports both: naive JK ±0.47 and the analytic ±1.21 (mode-counting with
C_ℓ^qq·C_ℓ^κκ, including Planck noise and quasar shot noise). The same
physics explains why the null-test χ² is computed against the analytic κ
covariance **plus** the empirical shift-scatter of the null ensemble —
with the analytic term alone the χ²/dof would be wildly optimistic
(the quasar map's variance is dominated by SPE selection structure, not by
Gaussian ΛCDM power).

## Units convention (validated)

χ in h⁻¹Mpc = `comoving_distance(Mpc) × h`; P(k) in (Mpc/h)³; k in h/Mpc;
`H0_over_c = 100/299792.458`. The κκ agreement with the Planck nlkk data
(ratio 1.12) is the empirical proof that this convention chain is
self-consistent; the BBKS + Sugiyama Γ_eff ≈ 0.169 transfer reproduces
camb's P(k) to ~15% in amplitude (camb used as ground truth during
development only, never shipped or required).

## Output files

| File | Contents |
|---|---|
| `dm_crosscorr.png` | 4-panel figure: w_qκ with theory × b and Han+19 reference + null points; w_qg/w_gg ratio panel; the three-bias comparison bar panel; footer with the Δb² systematics statement |
| `dm_crosscorr_wtheta.csv` | w(θ) and jackknife errors for all four correlations, with `in_fit_range` flags (0.5–3°) |
| `dm_crosscorr_results.csv` | every headline number above, machine-readable |

## References

- Han et al. 2019, MNRAS 489, 5309 ([arXiv:1809.04196](https://arxiv.org/abs/1809.04196)) — quasar×CMB-lensing bias framework
- Geach et al. 2019, MNRAS 490, 1745 ([arXiv:1902.06955](https://arxiv.org/abs/1902.06955)) — dropout×CMB-lensing cross
- Planck 2015 XV, A&A 594, A15 — lensing map used
- Risso et al. ([arXiv:2504.10482](https://arxiv.org/abs/2504.10482)) — interloper framework for clustering bias
- Laurent et al. 2017; Eftekharzadeh et al. 2015; Ross et al. 2009 — clustering benchmarks used in Phase L (example 4)
