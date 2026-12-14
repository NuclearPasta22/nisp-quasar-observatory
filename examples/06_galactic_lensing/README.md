# Example 6 — Near-field vs far-field lensing: the Galactic bulge meets Q1 (`06_galactic_lensing/`)

**The question:** examples 1–5 all work the *far* end of the lensing regime —
cosmological quasar hosts, galaxy-scale Einstein rings, dark-matter haloes of
~10¹² h⁻¹M☉ inferred from correlations. Euclid also stares at the *near* end:
the Galactic bulge, where the lenses are **clusters of stars** (10²–10⁴ M☉)
and the physics is the *same* θ_E ∝ √(M·D_ls/(D_l·D_s)) — but the optical
depths and the observable signatures differ by factors of 10⁵. This example
builds the near-field lens survey inside the footprint Euclid actually chose
for bulge work (the Euclid Galactic Bulge Survey, EGBS), searches it blindly
for star clusters, computes their lensing strengths, and puts the two
populations side by side with the example-5 dark-matter chain as the
far-field anchor.

---

## Data

| Input | Source | Status |
|---|---|---|
| Gaia DR3 astrometry in the nine EGBS fields | ESA Gaia archive TAP, cone queries (r = 0.45°) with bulge-grade quality cuts | live download (live mode); **at commit time the Gaia archive was down for >3 h, so the committed outputs use the published-catalogue fallback** |
| Published bulge-cluster catalogue | Harris 1996 (2010 edition, `mwgc.dat`) positions/colours + Baumgardt & Hilker 2018 (v4) N-body masses, half-mass radii and σ₀ — embedded in the script | hard-coded, cited |
| Gaia XP sampled spectra of cluster members | Gaia DataLink `RETRIEVAL_TYPE=XP_SAMPLED`, batched, cached | live download (live mode) |
| EGBS (Euclid Q2) VIS catalogues | **not in the public TAP** — probed empirically: no `q2` schema in Euclid TAP, no Q2 rows in `ivoa.obscore`; Q2 access is via the ESA Cosmos portal (browser download) | documented; design is Q2-ready |
| NGC 6505 VIS cutout | Euclid DR1 MER mosaic `EUC_MER_BGSUB-MOSAIC-VIS_TILE102158889-…`, via `find_covering_mosaic` + `fetch_image_cutout` | live download |
| One high-SNR Q1 quasar spectrum (1.2 ≤ z ≤ 1.7) | Euclid TAP `q1.spectro_zcatalog_spe_qso_candidates` ⋈ `q1.spectra_source`, ordered by `spe_cont_snr` | live download |

**EGBS footprint** (Beaulieu et al. 2026, Table 1): nine contiguous VIS
fields, 4.8 deg², −1.0° < l < 2.0°, −3.2° < b < 0°, observed 23–24 March 2025
with 16 dithered 400 s exposures per field. The nine field centres are
hard-coded (`EGBS_FIELDS`); because the Q2 catalogues are embargoed from TAP,
this example runs the survey on **Gaia DR3 in exactly that footprint**, with
quality cuts G < 18.5, parallax_over_error > 3, proper-motion errors < 1
mas/yr, ruwe < 1.4 (crowding makes Gaia incomplete below G ≈ 19 in the inner
bulge anyway).

## Run

```bash
cd examples/06_galactic_lensing
python make_galactic_lensing_demo.py <run_dir> [--fields 1,2,3] [--g-max 18.5]
                                               [--skip-vis] [--skip-xp] [--skip-quasar]
                                               [--published]
```

No new dependencies: numpy / scipy / matplotlib / astropy only.

**Two modes.** *Live mode* (default) queries Gaia DR3 in the nine EGBS fields
and runs the blind 5D cluster search on the real star lists. *Published mode*
(`--published`) uses the embedded literature catalogue instead — it exists
because the Gaia archive was unreachable for the whole session this example
was built in (every access route probed: ESA main TAP, ARI and AIP mirrors,
VizieR mirrors — all down; the poll-and-retry logic in the run log documents
it). In published mode the near-field population is the 21 globular clusters
of the Galactic bulge wedge (|l| ≤ 7.5°, |b| ≤ 7.5°, R_GC ≤ 4.5 kpc) with
published masses, σ₀, distances and integrated colours; the blind search and
the Gaia-XP composite spectra are skipped (they need the archive) and the
λ_peak test runs on a photometric proxy (below). Everything downstream —
Einstein radii, the NGC 6505 VIS cutout, the comparison figure, the pseudo-z
test — is identical in both modes. The Euclid archive (Q1 TAP, mosaic cutouts,
RGS spectra) was up throughout, so the far-field side is fully live.

## Method

**Cluster search (new workbench method: `stellar_cluster_search`).** In the
spirit of Hunt & Reffert 2023 (A&A 673, A114), who run blind HDBSCAN in 5D
Gaia astrometric space, but self-contained (no sklearn/hdbscan dependency):

1. **detrend the proper-motion plane** against sky position (the bulge has
   strong large-scale PM gradients that would otherwise masquerade as
   coherence);
2. scale the 5 features (RA, Dec, pmra, pmdec, parallax) to comparable
   dynamic ranges;
3. build a mutual-reachability k-NN graph (k = 5,
   mreach = max(d_core(a), d_core(b), d_ab)) and its **minimum spanning
   tree**, cut it at a ladder of density percentiles, and keep only
   **persistent** groups — same membership (Jaccard > 0.7) across ≥ 3
   consecutive cut levels with mini-estimation-of-map pruning;
4. **gate** on physical plausibility: proper-motion coherence > 4σ of the
   detrended field dispersion and sky rms radius < 0.3°.

Validated by injection: a synthetic 20 000-star bulge field with PM gradient
+ a 150-member cluster (σ_pos = 0.02°, σ_pm = 0.2 mas/yr, ΔPM = (2, −3)
mas/yr, plx = 0.45 mas) is recovered as one group of 152 (150 injected + 2
interlopers) at 31σ coherence with the correct position and parallax; the
field itself is correctly rejected (coherence 0.3σ).

**Lens physics.** Per cluster: distance from the weighted mean parallax,
tangential velocity dispersion σ_tan from the PM dispersion, virial mass
M_vir = η σ²R/G (η = 10 for a Plummer-like structure), and the Einstein
radius θ_E = √((4GM/c²)·D_ls/(D_l·D_s)) toward far sources and toward the
8.2 kpc bulge background. The same function reproduces NGC 6505's measured
θ_E = 2.53″ from M_Ein ≈ 1.6×10¹¹ M☉ and the example-5 halo regime.

**Spectra.** Gaia XP sampled spectra of members are median-stacked into a
cluster composite; the SED's peak wavelength λ_peak is measured from a
smoothed spectrum.

## Key results (committed outputs, exact run values, `--published` mode)

| Quantity | Value | Interpretation |
|---|---|---|
| near-field lens population | 21 bulge globular clusters, 3.1×10⁴–1.09×10⁶ M☉, 5.3–11.6 kpc | Baumgardt & Hilker 2018 (v4) masses; Harris 1996/2010 positions/colours |
| strongest near-field lens | **Terzan 5**: M = 1.09×10⁶ M☉, d = 6.9 kpc, σ₀ = 15.6 km/s → θ_E = 1.13″ | VIS-resolvable in principle (0.16″ pixel 0.1″); Liller 1 close behind (1.01×10⁶ M☉, θ_E ≈ 0.9″) |
| clusters inside EGBS proper | **none** (nearest: Terzan 6, 1.23° from a field centre) | the EGBS pointings are deliberately blank bulge fields — microlensing surveys need *unlensed*, uncrowded sources; the massive clusters sit just outside the footprint |
| NGC 6505 (far field) | θ_E = 2.5″, z_l = 0.0424, z_s = 0.4058, M_Ein = 1.63×10¹¹ M☉ | first strong lens found by Euclid (O'Riordan et al. 2025); VIS cutout committed with EuID |
| example-5 halo | 4.7×10¹² M☉ at z = 1.48 → *point-mass* θ_E = 1.15″ | upper limit only: a diffuse NFW halo encodes little mass inside its Einstein radius — the weak-lensing/CMB-cross regime, exactly as measured in example 5 |
| microlensing forecast | Γ ≈ 3.5×10⁻⁶ star⁻¹ yr⁻¹ × ~4.5×10⁷ EGBS sources → **~160 events/yr** | cf. 8 081 historic events in the footprint (arXiv:2511.03307) |
| pseudo-z test (11 clusters) | λ_peak spread 0.362 in pseudo-z units; corr(λ_peak, distance) = +0.18 (n = 11, ns) vs z_cosmo ~ 2×10⁻⁶ | **λ_peak is an age/metallicity clock, not a redshift** — the pseudo-z spread is ~10⁵× the Hubble-flow z over the bulge |
| blind-search validation | synthetic 150-member cluster in 20 000-star bulge field: recovered as one group of 152 at 31σ coherence; field rejected at 0.3σ | injection test of `stellar_cluster_search` (live mode) |

The near/far comparison in `lensing_near_vs_far.png` is the headline figure:
the same θ_E ∝ √(M D_ls/(D_l D_s)) spans 10⁶ → 10¹² M☉ from Terzan 5 to the
example-5 haloes, but the *observable* regime flips — near-field bulge lenses
do microlensing (optical depth ~10⁻⁶, ~10⁵× the strong-lens probability),
while the far-field does resolved strong lensing (NGC 6505) and statistical
weak/CMB lensing (example 5).

## The λ_peak "pseudo-redshift" hypothesis — tested and honestly reported

The working hypothesis was: *clusters with larger λ_peak are effectively at
higher z*, because a cluster whose starburst happened earlier has had longer
for its light to redshift during travel — even at small distances.

The intuition that **λ_peak carries population information is right — but the
mechanism is stellar astrophysics, not cosmic expansion.** At a bulge
distance of 8 kpc the cosmological (Hubble-flow) redshift is z = H₀d/c ≈
1.8×10⁻⁶; the λ_peak spread the test measures (0.362 in pseudo-z units) is
~10⁵× larger and would require an expansion field ~10⁵× the measured local
Hubble flow, firmly excluded by Gaia's own distances. What actually moves
λ_peak is the stellar population's age, metallicity and dust (Worthey 1994's
age–metallicity degeneracy; Bruzual & Charlot 2003 SSP models; Conroy 2013's
review): older, more metal-rich populations peak redder. The test runs on
real Gaia-XP composites in live mode; in the committed published-mode run it
uses a photometric proxy — dereddened (V−I) from Harris → B−V via the Cousins
relation → T_eff via Ballesteros (2012) → Wien peak — explicitly flagged in
`lambda_peak_table.csv`, with ~30–50 nm systematic uncertainty. The
falsification is calibration-independent: no plausible colour→λ_peak mapping
compresses a 0.36 pseudo-z spread into a ~2×10⁻⁶ Hubble-flow signal. The
distance correlation (+0.18, n = 11, not significant) shows the weak
age–distance trend expected for bulge populations, not the tight
λ ∝ (1+z) law the hypothesis requires. **λ_peak of a bulge cluster composite
is a clock of when the population formed, usable as an age ranking, not as a
distance.**

## Why the bulge does microlensing, not giant arcs

A 10⁶ M☉ cluster at 8 kpc has θ_E ≈ 0.6–1.0″ (sources behind vs in the bulge)
— resolvable by VIS, and the search actively flags any cluster in that
strong-lens regime. But the probability that a given background star lands
within θ_E of the cluster centre is ~θ_E²·Σ/m — optical depth ~10⁻¹¹, versus
microlensing optical depths toward the bulge measured at τ ≈ (0.6–2.4)×10⁻⁶
(MACHO 2000; OGLE-III Sumi et al. 2006; EROS-2 Hamollić et al. 2009). The
near-field regime Euclid's bulge data actually probes is *microlensing* —
with Γ ≈ 3.5×10⁻⁶ events star⁻¹ yr⁻¹, the 45 M-source EGBS expects ~10²
events per year (historic event catalogues already reach 8 081 in the
footprint; the deep-EBS forecasts put black-hole and neutron-star
microlensing detections in the tens–hundreds, arXiv:2612.00156). The
strong-lens comparison in `lensing_near_vs_far.png` panel C makes this
10⁵ contrast visible — that is the difference between the two Euclid
lensing regimes.

**Central black holes.** The published σ₀ values already hint at the deep
potential wells (Liller 1: 19.6 km/s; Terzan 5: 15.6 km/s) but neither the
published integrated data nor the live Gaia astrometry contains a resolved
velocity-dispersion profile, so no BH claim is made from this data. The
realistic Euclid route to bulge BHs is astrometric microlensing and the
long-timescale-event tail (arXiv:2612.00156 forecasts; Lu et al. 2016-style
astrometric searches), which needs the per-dither time series of Q2 — this
pipeline is built to accept it.

## Output files

| File | Contents |
|---|---|
| `bulge_clusters.csv` | every recovered group: position, N, distance, σ_tan, M_vir, θ_E (far + bulge sources), strong-lens-regime flag |
| `lambda_peak_table.csv` | cluster composites: λ_peak, distance, pseudo-z vs cosmological z |
| `pseudo_z_test.csv` | the falsification test, row per cluster |
| `lensing_comparison.csv` | the near/far lens table used for the figure |
| `lensing_near_vs_far.png` | (A) θ_E vs distance with mass tracks and the VIS resolution line; (B) mass ladder 10⁶→10¹² M☉; (C) microlensing τ vs strong-lens probability |
| `lambda_peak_age.png` | (A) XP composites; (B) λ_peak vs distance with the correlation statistic |
| `spectra_near_vs_far.png` | cluster XP composite vs the Q1 NISP RGS quasar spectrum |
| `ngc6505_vis.png` | the one VIS cutout: NGC 6505, "Altieri's lens", Euclid OBJ_ID **2677813028655307424**, labelled with z_l, z_s, θ_E, target marker and 2″ scale bar (the underlying 3.3 MB `ngc6505_vis.fits` is re-fetched from the archive by the script rather than committed) |

## References

- Beaulieu et al. 2026 — Euclid Q2: The Euclid Galactic Bulge Survey
  ([arXiv:2606.25883](https://arxiv.org/abs/2606.25883)) — footprint, observing plan, crowding
- Hunt & Reffert 2023, A&A 673, A114 ([arXiv:2303.13424](https://arxiv.org/abs/2303.13424)) — blind HDBSCAN cluster search in 5D Gaia astrometry
- O'Riordan et al. 2025, A&A 694, A145 ([arXiv:2502.06505](https://arxiv.org/abs/2502.06505)) — NGC 6505, the first Euclid strong lens
- Worthey 1994, ApJS 95, 107 — age–metallicity degeneracy of SED features
- Bruzual & Charlot 2003, MNRAS 344, 1000 — SSP spectra (what actually sets λ_peak)
- Conroy 2013, ARA&A 51, 393 — stellar-population synthesis review
- Sumi et al. 2006, ApJ 636, 240 (OGLE-III); Alcock et al. 2000, ApJ 542, 281 (MACHO); Hamollić et al. 2009, A&A 510, A18 (EROS-2) — bulge microlensing optical depths
- Deep Euclid Bulge Survey forecasts ([arXiv:2612.00156](https://arxiv.org/abs/2612.00156)) — BH/NS microlensing yields, 150 M stars
- Historic EGBS microlensing events ([arXiv:2511.03307](https://arxiv.org/abs/2511.03307)) — 8 081 events in the footprint
- Example 5 of this repository — the far-field three-bias chain this example is benchmarked against
