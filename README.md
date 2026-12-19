# Euclid/NISP Quasar Workbench

A small command-line Python tool for exploring **individual Euclid NISP spectra**. It reads the native `DpdSirCombinedSpectra` FITS product, selects an object by its Euclid `OBJ_ID`, and generates observed-frame, rest-frame, line, and quality diagnostics.

## Chat-first local research assistant

A local Streamlit chat interface lets you describe a research task in ordinary language, review the proposed analysis plan, and run the existing workbench/examples after approval:

```bash
python -m pip install -r requirements_nisp.txt -r requirements_assistant.txt
python -m streamlit run nisp_local_assistant.py
```

On Windows, run `install_nisp_assistant.bat` once and then `run_nisp_assistant.bat`. See [LOCAL_ASSISTANT.md](LOCAL_ASSISTANT.md) for conversational examples, supported research tasks, safeguards, and output locations. The first version uses a deterministic intent router rather than an LLM; all scientific calculations remain in the original repository scripts. Each task records its commands and console output under `assistant_runs/`.

## VIS, cosmology figures and paper discovery

The workbench now creates a separate display-only PSF-matched VIS view and a raw-vs-filtered quality figure; the calibrated FITS remains unchanged. Q1 candidate-density plotting has a corrected shell-volume normalisation and explicit Poisson intervals/selection caveats. The lens S/N example writes a machine-readable assumptions manifest. The chat can search arXiv/OpenAlex/Crossref and optionally NASA ADS, then show source links and abstract-derived method notes. Read [VIS_IMAGE_PROCESSING.md](VIS_IMAGE_PROCESSING.md), [COSMOLOGY_PLOTTING.md](COSMOLOGY_PLOTTING.md), and [LITERATURE_SEARCH.md](LITERATURE_SEARCH.md) for the methods and limitations.

## Install

Use Python 3.10+ and install the dependencies:

```bash
python -m pip install -r requirements_nisp.txt
```

## Run

Analyse an object in one native Euclid combined-spectra file:

```bash
python nisp_quasar_workbench.py EUC_SIR_W-COMBSPEC_...fits.gz \
    --obj-id 123456789
```

Add a spectroscopic redshift to create rest-frame luminosity plots, fit expected emission features, run the independent line-redshift check, and (with `--vis-cutout`) render a real archive image of the target:

```bash
python nisp_quasar_workbench.py EUC_SIR_W-COMBSPEC_...fits.gz \
    --obj-id 123456789 --z 2.31 --vis-cutout
```

Analyse blue- and red-grism products for the same object together:

```bash
python nisp_quasar_workbench.py blue_grism.fits.gz red_grism.fits.gz \
    --obj-id 123456789 --z 2.31 --out qso_123456789
```

Without a known redshift, request a rough emission-line pattern scan:

```bash
python nisp_quasar_workbench.py spectrum.fits.gz \
    --obj-id 123456789 --auto-z
```

The redshift scan writes candidate values to `redshift_candidates.csv`; it does **not** silently adopt one of them for luminosity calculations. Review the observed spectrum and confirm a redshift before using `--z`.

For an ordinary single-spectrum FITS table rather than the native Euclid multi-object product, select a table HDU by name or zero-based index:

```bash
python nisp_quasar_workbench.py spectrum.fits --hdu 1 --z 1.24
```

## What it produces

- `01_observed_spectrum.png` — observed-frame flux density, uncertainties, quality-flagged bins, candidate peaks, and expected line positions when `--z` is supplied.
- `02_snr_quality.png` — continuum-subtracted per-bin S/N and the pipeline `QUALITY` values.
- `03_rest_frame_luminosity.png` — rest-frame spectral luminosity and \(\lambda L_\lambda\).
- `04_lambda_Llambda.png` — a dedicated \(\log_{10}(\lambda L_\lambda)\) view.
- `candidate_peaks.csv` — positive peaks in the continuum-subtracted spectrum.
- `emission_line_measurements.csv` — Gaussian line fits, line fluxes, approximate intrinsic FWHM, rest-frame equivalent widths, and line luminosities (only when `--z` is supplied).
- `line_redshift_consistency.csv` — independent per-line redshift centroids vs the fitted redshift, with INCONSISTENT flags beyond 2000 km/s (only when `--z` is supplied).
- `vis_cutout.png` / `vis_cutout.fits` — real image cutout of the target from the archive (with `--vis-cutout`; NISP variant named `nisp_cutout.*`).
- `redshift_candidates.csv` — rough line-pattern scan candidates (only with `--auto-z`).
- `spectrum_bins.csv` — the flux, uncertainty, variance, mask, quality, and dither count per wavelength bin; also rest wavelength and luminosity columns when `--z` is supplied.

## Derived physical properties (with `--z`)

When a redshift is adopted, the workbench additionally derives the quantities a single NISP spectrum can support, written to `quasar_derived_properties.csv` and summarised in the terminal, with a two-panel diagnostic plot `05_derived_diagnostics.png` (continuum fit; normalized flux vs. velocity for Mg II, Hβ, Hα):

- **Continuum slope** — power-law fit \(f_\lambda \propto \lambda^\beta\) over line-free rest-frame bins (1250–8500 Å) with emission lines masked and outliers sigma-clipped; reported as \(\beta_{f_\lambda}\) and \(\alpha_{f_\nu}=-\beta-2\) (composite quasar: \(\beta\approx-1.56\)).
- **\(\lambda L_\lambda\) at 1350 / 3000 / 5100 Å** — from the fitted continuum, flagged when extrapolated beyond the observed NISP range.
- **Rough \(E(B-V)\)** — the observed slope matched against an SMC-reddened intrinsic \(\beta=-1.5\) (Gordon et al. 2003-style curve: steep far-UV rise, no 2175 Å bump). Degenerate with host-galaxy contamination; treat as qualitative.
- **Single-epoch black-hole mass** — Vestergaard & Peterson 2006 (Hβ), Vestergaard & Osmer 2009 (Mg II), Greene & Ho 2005 (Hα), using the fitted intrinsic FWHM; the highest-quality available estimator is adopted.
- **Bolometric luminosity and Eddington ratio** — corrections 3.81×\(\lambda L_\lambda(5100)\), 5.15×\(\lambda L_\lambda(3000)\), 9.8×\(\lambda L_\lambda(1350)\) (Richards et al. 2006 / Shen et al. 2011), ~130×\(L(\mathrm{H\alpha})\); \(L_{\rm Edd}=1.26\times10^{38}(M/M_\odot)\) erg/s.
- **BAL / absorption troughs** — contiguous blueshifted runs below 0.9 of the local continuum, with a Weymann-style balnicity-like index (width ≥ 2000 km/s starting ≥ 2000 km/s blueward of the line) and a looser AI-like index; troughs found relative to several lines are de-duplicated to the nearest redward line.
- **Emission-peak velocity offsets** — candidate peaks matched to lines and converted to velocity offsets; peaks inside (or just outside) a detected trough are discarded as recovery artifacts. Large blueshifts are flagged as possible outflow signatures.
- **Classification flags** — sub-/super-Eddington accretion, BAL candidacy, red or very blue continuum, blueshifted emission.

## Artistic rendition (`--art`)

```bash
python nisp_quasar_workbench.py spectrum.fits.gz --obj-id 123456789 --z 2.31 --art \
    --inclination 65 --render-px 1000 --efficiency 0.1
```

Renders **two images**: `quasar_artistic_render.png` and
`quasar_artistic_render_labeled.png` — the same three panels with small
feature labels and leader lines (shadow, photon ring, lensed far side,
Doppler sides, ISCO, BLR clouds, outer disk, torus, NLR, BAL wind, host).

**Panel 1 — GR ray-traced inner engine.** Backward null-geodesic ray-tracing
in the Schwarzschild metric (\(u''=-u+\tfrac{3}{2}r_s u^2\), RK4; the method
of Luminet 1979 and James et al. 2015): an emergent black-hole shadow at
\(b<2.60\,r_s\), a photon ring, the lensed far side of the disk arcing above
the shadow, Doppler beaming and gravitational redshift folded into the
observed intensity (\(I_{\rm obs}\propto g^3 T(r)^4\)). Disk colors are true
blackbody colors computed through the CIE 1931 2-deg color-matching
functions; the Shakura–Sunyaev profile \(T(r)=[3GM\dot M/(8\pi\sigma r^3)]^{1/4}\)
with \(\dot M=L_{\rm bol}/(\eta c^2)\) sets the temperature, so a supermassive
quasar's inner disk renders blue-white with the optical light from cooler
outer radii.

**Panel 2 — the same ray-trace at reverberation scale.** The field widens to
the broad-line region radius from the Bentz et al. 2009 scaling
\(r_{\rm BLR}=33.6(\lambda L_{5100}/10^{44})^{0.533}\) light-days. The disk
fades redward to its outer edge and beyond it a seeded procedural cloud field
is lensed and Doppler-shifted by the same \(g\)-folding, ionization-graded
from blue-white (inner, high ionization) to warm (outer). At this scale the
shadow is sub-pixel; the panel shows where reverberation mapping actually
probes.

**Panel 3 — stylized kpc-scale environment.** NLR cloudlets in [O III]-teal
and Hα-pink, a dusty torus (Barvainis-type \(1.3 (L_{\rm bol}/10^{45})^{1/2}\)
pc inner radius, warm brown), a BAL wind cone drawn only when a BAL-like
trough is detected (speed scaled to the trough width), host-galaxy glow, and
the estimated SMC reddening applied per color channel before display. GR
bending is negligible at these radii, so this panel stays illustrative and is
labeled as such.

The caption reports the derived \(M_{\rm BH}\), \(L_{\rm bol}\), Eddington
ratio, \(E(B-V)\), \(T(\rm ISCO)\), BLR radius, torus radius, and BAL status.
Honest limits: Schwarzschild (spin 0) metric, BLR clouds procedural and
plane-projected, panel 3 not to scale — an informed visualization built on a
real geodesic integrator, not a simulation.

## Template matching (`--match-templates`)

Instead of relying on line fits alone, the workbench can classify a spectrum
(quasar vs star) and estimate a redshift by matching the **full continuum +
emission-line shape** against templates with a weighted chi2 fit over a
redshift grid:

```bash
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789 --match-templates
```

Embedded templates: a rest-frame quasar composite (optical power-law continuum,
f_nu ~ nu^-0.44, flattening to f_nu ~ nu^-1.57 below 1200 A rest after the
HST/Telfer far-UV composite, plus 28 broad/narrow emission lines and Fe II
pseudo-continuum bumps, 800-18000 A rest) and blackbody star templates (O
through M, 950-25000 A). The fit is **scale-only** (no free offset), which
keeps it sensitive to the continuum shape, and uses an **absorption-tolerant**
score: emission mismatches count fully, while BAL troughs / host or intervening
absorption are capped at 5 sigma so they cannot dominate. Classification
compares the best quasar and star fits: delta-chi2 >= +5 favours QUASAR,
<= -5 favours STAR; the quasar redshift window is the delta-chi2 = 1 region of
the chi2(z) curve.

### High-redshift support (z > 5)

The default redshift grid runs to `--z-max 9`. For high-z work the template
includes a simplified Madau (1995)-style **intergalactic absorption component**:
the Lyman-alpha forest attenuates the continuum below 1215.67 A rest with
increasing redshift, and the spectrum goes dark below the Lyman limit, so the
break itself becomes a redshift-locking feature once it enters the NISP range
(above z ~ 6.6 in the blue grism). High-z solutions are never returned silently:

- a best fit at z > 5 always prints an **"unvalidated"** warning (the validation
  suite covers z < 5 plus synthetic checks at z = 5.4 and z = 7.0), and
- whenever a local chi2 minimum on the other side of z = 5 comes within the
  classification threshold of the best fit, a warning lists it, so a possible
  high-z quasar is never quietly collapsed onto a z ~ 0.5 solution.

Outputs `template_matches.csv` (all templates), `06_template_match.png`
(chi2 vs redshift + best-fit overlay), and a suggested `--z` when the object
classifies as a quasar.

Bring your own template library (e.g. measured Euclid composite spectra):

```bash
python nisp_quasar_workbench.py tile_spectra.fits.gz --obj-id 123456789 \
    --match-templates --template-dir my_templates/
```

Two-column text (wavelength, flux; `.txt`/`.dat`/`.csv`) or FITS tables
(`WAVELENGTH` + `SIGNAL`/`FLUX`). File names containing `qso`/`quasar`/`agn`
are treated as rest-frame quasar templates; `star`/`stellar`/`dwarf`/`giant`
as observed-frame star templates. External templates replace the embedded ones
per class.

### Batch verification (`--batch-verify`)

Validate the classifier the way you would validate against a survey data dump:
give it a list of known quasar OBJ_IDs (one per line, `#` comments allowed)
plus the FITS tiles; it indexes every OBJ_ID in the tiles, runs template
matching on each listed object, and reports the quasar recovery accuracy:

```bash
python nisp_quasar_workbench.py tile1.fits tile2.fits \
    --batch-verify verified_quasar_obj_ids.txt
```

Per-object results (classification, best redshift, chi2, recovered flag) are
written to `batch_template_verification.csv`.

## Real DR1 data from the ESA archive (`--fetch-obj-ids`, `--dr1-cone`)

The workbench also reads the **real public Euclid data**: it queries the ESA
Euclid Science Archive (PDR) directly - IVOA TAP for metadata
(`dr1.spectra_source`), DataLink retrieval for the spectra - using only the
Python standard library, no extra dependencies and no account. Spectra come
down as the per-source red-grism (NISP RGS) combined spectra, exactly the
product family (`DpdSirCombinedSpectra`) the native tile reader already
handles; flux units are the same 1e-16 erg/s/cm2/A.

Two ways in:

```bash
# fetch the spectra for a list of source_ids (one per line, or CSV with
# source_id in the first column - the verified-quasar list format works)
python nisp_quasar_workbench.py --fetch-obj-ids verified_quasar_obj_ids.txt --lens-pairs

# discover every source with a published spectrum in a 2 arcmin cone,
# write the source list to CSV, fetch it (capped by --fetch-max), analyse
python nisp_quasar_workbench.py --dr1-cone 359.139 -32.176 2.0 --fetch-max 20 --lens-pairs

# single fetched object through the normal analysis path
python nisp_quasar_workbench.py --fetch-obj-ids ids.txt --obj-id <source_id> \
    --match-templates --lens-screen
```

Files are cached in `<out>/euclid_dr1_spectra/` (re-runs skip downloads),
positions are joined from the archive (`ra_obj`/`dec_obj`), and a
`dr1_fetch_report.csv` records what was retrieved. Sources without a
published spectrum in the release are reported and skipped. `--release q1`
queries the Quick Release instead of DR1. Set `EUCLID_ARCHIVE_URL` to redirect
the archive host (mirrors/testing).

Honest expectations for the pair search on random DR1 positions: a generic
cone lands mostly on faint field galaxies (typical per-bin S/N ~ 1-2), which
the classifier correctly refuses to call quasars. Productive use is to feed it
**catalogue-selected** source lists (known quasar candidates, or close-pair
separations from the DR1 lensed-quasar search / ECLIPSE catalogues) and let
the archive fetch + classifier + correlation do the spectroscopy. Also note
the archive serves the red grism (11 900-19 000 A observed), so Ly-alpha is
accessible only for z >= 8.8; emission-line redshifts up to that limit come
from H beta/[O III]/H alpha.

## Gravitational-lens screening (`--lens-screen`, `--lens-pairs`)

Euclid DR1 already contains dedicated strong-lens science: the DR1-Foundation
lensed-quasar search selected close quasar pairs with 0.1-4" separations and
similar colours (26 candidates: 23 doubles, 3 quads; SIE Einstein radii
0.21-2.64", median ~1.01"; median source z ~ 1.81, deflectors z_d ~ 0.33-1.12),
and the ECLIPSE collaboration published ~24,000 strong-lens candidates from
DR1 imaging. A spectrum that isolates features of the foreground galaxy is the
natural complement: it pins down the deflector redshift, which imaging colour
selection cannot. This workbench implements the two spectroscopic routes:

**Absorber route (single object, `--lens-screen`).** Scans the observed spectrum
for foreground absorption systems - Mg II 2796/2804, Fe II 2587/2600, Mg I
2853, Ca II H&K 3934/3970, Na D 5890/5896 - using matched filters on a
median-filter continuum. A system is kept only if it survives doublet
structure checks (deep blue component, weaker red component, absorption
flanks returning to continuum) and greedy de-aliasing (one observed line,
one explanation: this kills the classic Mg II <-> Na D doublet-separation
alias). For each system it reports z_abs, S/N, whether independent systems
agree on the same z_abs (multi-line foreground system = strong evidence),
and the expected Einstein radius theta_E for SIS deflectors of sigma_v =
180/230/280 km/s at that z_abs, using Planck18 angular-diameter distances.
If the pipeline classifies the source as a quasar, a detected foreground
system is flagged as an absorption-selected LENS CANDIDATE.

**Pair route (batch, `--lens-pairs`).** Mirrors the DR1-Foundation search:
template-match every OBJ_ID in the tiles, then flag quasar pairs with
0.1-4" separations and |dv| < 1000 km/s. A Pearson correlation of the
line-contrast spectra >= 0.85 upgrades the pair to CANDIDATE_LENS_PAIR - two
images of the same source - and a comparison plot (07_lens_pair_N.png) is
written so the two spectra can be compared image-to-image. That case is
announced as a curious science result. Borderline AMBIGUOUS classifications
are still admitted with quasar-favoured chi2, because the separation, velocity
and spectral-correlation cuts do the real filtering.

Honest wavelength limits: NISP covers 0.92-1.85 um, so Mg II absorption is
visible only for z_abs >= 2.29, Ca II H&K for z_abs >= 1.34 and Na D for
z_abs >= 0.56; most DR1 lens deflectors at z_d ~ 0.3-1.1 therefore show **no**
absorption in NISP and the pair route (or a VIS-data implementation) is the
main discovery channel. Morphological lens finding (arcs, multiple images) and
ML candidate classification are imaging problems and are deliberately out of
scope here; the suggested workflow is to run `--lens-screen`/`--lens-pairs` on
spectra of ECLIPSE or DR1-pair candidates to measure or reject deflector
redshifts spectroscopically.

**Real-data demonstration — NGC 6505 (Altieri's lens).**
[examples/03_strong_lens/](examples/03_strong_lens/) carries real Euclid data
of the first strong lens found by Euclid (O'Riordan et al. 2025, A&A 694,
A145): a DR1 VIS cutout in which the complete Einstein ring is visible, plus
a Q1 NISP spectrum of a group member ~24" from the nucleus whose template
match returns z≈0.040, consistent with the published lens redshift z=0.0424.
Use `--cutout-ra`/`--cutout-dec` to center a cutout on the lens galaxy itself
rather than the spectrum source.

```bash
# single-object absorber screen (after template matching gives the source z)
python nisp_quasar_workbench.py tile.fits --obj-id <ID> --match-templates --lens-screen

# batch close-quasar-pair search across tiles
python nisp_quasar_workbench.py tile1.fits tile2.fits --lens-pairs
```

## Instrument limits guide (`--snr-survey`)

One command answers "how far can Euclid actually go with quasar spectra
right now?" It queries the **whole SPE quasar-candidate catalogue**
(`spectro_zcatalog_spe_qso_candidates`, rank-1, ~3.4 million rows; the run
stratifies 2 500 per redshift bin = 17 500 objects), measures the population
S/N(z), then downloads a stratified subsample of real spectra, re-measures
them with this workbench's own S/N definition, and renders a three-panel
guide for planning:

```bash
# N = subsample size to download and re-measure (default 42; ~10/bin shown)
python nisp_quasar_workbench.py --snr-survey 70 --release q1 --out snr_run
```

**Panel A - what the archive delivers per redshift.** ESA `spe_cont_snr`
for the population (scatter, binned median, 16-84% band) with the H-alpha
target range (0.9 < z < 1.8; 89% redshift-success rate, Q1 SPE paper) and
the red-grism **line desert** (1.88 < z < 3.31, where H-alpha has left the
window and Mg II has not yet entered) shaded. The median is *non-monotonic*:
it dips in the H-alpha window and peaks at z = 2.5-4. That is **selection,
not sensitivity** - flux-limited samples pick the bright tip of the
luminosity function, and the high-z bins are dominated by deliberately
high-z-targeted bright quasars.

**Panel B - which line is the workhorse at each z.** Diagonal tracks for
Ly-alpha, C IV, C III], Mg II, [Ne V], [O II], H beta, [O III], H-alpha over
the RGS wavelength band (1.206-1.892 um, R~500); a line is measurable where
its track crosses the band. BGS is shown for completeness but is **not in
the Q1/DR1 SPE release**.

**Panel C - the hard instrument limit.** Continuum S/N versus H_E (AB,
from `mer_catalogue.flux_h_templfit`) with the measured 3.5-sigma continuum
limits for 0.4" disk galaxies (Wide: H=19.5, Deep: H=20.8; Gabarra et al.
2023, A&A 676, A34), the Q1 SPE extraction cut (H_E = 22.5), the Q1 QSO
depth (J_E ~ 21.5 / H_E ~ 21.3; Fu et al. 2026, A&A 711, A285) and the EWS
NISP 5-sigma point-source photometric depth (~24.4). The re-measured quasars
sit **above** the disk-galaxy curves: point sources gain ~1.2 dex of
aperture, and in the full 70-spectrum run **half have their continuum below
the noise** (emission lines detected, continuum not) - the faint end where
the limit bites. Most detections crowd into H = 21.5-22.5 at per-bin S/N < 1
(several stack at the same plotted point: MER `flux_h_templfit` magnitudes
pile up at the extraction limit), which is why the faint cluster looks like
a handful of markers - zoom or count the CSV: 20 of 35 detections live
there.

Paper anchors: Q1 SPE release (arXiv 2503.15308: RGS-only, R~500,
H-alpha flux limit 2e-16 erg/s/cm2, 89% success at 0.9 < z < 1.8,
continuum "barely detected" at H_E = 21.5); Gabarra et al. 2023
(A&A 676, A34); Fu et al. 2026 (A&A 711, A285); Q1 quasar S/N span 4-47
(arXiv 2609.20947).

Honest caveats: `spe_cont_snr` can be inflated by strong emission lines
(it is a catalogue-level continuum estimate); the workbench re-measurement
includes a 5% systematic noise floor and runs ~0.2-0.6x the ESA value
(the two definitions are not identical, which is exactly why both are
plotted); VIS has **no spectroscopy** - its role is imaging depth
(I_E ~ 24.5-25, 10-sigma extended), shown in the cutout features.

## Quasar clustering cosmology (`examples/04_snr_survey/make_clustering_demo.py`)

A different cosmological angle on the same catalogue: the **angular two-point
correlation function w(theta) of the Q1 SPE quasar candidates** - the first
empirical clustering measurement from this sample (Fu et al. 2026,
arXiv 2512.08803, proposed Q1 quasar clustering as a dataset use; nobody had
measured it). All 538,806 rank-1 QSO candidates with 0.9 <= z < 1.9 (the
H-alpha cosmology window) are pulled from the archive, split into the two
disjoint Q1 fields (Fornax + EDF-North), and measured with the
Landy-Szalay estimator - pair counts done with FFT correlations, jackknife
errors over spatial cells.

Committed output: `examples/04_snr_survey/quasar_clustering.png` (+
`quasar_clustering_wtheta.csv`, `quasar_clustering_results.csv`). Headline
numbers (Planck18, Limber inversion with the measured dN/dz, BBKS+Sugiyama
matter P(k) normalised to sigma8 = 0.8115):

- power law `w(theta) = A_w theta^(1-gamma)` with `A_w = 0.0085 deg^(1-gamma)`,
  `gamma` fixed 1.8 (free fit gives 1.72);
- real-space correlation length **r0 = 9.8 h^-1 Mpc** at z_eff = 1.48;
- linear bias **b = 3.4** at 8 h^-1 Mpc -> host halo mass
  **~3e12 h^-1 M_sun** (Sheth-Tormen) - the classic quasar host-halo scale.

Compared against the literature in the figure: Laurent et al. 2017 (eBOSS,
b_Q = 2.45 +- 0.05 at z = 1.55, arXiv 1705.04718), Eftekharzadeh et al. 2015
(BOSS, r0 = 8.12 +- 0.22 h^-1 Mpc, b = 3.54 +- 0.10 at z ~ 2.45,
arXiv 1507.08380), Ross et al. 2009 (b = 2.06 +- 0.03 at z = 1.27,
arXiv 0903.3230). Our point sits at the upper edge of the bias sequence -
the expected signature of candidate-sample contamination (interlopers at
lower z cluster more strongly in angle) plus the target-selection
inhomogeneities Laurent et al. warn about, amplified here by the absence of
any selection weighting. The large-scale points (> ~3-4 deg) go to zero /
negative: the BAO scale sits at theta ~ 1.9 deg in this redshift window, so
the figure quantifies exactly where DR1 systematics end and where DR2's
survey uniformity begins. This bias measurement is the tracer-side input
that RSD analyses combine with f_sigma8 - Euclid's core cosmological mandate.

## Science grounding & confidence

The confidence features are not ad-hoc: each one is tied to a published result
about how Euclid spectroscopy actually behaves.

### Literature-mapped confidence notes (`--match-templates`)

The template-match summary prints a median per-bin S/N and a redshift-window
note grounded in the current literature:

- **0.89 < z < 1.83 - most robust.** H alpha falls inside the NISP red-grism
  window and, per Fu et al. 2026 (A&A 711, A285) following Lusso et al. 2024,
  redshifts here are secure when F(H alpha) > 2e-16 erg/s/cm2.
- **1.83 < z < 6.9 - continuum-driven.** No strong emission line falls in the
  red grism (the Q1 SPE characteristics paper, Copin/Le Brun, aa54607-25,
  explicitly advises caution for non-cosmology science here); the match rests
  on continuum shape and weaker lines. Treat as a candidate, not a measurement.
- **z >= 6.9 - contaminant regime.** The match relies on Ly alpha and the
  Lyman break; the principal contaminants are MLT dwarfs and z ~ 1-2 elliptical
  galaxies (Euclid preparation V, Scaramella et al.), so confirm with NIR
  colours before claiming a high-redshift quasar.
- **median S/N < ~5 - depth caution.** At the Q1/DR1 spectroscopic depth
  (J_E <~ 21.5, H_E <~ 21.3, Fu et al. 2026) secure quasar identifications
  decline sharply at low S/N; the pipeline says so instead of staying silent.
- The DR1 SPE performance paper (arXiv 2611.17960) notes a residual
  classification bias toward 'galaxy' - one more reason the AMBIGUOUS class is
  treated as honest uncertainty rather than failure here.

### Independent line-redshift check (with `--z`)

`line_redshift_consistency.csv` + a console table give the flux-weighted
centroid of each strong line's excess above a median-filter continuum - a
centroid computed **without reusing the fitted line center** - and its implied
redshift. Lines deviating more than 2000 km/s from the fitted redshift are
flagged INCONSISTENT: a mismatched strong line is the classic signature of a
template alias or a misidentified feature. This cross-check is what raises a
matched redshift from "the template liked it" to "the lines independently
agree".

### Real image cutouts (`--vis-cutout`)

Morphology is the missing dimension in 1D spectroscopy: colour-based selections
are impure in both directions (Smethurst et al. 2017 found only ~56%
agreement between colour and morphology classifications for GZ2 AGN hosts),
and the nuclear-vs-host balance (the f_PSF quantity of Fu et al. 2026) is
visible directly in images. With `--vis-cutout` the pipeline finds a covering
VIS (or NISP) mosaic in the archive via TAP, downloads a real cutout from the
archive cutout service, and renders it with an asinh stretch, target marker and
scale bar. For 0.5 < z < 2 sources expect a nuclear-dominated point source;
resolved extended light or a companion between two images of one source is
exactly the kind of thing worth checking by eye before quoting any lens or
host claim.

```bash
# spectrum + derived properties + real VIS image of the target
python nisp_quasar_workbench.py spectrum.fits --obj-id <ID> --z 1.495 \
    --vis-cutout --cutout-size 10 --release q1
```

The cutout needs coordinates: they come from the file's META HDU, from archive
fetch metadata (`--fetch-obj-ids`), or are looked up from `--obj-id` via TAP.
`--cutout-ra`/`--cutout-dec` override the center — e.g. to image a known
lens galaxy pointed at by a nearby spectrum. If no mosaic in the release
covers the position, the pipeline says so and continues with the
spectroscopic analysis.

### Lens screening grounding

The absorber/pair routes follow the DR1-Foundation lensed-quasar search
(arXiv 2611.39459: 0.1-4" pairs, SIE theta_E 0.21-2.64", median 1.01"), and
the spectroscopic-deflector strategy is validated by the Q1 strong-lens
spectroscopy programme (arXiv 2604.02726): NISP slitless spectra delivered
redshifts for 461 of 579 strong-lens candidates (~80% characterisation rate).

## Host-galaxy science (roadmap)

At higher redshift the quasar spectrum alone cannot constrain the host: the
strategy shifts to **imaging**, separating the point source from the host with
an accurate PSF model (Euclid VIS can do this for luminous hosts to z ~ 1-1.5;
beyond that it takes JWST-class sharpness), then fitting stellar-population
models to the **host-only multi-band SED**. Bracketing the 4000 A break and the
rest-frame near-infrared is the key: at z = 2 the break sits in Euclid J/H, and
the rest near-IR needs Spitzer/JWST. Spectra then contribute statistically
(stack many quasar spectra of similar type and subtract a quasar model for the
average host) or for special objects (host-dominated obscured/red quasars,
low-luminosity AGN showing stellar absorption individually; narrow lines such
as [O II] hint at star formation but are AGN-contaminated). A promising
nearby test case for host work is **J175505 (z = 0.081)**, very bright and
classified by Gaia as a galaxy. This is future work; the present tool is a
1D spectral workbench and does not perform image decomposition or SED fitting.

## Fitting robustness

Line fits use a σ floor at 0.8× the instrumental width (preventing unphysical super-resolved solutions), two starting guesses with the best χ² kept, and a guard that rejects any fit not beating a straight-line model. Narrow [O III]-type lines unresolved at R≈600 therefore report intrinsic FWHM ≈ 0 rather than noise-driven widths.

## Analysis assumptions

The native Euclid product stores `WAVELENGTH` in Å, `SIGNAL` in units of \(10^{-16}\,\mathrm{erg\,s^{-1}\,cm^{-2}\,\mathring A^{-1}}\), and `VAR` in the corresponding squared units. The script applies the \(10^{-16}\) flux scale and \(10^{-32}\) variance scale.

By default, bins with `QUALITY < 0.5` or either of mask bits `NOT_USE` (1) and `EXT_PRB` (4) are excluded from fitting and peak detection. Change these with `--quality-min` and `--reject-mask-bits`. The plotted data still show flagged bins as crosses.

For an adopted redshift, the spectral luminosity is calculated using the Planck18 cosmology:

\[
L_{\lambda}(\lambda_{\rm rest}) = 4\pi D_L^2(1+z)f_{\lambda}(\lambda_{\rm obs}),
\qquad
\lambda_{\rm rest}=\frac{\lambda_{\rm obs}}{1+z}.
\]

The code reports **monochromatic/in-band spectral luminosity**, not bolometric luminosity. Integrated line luminosities use \(L_{\rm line}=4\pi D_L^2F_{\rm line}\). No internal-extinction, lensing-magnification, host-galaxy, or bolometric correction is applied.

The line list includes Mg II, Hγ, Hβ, [O III] λλ4959,5007, Hα, [S III] λ9069, Paδ, the blended He I + Paγ complex, and Paβ. Hβ and [O III] are jointly fitted; the [O III] 5007/4959 amplitude ratio is fixed to 2.98 and the doublet shares a width. The He I + Paγ feature is treated as a blend. Other features use a single Gaussian plus a local linear continuum. These are exploratory fits, so inspect the fit assumptions and the spectrum before interpreting widths or fluxes physically.

The fallback instrumental resolving power is `R=600`; override it with `--resolving-power` for a different choice. The actual NISP resolving power varies with wavelength, grism, and source properties.

The automatic redshift scan is a simple line-pattern score, not a full spectroscopic-redshift posterior or a Euclid `SPE` replacement. In particular, it does not reproduce the Q1 quasar candidate selection using Gaia/WISE information, nor does it use the Q1 template/Gaia-redshift checks for relatively featureless spectra. It is intended to suggest regions worth inspecting.
