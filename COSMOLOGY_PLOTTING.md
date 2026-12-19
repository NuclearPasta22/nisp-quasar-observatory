# Cosmology and lens plotting: current outputs and scientific scope

## 1. Q1 quasar-candidate demographics

The existing \`examples/04_snr_survey/make_cosmology_demo.py\` now produces a three-panel figure and two machine-readable sidecars:

- \`quasar_cosmology.png\`
- \`quasar_cosmology_counts.csv\`
- \`quasar_cosmology_assumptions.json\`

### Catalogue selection

The plotted counts are rows returned from the Q1 SPE quasar-candidate table with \`spe_rank=1\`, binned in catalogue redshift. This is an observed candidate sample. It is not automatically a spectroscopically validated, complete quasar sample.

The nominal area defaults to 63 deg² for continuity with the earlier project example. It is a user-adjustable normalisation assumption, **not an imported tile-by-tile footprint or depth mask**. Run with a different value when the analysed region differs:

\`\`\`bash
python examples/04_snr_survey/make_cosmology_demo.py assistant_runs/<snr-run>/results --area-deg2 63 --bin-width 0.5
\`\`\`

The example accepts a redshift bin width and upper redshift boundary. The release selector is Q1-only because this example queries the Q1 rank-1 table.

### Volume correction

The earlier plotting script converted the full-sky shell volume to a per-square-degree value, multiplied by area, and then divided by area a second time when calculating density. That applied the area twice.

The corrected calculation makes the effective solid angle explicit. For a nominal area \(A\) in square degrees:

\[
f_{\rm sky} = \frac{A}{4\pi(180/\pi)^2},
\]

\[
V_{\rm shell}(z_{\rm lo},z_{\rm hi})
= f_{\rm sky}\,[V_{\rm c}(z_{\rm hi})-V_{\rm c}(z_{\rm lo})],
\]

\[
n_{\rm candidate} = \frac{N_{\rm rank1}}{V_{\rm shell}}.
\]

The shell volumes and assumed area are written to CSV/JSON. The differential counts per redshift per square degree are separately given by \(dN/(dz\,d\Omega) \simeq N/(\Delta z\,A)\).

### Uncertainties and panels

- Panel (a): candidate counts by redshift with central 68.27% exact Garwood Poisson intervals.
- Panel (b): area-normalised candidate density per comoving shell volume, with the same Poisson interval transformed by the volume factor. Zero-count bins are shown as upper limits.
- Panel (c): H-band apparent magnitudes from the re-measured S/N sample against catalogue redshift, with constant-absolute-magnitude guide curves. The guide curves are illustrative, not a calibrated standard candle or a fitted luminosity function.

The Poisson intervals do not account for cosmic variance, redshift errors/aliases, contamination, completeness, the uncertainty in effective area, depth variations, or covariance between bins. Those limitations are emitted to \`quasar_cosmology_assumptions.json\`.

### What is still needed for a quasar luminosity function

A defensible luminosity function requires at least:

- a defined parent sample and sky mask / effective area as a function of position;
- band-specific flux limits and completeness as a function of magnitude, redshift, colour, spectral S/N and observing conditions;
- a validated redshift sample and treatment of catastrophic redshift aliases / contaminants;
- a volume calculation in the adopted cosmology, with the selection function applied;
- an estimator such as \(1/V_{\max}\) or a likelihood method, including the selection function and uncertainty/covariance.

The current data products do not provide all those terms merely by having an OBJ_ID, spectrum and redshift candidate. The current figure deliberately avoids claiming a QLF or intrinsic SMBH density.

## 2. Clustering, bias and CMB-lensing comparisons

The existing clustering example documents this workflow:

- build field-wise random catalogues and project each field;
- use the Landy–Szalay estimator;
- compute pair counts on pixelised maps with FFT correlations;
- draw five times as many uniform random points as data inside each field's convex hull (an idealised mask, not the true VIS/SPE selection footprint);
- use the Landy–Szalay estimator with FFT pair counts on pixelised maps;
- estimate errors from 32 delete-one jackknife realizations (4×4 spatial cells in each of two fields);
- retain the full delete-one jackknife covariance and correlation matrix between angular bins;
- fit the fixed-slope amplitude used in the Limber inversion by generalized least squares (GLS) in log space, using the delta-method covariance transformation; also report a free-slope GLS diagnostic;
- convert the angular statistic through a Limber inversion and a BBKS-shaped matter-correlation model normalized to Planck18 σ_8.

The clustering run now writes `quasar_clustering_wtheta_covariance.csv`, `quasar_clustering_wtheta_correlation.png` and `quasar_clustering_assumptions.json`, in addition to the angular correlation table and the derived-parameter summary.

The plotted random catalogues still idealise the footprint; the code itself marks large angular scales (> about 3 degrees) as unreliable. The 32-cell jackknife is a first-look covariance, not a complete survey covariance. Treat the derived real-space correlation length, bias and halo mass as conditional on the catalogue selection, footprint approximation, redshift distribution and matter-correlation prescription. For publication use, the next validation steps are:
- replace idealised convex-hull randoms with a random catalogue sampled from a survey mask/depth/quality map and spatially varying spectroscopic completeness;
- test stability versus jackknife cell size, field splits and alternative random realizations;
- test the covariance conditioning and fit stability (including eigenvalue truncation/regularisation sensitivity);
- test sensitivity to redshift selection and candidate contamination;
- compare Limber inversion against forward modelling of the observed angular statistic.

The Example 05 quasar–galaxy–Planck lensing cross-correlation is a catalogue cross-correlation workflow. It still needs matched masks, beam/noise treatment, random/catalogue null tests, covariance, and redshift/selection validation before turning a correlation into a dark-matter constraint.

## 3. Strong-lens and compound-lens plots

Example 07 produces useful *candidate-regime and model-sensitivity* figures. The new \`lens_snr_method_assumptions.json\` accompanies them and records:

- QSO–galaxy close-pair search radius and the heuristic 0.3–2.0 arcsec selection;
- fiducial SIS velocity dispersion and the source-redshift assumption for arc blobs;
- globular-cluster point-mass approximation and illustrative source magnitude / impact parameter;
- the NGC 1399 halo velocity dispersion and fixed representative impact parameter;
- the position-angle randomisation used for the GC–quasar alignment null test;
- which completeness exercise exists in Example 06 and which lens classes lack a complete selection function.

These panels are not a measured strong-lens optical depth, a completeness-corrected lens abundance, or a cosmological likelihood. In particular:
- an angular-separation cut does not confirm lensing;
- an SIS model with a fixed velocity dispersion is a fiducial scenario, not a measured mass profile for every candidate;
- a point-mass GC approximation is not a full stellar dynamical model;
- per-candidate predicted S/N is not an observed lensing signal;
- the GC source-injection completeness exercise does not calibrate all QSO/galaxy, arc-blob or compound classes.

A defensible lens rate requires a parent source population, effective sky area and mask, source and deflector redshift distributions, a lens-detection selection function, injection/recovery of synthetic lens systems spanning Einstein radius / flux ratio / morphology / PSF / noise / redshift, false-positive calibration, and a complete uncertainty model. Without those data, keep the present plots as transparent diagnostics and candidate prioritisation.

## 4. Recommended publication figure sequence

| Figure | Panels | What to report |
|---|---|---|
| Sample definition | footprint/mask; selection flow; redshift distribution | parent catalogue, cuts, rejected/retained counts, effective area, redshift validation |
| Spectroscopic selection | S/N vs z; magnitude vs z; completeness/recovery | actual flux limits, selection function, injection/recovery curves, data-release version |
| Quasar clustering | \(w(\theta)\) with covariance; random footprint; fit residuals | estimator, random-catalogue construction, angular units, fit range, covariance, integral constraint |
| Matter/bias inference | Limber kernel and \(b(z)\)/halo mass with posterior bands | cosmology, redshift distribution, matter power/correlation model, parameter covariance |
| QSO × galaxy / CMB lensing | measured cross-spectrum or \(w_{qg}(\theta)\); null tests; covariance | mask, beam, noise, randoms, redshift kernels, nulls and significance |
| Lens candidates | image stamps; deflector/source redshifts; Einstein-radius model vs observed separation | model family, priors, image quality, lens grade/validation, selection probability |
| Lens population | detection completeness vs \(\theta_E\), redshift and contrast; corrected counts only when supported | injection setup, recovery efficiency, false-positive rate, area and source population |

### References and method provenance

- Garwood, F. (1936), *Fiducial limits for the Poisson distribution*, Annals of Mathematical Statistics 7, 1–15, [DOI:10.1214/aoms/1177732379](https://doi.org/10.1214/aoms/1177732379). Method used: exact central Poisson count intervals, then transformed by the same area/volume factors.
- Planck Collaboration (2020), *Planck 2018 results. VI. Cosmological parameters*, A&A 641, A6, [DOI:10.1051/0004-6361/201833910](https://doi.org/10.1051/0004-6361/201833910). Method used: Planck18 background cosmology for comoving shell volumes and lookback times.
- Landy & Szalay (1993), *Bias and variance of angular correlation functions*, ApJ 412, 64, [DOI:10.1086/172900](https://doi.org/10.1086/172900). Method used in the existing clustering example: \((DD-2DR+RR)/RR\), with random catalogues matched to the survey selection.
- Laurent et al. (2017), quasar clustering reference cited in the example's figure caption, [arXiv:1705.04718](https://arxiv.org/abs/1705.04718). Method relevance: comparison context for quasar clustering; it is not the source of the Euclid survey mask.
- He, Q. et al. (2017), *Globular clusters vs dark matter haloes in strong lensing observations*, [arXiv:1707.01849](https://arxiv.org/abs/1707.01849). Method relevance: compares image distortions from globular clusters and dark-matter haloes in strong-lens systems; the current code's simple point-mass per-object S/N remains an illustrative approximation.
- Euclid Collaboration, *Q1: VIS processing and data products*, [arXiv:2503.15303](https://arxiv.org/abs/2503.15303). Method relevance: source for Q1 VIS pipeline and product context, not a cosmological selection function.
- Euclid DR1 VIS calibrated-quad-frame DPD, [official product description](https://euclid.esac.esa.int/dr/dr1/dpdd/visdpd/dpcards/vis_calibratedquadframe.html). Method relevance: documents delivered SCI/RMS/FLG/BKG/WGT and PSF products and their quality semantics.
