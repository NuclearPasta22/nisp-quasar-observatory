# NISP Research Assistant

A **chat-first local interface** for asking research questions in ordinary language and running the astronomy analyses already implemented in this repository. The assistant does not reproduce the scientific methods: it plans a task, shows the proposed workflow, and launches the original scripts only after approval.

## Windows quick start

1. Install Python 3.10 or newer (the Python launcher `py` should be available).
2. Double-click `install_nisp_assistant.bat` once.
3. Double-click `run_nisp_assistant.bat` whenever you want to use the research assistant.
4. Streamlit opens the local chat interface in your browser.

The setup creates a local `.venv` environment and installs the core workbench requirements plus Streamlit. The virtual environment and generated research runs are excluded from Git.

## macOS / Linux

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_nisp.txt -r requirements_assistant.txt
python -m streamlit run nisp_local_assistant.py
```

## Talk to it

Type a research goal instead of choosing a script. Examples:

```text
Analyse OBJ_ID 2689353840663761572, classify it and estimate its redshift.
```

```text
I also want an independent emission-line redshift check and a VIS cutout.
```

```text
Find the black-hole mass, using my adopted redshift z=2.31.
```

```text
Measure NISP sensitivity for 120 spectra in Q1.
```

```text
Compare Q1 quasar clustering with Planck CMB lensing.
```

```text
Search the cone at RA=267.78, Dec=65.53 within 3 arcmin.
```

The assistant remembers the active object/task for short follow-ups in the current Streamlit session. For an identified task, review the proposed plan and click **Run this analysis**, or reply `yeah, run it`. If an essential input is missing (for example an OBJ_ID or sky coordinate), it asks for that information rather than guessing.

## What it can route today

- **One object:** retrieve a spectrum by Euclid OBJ_ID; template-match quasar vs star; run the independent emission-line scan; screen foreground absorbers; retrieve VIS image cutouts; and calculate rest-frame/luminosity/derived-property products when an adopted redshift is explicitly provided.
- **A list of objects:** retrieve spectra and run known-quasar template verification, or search for close candidate lensed-quasar pairs.
- **Population sensitivity:** run the existing stratified NISP S/N survey for a requested number of spectra.
- **Sky region:** query the Euclid archive for sources with published spectra in an RA/Dec cone.
- **Quasar cosmology:** run the existing Q1 candidate-count, comoving-density, and lookback-time analysis.
- **Clustering:** run Q1 angular clustering, Limber inversion, quasar bias and host-halo mass analysis.
- **Dark-matter cross-correlations:** build the required Q1 clustering sample when needed, then run the quasar–galaxy–Planck CMB-lensing comparison.
- **Extragalactic clusters and lensing:** run Examples 06 and 07, including the shared Example 06 search cache.
- **Local spectra:** upload one or more FITS files in the sidebar and ask the assistant to analyse the attachments.

The parser is intentionally conservative. This first version uses a deterministic natural-language intent router with explicit scientific workflows; it is **not a general-purpose LLM chatbot** and does not invent arbitrary Python analyses. Unsupported or ambiguous requests are sent back as clarifying questions. The planner is unit-tested in CI and kept separate from the scientific pipeline so it can later be expanded or replaced without rewriting the analysis code.

## Ask for literature

The assistant can search for research references directly in the chat:

```text
Have you got papers on denoising Euclid VIS images?
```

```text
Have you considered relevant papers for this analysis?
```

```text
Find Nature and MNRAS papers about quasar clustering and bias.
```

The sidebar option **Suggest papers after analyses** enables a short automatic reading list after a successful pipeline run. The search uses arXiv, OpenAlex and Crossref; NASA ADS is added when `ADS_API_TOKEN` is configured. Results are cached for seven days. Each item includes its metadata source, authors/date/venue when indexed, DOI/arXiv ID, abstract-derived method note, and the reason it matched. OpenAlex affiliation data can flag Leiden-linked authors when present.

The search does not scrape every publisher or university web page, and index coverage/affiliations are incomplete. An arXiv item is not peer reviewed by virtue of being on arXiv. Journal metadata is a bibliographic record, not a guarantee of peer-review status. The method note is from the indexed abstract, not a full-text critical review. See [LITERATURE_SEARCH.md](LITERATURE_SEARCH.md).

## VIS images and cosmology plots

The VIS cutout action keeps the archive FITS and raw PNG and creates a separate PSF-matched display companion, a same-stretch quality-comparison figure and a processing JSON. The filtered view is for visual inspection only; it has a broader effective PSF and must not be used for photometry, morphology, astrometry, weak-lensing shapes or lens modelling. See [VIS_IMAGE_PROCESSING.md](VIS_IMAGE_PROCESSING.md).

The Q1 quasar-candidate cosmology figure now uses a corrected comoving shell-volume normalisation, exact Poisson count intervals and an assumptions JSON. Its density is explicitly an observed, selection-incomplete candidate density under a configurable nominal area. It is not a completeness-corrected luminosity function. Example 07 writes a lens-method assumptions manifest; its SIS/point-mass curves are model scenarios, not a measured lens optical depth. See [COSMOLOGY_PLOTTING.md](COSMOLOGY_PLOTTING.md).

## Scientific safeguards

- A template-matched redshift is a candidate, not an automatically adopted spectroscopic redshift.
- Rest-frame luminosities, line luminosities, and single-epoch black-hole mass estimators are run only when an adopted redshift is supplied explicitly.
- Population-level examples are treated as catalogue analyses, not as single-object OBJ_ID workflows.
- The assistant displays limitations before execution and saves the command(s) and console output for reproducibility.

## Inputs, releases and network access

The sidebar selects the default release (Q1 or DR1) and accepts local FITS attachments. Archive retrieval requires internet access. Local FITS analysis can run offline unless an image cutout is requested. The Example 04–07 scripts use their own documented Q1/DR1 example datasets and assumptions.

## Outputs

Each newly launched task is stored under `assistant_runs/<timestamp>_<task>/`. The chat shows generated PNG figures and CSV previews; CSV outputs can be downloaded. The run directory also contains `run_command.txt` and `console.log`. Large catalogues stay on disk rather than being loaded into browser memory.

## Manual launch

```bash
python -m streamlit run nisp_local_assistant.py
```

No LLM service or API key is required. The core scholarly providers are also keyless; NASA ADS is optional and requires an ADS token. The chat planner remains deterministic and routes only supported research workflows.
