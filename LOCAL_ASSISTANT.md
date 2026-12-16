# NISP Local Research Assistant

A small local Streamlit interface for selecting and launching the analyses already
implemented in this repository. It is intentionally a **front-end to the existing
pipeline**, not a second implementation of the scientific methods.

## Windows quick start

1. Install Python 3.10 or newer (the Python launcher \`py\` should be available).
2. Double-click \`install_nisp_assistant.bat\` once.
3. Double-click \`run_nisp_assistant.bat\` whenever you want to use the interface.
4. Streamlit opens the local interface in your browser. The app and all analysis
   processes run on your computer.

The setup creates a local \`.venv\` environment and installs the core workbench
requirements plus Streamlit. The virtual environment and generated run products
are excluded from Git.

## macOS / Linux

From the repository root:

\`\`\`bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_nisp.txt -r requirements_assistant.txt
python -m streamlit run nisp_local_assistant.py
\`\`\`

The GUI writes each run's exact shell-quoted command to `run_command.txt` and captured stdout/stderr to `console.log`, alongside the pipeline outputs.

## Available workflows

- **Single object by OBJ_ID:** fetches the source spectrum from the selected ESA
  Euclid release and runs the existing workbench. Template matching, the
  independent line scan, foreground-absorber screening, image cutouts, and
  adopted-redshift products are selectable.
- **Batch verification:** fetches a supplied ID list and invokes the workbench's
  existing \`--batch-verify\` mode. The repository's verified-QSO list is preloaded.
- **Lensed-pair search:** fetches a source list and invokes \`--lens-pairs\`.
- **Population S/N survey:** invokes \`--snr-survey\`.
- **Sky cone:** invokes \`--dr1-cone\`, downloads up to the selected cap, and writes
  the archive source table and fetch report. The optional pair search runs on the
  retrieved spectra.
- **Local FITS:** upload one or more existing FITS files and pass them to the same
  workbench without archive retrieval.
- **Examples 04–07:** launch the existing example scripts. The UI explains
  prerequisites for the post-processing and cross-correlation scripts.

## Important scientific behaviour

The interface does not automatically adopt a redshift suggested by template
matching. Enter an independently adopted redshift explicitly to request
rest-frame luminosities, line luminosities, black-hole mass estimates, and
other redshift-dependent quantities. This preserves the workbench's intended
separation between a candidate redshift and an adopted spectroscopic redshift.

A spectrum fetched from the archive requires an internet connection. Local FITS
analysis can run without one unless an image cutout is requested. Example 06/07
also offer offline modes. Archive queries and population-level analyses can take
substantial time; the console output is streamed into the interface.

The Examples 04–07 scripts use their documented fixed Q1/DR1 catalogue configuration; the sidebar release selector applies to the core workbench's object, batch, S/N, and sky-cone workflows.

## Outputs

Each GUI run is stored under \`assistant_runs/<timestamp>_<workflow>/\`. The app
shows generated PNG figures, previews CSV tables, and offers CSV downloads. The
full output directory remains available on disk for FITS products, logs, and
reproducibility.

## Run it manually

\`\`\`bash
python -m streamlit run nisp_local_assistant.py
\`\`\`

No LLM or API key is required. The "assistant" is a local workflow interface:
the scientific calculations remain in the repository's own Python scripts.
