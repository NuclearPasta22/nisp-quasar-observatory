"""Local Streamlit front-end for the existing Euclid/NISP workbench.

This app deliberately does not reimplement any scientific analysis. It builds
argument lists and launches the repository's existing scripts as subprocesses.
"""
from __future__ import annotations

import csv
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
WORKBENCH = ROOT / "nisp_quasar_workbench.py"
RUNS_ROOT = ROOT / "assistant_runs"

WORKFLOWS = [
    "Single object — fetch by OBJ_ID",
    "Multiple objects — verify known quasars",
    "Multiple objects — search for lensed pairs",
    "Population — NISP S/N and sensitivity survey",
    "Sky cone — discover and fetch spectra",
    "Local FITS — analyse files on this computer",
    "Example 04 — build quasar clustering sample",
    "Example 04 — faint-tail inspection (after an S/N survey)",
    "Example 04 — bright/faint comparison",
    "Example 04 — quasar cosmology plots",
    "Example 05 — quasar × galaxy × CMB-lensing cross-correlations",
    "Example 06 — extragalactic clusters and blind lens search",
    "Example 07 — lens S/N survey",
]

EXAMPLE_SCRIPTS = {
    "Example 04 — build quasar clustering sample": ROOT / "examples/04_snr_survey/make_clustering_demo.py",
    "Example 04 — faint-tail inspection (after an S/N survey)": ROOT / "examples/04_snr_survey/make_faint_tail_figure.py",
    "Example 04 — bright/faint comparison": ROOT / "examples/04_snr_survey/make_bright_faint_comparison.py",
    "Example 04 — quasar cosmology plots": ROOT / "examples/04_snr_survey/make_cosmology_demo.py",
    "Example 05 — quasar × galaxy × CMB-lensing cross-correlations": ROOT / "examples/05_dark_matter/make_dm_crosscorr_demo.py",
    "Example 06 — extragalactic clusters and blind lens search": ROOT / "examples/06_extragalactic_clusters/make_extragalactic_demo.py",
    "Example 07 — lens S/N survey": ROOT / "examples/07_lens_snr_survey/make_lens_snr_survey.py",
}


def parse_ids(raw: str) -> list[int]:
    """Accept one OBJ_ID per line, whitespace/comma separated, with # comments."""
    found: list[int] = []
    for line in raw.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        for token in re.split(r"[\s,;]+", line):
            if not token:
                continue
            try:
                found.append(int(token))
            except ValueError:
                # A CSV header or explanatory label is harmless; actual IDs
                # are validated below rather than guessed from arbitrary text.
                continue
    return list(dict.fromkeys(found))


def new_run_dir(label: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")[:42] or "run"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = RUNS_ROOT / f"{stamp}_{slug}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def resolve_user_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def add_object_options(command: list[str], redshift: str, match_templates: bool,
                       auto_z: bool, lens_screen: bool, vis_cutout: bool,
                       cutout_instrument: str, cutout_size: float,
                       art: bool, no_target_marker: bool) -> None:
    if match_templates:
        command.append("--match-templates")
    if auto_z:
        command.append("--auto-z")
    if redshift.strip():
        try:
            z = float(redshift)
        except ValueError as exc:
            raise ValueError("The adopted redshift must be a number.") from exc
        if z < 0:
            raise ValueError("The adopted redshift cannot be negative.")
        command.extend(["--z", str(z)])
    else:
        z = None
    if lens_screen:
        if not match_templates and z is None:
            raise ValueError("Lens screening needs template matching or an adopted redshift.")
        command.append("--lens-screen")
    if vis_cutout:
        command.extend(["--vis-cutout", "--cutout-instrument", cutout_instrument,
                        "--cutout-size", str(cutout_size)])
        if no_target_marker:
            command.append("--no-target-marker")
    if art:
        if z is None:
            raise ValueError("The artistic rendering requires an explicitly adopted redshift.")
        command.append("--art")


def render_results(run_dir: Path, log: str, return_code: int) -> None:
    st.subheader("Run results")
    if return_code == 0:
        st.success(f"Pipeline finished successfully. Output folder: {run_dir.relative_to(ROOT) if run_dir.is_relative_to(ROOT) else run_dir}")
    else:
        st.error(f"Pipeline exited with status {return_code}. The log below contains the error.")
    if log:
        with st.expander("Pipeline console output", expanded=(return_code != 0)):
            st.code(log[-24000:], language="text")

    images = sorted(run_dir.rglob("*.png"))
    if images:
        st.markdown("**Figures produced**")
        for image_path in images:
            with st.expander(image_path.relative_to(run_dir).as_posix(), expanded=False):
                st.image(str(image_path), use_container_width=True)

    tables = sorted(run_dir.rglob("*.csv"))
    if tables:
        st.markdown("**Tables produced**")
        for table_path in tables:
            with st.expander(table_path.relative_to(run_dir).as_posix(), expanded=False):
                try:
                    with table_path.open("r", encoding="utf-8-sig", newline="") as handle:
                        reader = csv.DictReader(handle)
                    rows = []
                    row_count = 0
                    for row in reader:
                        row_count += 1
                        if len(rows) < 200:
                            rows.append(row)
                    if row_count:
                        st.caption(f"{row_count:,} rows; previewing the first {len(rows)}.")
                        st.dataframe(rows, use_container_width=True)
                    else:
                        st.info("This CSV is empty.")
                except Exception as exc:
                    st.warning(f"Could not preview this CSV: {exc}")
                if table_path.stat().st_size <= 25 * 1024 * 1024:
                    st.download_button(
                        "Download CSV",
                        data=table_path.read_bytes(),
                        file_name=table_path.name,
                        mime="text/csv",
                        key=f"download_{table_path.resolve()}",
                    )
                else:
                    st.caption("Large CSV (>25 MB): use the file in the run directory to avoid loading it into the browser session.")

    other_files = [p for p in run_dir.rglob("*") if p.is_file()
                   and p.suffix.lower() not in {".png", ".csv", ".log"}]
    if other_files:
        with st.expander(f"Other output files ({len(other_files)})"):
            for path in other_files[:100]:
                st.write(path.relative_to(run_dir).as_posix())


def execute(command: list[str], run_dir: Path) -> None:
    """Run a repository script without a shell and stream its output to the UI."""
    st.markdown("**Command being executed**")
    st.code(shlex.join(command), language="bash")
    log_lines: list[str] = []
    console = st.empty()
    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with st.status("Running the repository pipeline…", expanded=True) as status:
            assert process.stdout is not None
            for line in iter(process.stdout.readline, ""):
                log_lines.append(line.rstrip("\n"))
                console.code("\n".join(log_lines[-70:]), language="text")
            return_code = process.wait()
            status.update(
                label="Pipeline completed" if return_code == 0 else "Pipeline returned an error",
                state="complete" if return_code == 0 else "error",
                expanded=return_code != 0,
            )
    except OSError as exc:
        st.error(f"Could not start the process: {exc}")
        return
    log = "\n".join(log_lines)
    (run_dir / "run_command.txt").write_text(shlex.join(command) + "\n", encoding="utf-8")
    (run_dir / "console.log").write_text(log + "\n", encoding="utf-8")
    st.session_state["last_run_dir"] = str(run_dir)
    st.session_state["last_log"] = log
    st.session_state["last_return_code"] = return_code
    render_results(run_dir, log, return_code)


st.set_page_config(page_title="NISP Local Research Assistant", page_icon="🔭",
                   layout="wide")
st.title("NISP Local Research Assistant")
st.caption(
    "A local control panel for the repository's existing Euclid/NISP scripts. "
    "It does not replace or reimplement the scientific pipeline."
)

if not WORKBENCH.is_file():
    st.error("Place this app in the repository root, next to nisp_quasar_workbench.py.")
    st.stop()

with st.sidebar:
    st.header("Workflow")
    workflow = st.selectbox("Choose an analysis", WORKFLOWS)
    # The preloaded example OBJ_ID and verified list are from Q1.
    release = st.selectbox("Euclid archive release", ["dr1", "q1"], index=1)
    st.divider()
    st.caption("Archive-based workflows need an internet connection. Previously downloaded spectra and local FITS workflows can be analysed offline.")
    st.caption("Examples 04–07 run their documented Q1/DR1 example datasets; the release selector applies to the core workbench workflows.")

with st.form("workflow_form"):
    command: list[str] | None = None
    run_dir: Path | None = None

    if workflow == "Single object — fetch by OBJ_ID":
        st.subheader("Analyse one Euclid source")
        st.write("Enter an OBJ_ID. The workbench fetches its public NISP spectrum from the ESA archive, then runs the selected analysis.")
        obj_id_text = st.text_input("Euclid OBJ_ID", value="2689353840663761572")
        c1, c2 = st.columns(2)
        with c1:
            match_templates = st.checkbox("Quasar/star template matching + redshift fit", value=True)
            auto_z = st.checkbox("Also run the independent emission-line redshift scan", value=False)
            lens_screen = st.checkbox("Screen for foreground absorbers / lens candidates", value=False)
        with c2:
            adopted_z = st.text_input("Adopted spectroscopic redshift (optional)", value="",
                                      help="Enter a redshift you have independently adopted. The app never promotes a template suggestion automatically.")
            vis_cutout = st.checkbox("Fetch a real Euclid image cutout", value=False)
            art = st.checkbox("Render the quasar illustration (requires adopted redshift)", value=False)
        with st.expander("Image and quality options"):
            cutout_instrument = st.selectbox("Cutout instrument", ["VIS", "NISP"])
            cutout_size = st.number_input("Cutout radius (arcsec)", min_value=1.0, max_value=120.0, value=12.0, step=1.0)
            no_target_marker = st.checkbox("Do not draw a target marker on the cutout", value=False)
        submitted = st.form_submit_button("Run object analysis", type="primary")
        if submitted:
            try:
                obj_id = int(obj_id_text.strip())
                run_dir = new_run_dir(f"object_{obj_id}")
                out_dir = run_dir / "results"
                out_dir.mkdir()
                id_file = run_dir / "source_ids.txt"
                id_file.write_text(f"{obj_id}\n", encoding="utf-8")
                command = [sys.executable, "-u", str(WORKBENCH), "--fetch-obj-ids",
                           str(id_file), "--obj-id", str(obj_id), "--release", release,
                           "--out", str(out_dir)]
                add_object_options(command, adopted_z, match_templates, auto_z,
                                   lens_screen, vis_cutout, cutout_instrument,
                                   cutout_size, art, no_target_marker)
            except Exception as exc:
                st.error(str(exc))

    elif workflow in {
        "Multiple objects — verify known quasars",
        "Multiple objects — search for lensed pairs",
    }:
        is_verify = workflow.startswith("Multiple objects — verify")
        st.subheader("Batch analysis")
        st.write("Paste IDs separated by newlines, spaces, or commas. Lines beginning with # are ignored.")
        default_ids = ""
        verified_file = ROOT / "euclid_q1_quasar_obj_ids_verified.txt"
        if verified_file.is_file():
            default_ids = verified_file.read_text(encoding="utf-8")
        raw_ids = st.text_area("OBJ_ID list", value=default_ids, height=180)
        st.caption("The included verified-QSO list is a Q1 sample. Replace it with your own sample as needed.")
        batch_release = st.selectbox("Release for this ID list", ["q1", "dr1"], index=0)
        submitted = st.form_submit_button("Run batch analysis", type="primary")
        if submitted:
            ids = parse_ids(raw_ids)
            if not ids:
                st.error("Enter at least one valid integer OBJ_ID.")
            else:
                run_dir = new_run_dir("batch_verification" if is_verify else "lens_pair_search")
                out_dir = run_dir / "results"
                out_dir.mkdir()
                id_file = run_dir / "source_ids.txt"
                id_file.write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
                command = [sys.executable, "-u", str(WORKBENCH),
                           "--fetch-obj-ids", str(id_file), "--release", batch_release,
                           "--out", str(out_dir)]
                if is_verify:
                    command.extend(["--batch-verify", str(id_file)])
                else:
                    command.append("--lens-pairs")

    elif workflow == "Population — NISP S/N and sensitivity survey":
        st.subheader("Population-level instrument sensitivity")
        st.write("Queries the release's quasar-candidate population and re-measures a stratified sample of real NISP spectra.")
        sample_n = st.number_input("Number of spectra to fetch and re-measure", min_value=1, max_value=1000, value=42, step=1)
        st.info("This is an archive-scale survey, not a single-object analysis. The workbench caches retrieved spectra in the output directory.")
        submitted = st.form_submit_button("Run S/N survey", type="primary")
        if submitted:
            run_dir = new_run_dir("snr_survey")
            out_dir = run_dir / "results"
            out_dir.mkdir()
            command = [sys.executable, "-u", str(WORKBENCH),
                       "--snr-survey", str(int(sample_n)), "--release", release,
                       "--out", str(out_dir)]

    elif workflow == "Sky cone — discover and fetch spectra":
        st.subheader("Search a patch of sky")
        c1, c2, c3 = st.columns(3)
        with c1:
            ra = st.number_input("Right ascension (degrees)", min_value=0.0, max_value=360.0, value=267.78, step=0.01, format="%.5f")
        with c2:
            dec = st.number_input("Declination (degrees)", min_value=-90.0, max_value=90.0, value=65.53, step=0.01, format="%.5f")
        with c3:
            radius = st.number_input("Cone radius (arcmin)", min_value=0.01, max_value=120.0, value=2.0, step=0.5)
        fetch_max = st.number_input("Maximum number of spectra to fetch", min_value=1, max_value=1000, value=100, step=10)
        pair_search = st.checkbox("After retrieval, run the close-pair lens search", value=False)
        st.info("Without the pair-search option, this workflow retrieves the cone catalogue and spectra and saves a fetch report for later analysis.")
        submitted = st.form_submit_button("Run sky-cone query", type="primary")
        if submitted:
            run_dir = new_run_dir("sky_cone")
            out_dir = run_dir / "results"
            out_dir.mkdir()
            command = [sys.executable, "-u", str(WORKBENCH),
                       "--dr1-cone", str(ra), str(dec), str(radius),
                       "--fetch-max", str(int(fetch_max)), "--release", release,
                       "--out", str(out_dir)]
            if pair_search:
                command.append("--lens-pairs")

    elif workflow == "Local FITS — analyse files on this computer":
        st.subheader("Analyse local FITS products")
        uploads = st.file_uploader("Upload one or more FITS spectra", type=["fits", "fit", "fts", "gz"], accept_multiple_files=True)
        local_obj_id = st.text_input("OBJ_ID (optional; required for a multi-object combined product)", value="")
        c1, c2 = st.columns(2)
        with c1:
            match_templates = st.checkbox("Run quasar/star template matching", value=True)
            auto_z = st.checkbox("Also run line-pattern redshift scan", value=False)
            lens_screen = st.checkbox("Screen for foreground absorbers", value=False)
        with c2:
            adopted_z = st.text_input("Adopted redshift (optional)", value="")
            vis_cutout = st.checkbox("Fetch Euclid VIS cutout", value=False)
            art = st.checkbox("Render quasar illustration (requires adopted redshift)", value=False)
        submitted = st.form_submit_button("Analyse uploaded spectra", type="primary")
        if submitted:
            if not uploads:
                st.error("Upload at least one FITS file.")
            else:
                try:
                    run_dir = new_run_dir("local_fits")
                    input_dir = run_dir / "input_spectra"
                    input_dir.mkdir()
                    out_dir = run_dir / "results"
                    out_dir.mkdir()
                    local_files = []
                    for index, uploaded in enumerate(uploads, start=1):
                        safe_name = Path(uploaded.name).name
                        target = input_dir / f"{index:02d}_{safe_name}"
                        target.write_bytes(uploaded.getbuffer())
                        local_files.append(str(target))
                    command = [sys.executable, "-u", str(WORKBENCH), *local_files,
                               "--out", str(out_dir)]
                    if local_obj_id.strip():
                        command.extend(["--obj-id", str(int(local_obj_id.strip()))])
                    add_object_options(command, adopted_z, match_templates, auto_z,
                                       lens_screen, vis_cutout, "VIS", 12.0,
                                       art, False)
                except Exception as exc:
                    st.error(str(exc))

    else:
        st.subheader("Run a repository example")
        st.caption("These launch the scripts already in examples/. Some require inputs or caches produced by an earlier example.")
        if workflow == "Example 04 — build quasar clustering sample":
            run_dir_text = st.text_input("Working/output directory", value="assistant_runs/phase_l")
            st.warning("This queries the Q1 catalogue and can take time. Its output is also the prerequisite for Example 05.")
            submitted = st.form_submit_button("Run Example 04 clustering", type="primary")
            if submitted:
                run_dir = resolve_user_path(run_dir_text)
                run_dir.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", str(EXAMPLE_SCRIPTS[workflow]), str(run_dir)]

        elif workflow in {
            "Example 04 — faint-tail inspection (after an S/N survey)",
            "Example 04 — bright/faint comparison",
            "Example 04 — quasar cosmology plots",
        }:
            default_snr_dir = st.session_state.get("last_snr_output_dir", "assistant_runs/snr_survey")
            run_dir_text = st.text_input("Existing S/N survey output directory", value=default_snr_dir)
            st.info("Run the main 'Population — NISP S/N and sensitivity survey' first. Its most recent output directory is filled in automatically when available.")
            submitted = st.form_submit_button("Run selected post-processing script", type="primary")
            if submitted:
                run_dir = resolve_user_path(run_dir_text)
                if not run_dir.is_dir():
                    st.error(f"Directory does not exist: {run_dir}")
                    run_dir = None
                elif workflow.endswith("faint-tail inspection (after an S/N survey)") and not (run_dir / "snr_survey_objects.csv").is_file():
                    st.error("snr_survey_objects.csv is missing. Run the S/N survey first.")
                    run_dir = None
                else:
                    command = [sys.executable, "-u", str(EXAMPLE_SCRIPTS[workflow]), str(run_dir)]

        elif workflow == "Example 05 — quasar × galaxy × CMB-lensing cross-correlations":
            run_dir_text = st.text_input("Example 04 clustering run directory", value="assistant_runs/phase_l")
            st.warning("Requires the cached Q1 quasar clustering sample created by Example 04. Planck lensing products are downloaded and cached on the first run.")
            submitted = st.form_submit_button("Run Example 05", type="primary")
            if submitted:
                run_dir = resolve_user_path(run_dir_text)
                if not run_dir.is_dir() or not (run_dir / "quasar_clustering_sample.csv").is_file():
                    st.error("The run directory must contain quasar_clustering_sample.csv. Run Example 04 clustering first.")
                    run_dir = None
                else:
                    command = [sys.executable, "-u", str(EXAMPLE_SCRIPTS[workflow]), str(run_dir)]

        elif workflow in {
            "Example 06 — extragalactic clusters and blind lens search",
            "Example 07 — lens S/N survey",
        }:
            run_dir_text = st.text_input(
                "Working/output directory",
                value="assistant_runs/example_06" if "Example 06" in workflow else "assistant_runs/example_06",
                help="Use the same directory for Examples 06 and 07 so Example 07 can reuse Example 06's cached search catalogues.",
            )
            offline = st.checkbox("Offline mode — use committed catalogues and local caches only", value=False)
            st.info("Recommended order: run Example 06 first, then Example 07 using the same output directory to reuse its cached search catalogues. Online mode can download public Euclid archive products; offline mode may omit figures that need uncached images.")
            submitted = st.form_submit_button("Run selected example", type="primary")
            if submitted:
                run_dir = resolve_user_path(run_dir_text)
                run_dir.mkdir(parents=True, exist_ok=True)
                command = [sys.executable, "-u", str(EXAMPLE_SCRIPTS[workflow]), "--run-dir", str(run_dir)]
                if offline:
                    command.append("--no-download")

    if "submitted" in locals() and submitted and command and run_dir:
        execute(command, run_dir)

st.divider()
st.caption(
    "Scientific results come from the repository scripts. The interface only selects inputs, "
    "constructs their command-line arguments, runs them, and displays the files they produce."
)

if "last_run_dir" in st.session_state and not (
    "submitted" in locals() and submitted and command and run_dir
):
    previous = Path(st.session_state["last_run_dir"])
    if previous.is_dir():
        with st.expander("Show the previous run from this session"):
            render_results(previous, st.session_state.get("last_log", ""),
                           st.session_state.get("last_return_code", 0))
