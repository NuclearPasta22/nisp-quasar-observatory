"""Chat-first local research assistant for the Euclid/NISP workbench."""
from __future__ import annotations

import csv
import shlex
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from itertools import islice
from pathlib import Path
from typing import Any

import streamlit as st
from nisp_assistant_planner import is_confirmation, plan_request
from nisp_literature import literature_query_for_intent, search_literature

ROOT = Path(__file__).resolve().parent
WORKBENCH = ROOT / "nisp_quasar_workbench.py"
RUNS_ROOT = ROOT / "assistant_runs"
SCRIPTS = {
    "quasar_clustering": ROOT / "examples/04_snr_survey/make_clustering_demo.py",
    "faint_tail": ROOT / "examples/04_snr_survey/make_faint_tail_figure.py",
    "bright_faint": ROOT / "examples/04_snr_survey/make_bright_faint_comparison.py",
    "quasar_cosmology": ROOT / "examples/04_snr_survey/make_cosmology_demo.py",
    "dark_matter_crosscorr": ROOT / "examples/05_dark_matter/make_dm_crosscorr_demo.py",
    "extragalactic_clusters": ROOT / "examples/06_extragalactic_clusters/make_extragalactic_demo.py",
    "lens_snr_survey": ROOT / "examples/07_lens_snr_survey/make_lens_snr_survey.py",
}
PLAN_LABELS = {
    "single_object": "Single-object spectroscopy",
    "local_fits": "Local FITS spectroscopy",
    "batch_verify": "Batch quasar verification",
    "lens_pairs": "Lensed-quasar pair search",
    "sky_cone": "Euclid sky-cone query",
    "snr_survey": "NISP population sensitivity",
    "quasar_clustering": "Quasar clustering",
    "quasar_cosmology": "Quasar cosmology",
    "dark_matter_crosscorr": "Quasar × galaxy × CMB lensing",
    "extragalactic_clusters": "Extragalactic clusters and blind lens search",
    "lens_snr_survey": "Lens sensitivity survey",
    "faint_tail": "Faint-tail spectral inspection",
    "bright_faint": "Bright/faint comparison",
    "literature_search": "Scientific literature search",
}


def init_state() -> None:
    defaults = {
        "messages": [{
            "role": "assistant",
            "content": (
                "Hello! Tell me what you would like to investigate. You can use "
                "ordinary language; you do not need to know the script names or "
                "command-line options.\n\n"
                "For example: “Analyse OBJ_ID 2689353840663761572, classify it "
                "and find its redshift”, or “Compare the Q1 quasar clustering "
                "with Planck CMB lensing”."
            ),
        }],
        "pending_plan": None,
        "last_snr_dir": None,
        "last_clustering_dir": None,
        "last_example06_dir": None,
        "last_run_dir": None,
        "last_log": "",
        "last_return_code": None,
        "last_release": "q1",
        "last_analysis_intent": None,
        "literature_results": None,
        "auto_literature": True,
        "run_counter": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def new_run_dir(label: str) -> Path:
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = RUNS_ROOT / f"{stamp}_{label}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def run_literature_search(query: str, *, related_intent: str | None = None) -> dict[str, Any]:
    """Search and persist an auditable set of academic metadata records."""
    with st.spinner("Searching arXiv, OpenAlex and Crossref…"):
        result = search_literature(query, max_results=7)
    result["related_intent"] = related_intent
    st.session_state["literature_results"] = result
    last_run_dir = st.session_state.get("last_run_dir")
    if last_run_dir:
        try:
            path = Path(last_run_dir)
            path.mkdir(parents=True, exist_ok=True)
            (path / "literature_suggestions.json").write_text(
                __import__("json").dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass
    return result


def render_literature_results(result: dict[str, Any] | None) -> None:
    if not result:
        return
    papers = result.get("papers") or []
    st.markdown("### Have you considered these papers?")
    st.caption(
        "Ranked metadata matches. The method note is taken from the indexed abstract, "
        "not a full-text verification; open the source record before relying on it."
    )
    if not papers:
        st.info("No matching records were returned. Try a more specific topic, or check the provider messages below.")
    for index, paper in enumerate(papers, start=1):
        with st.container(border=True):
            st.write(f"{index}. {paper.get('title') or 'Untitled record'}")
            authors = paper.get("authors") or []
            author_line = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
            venue = paper.get("venue") or "Venue not reported"
            date = paper.get("publication_date") or "Date not reported"
            st.caption(f"{author_line or 'Authors not reported'} · {date} · {venue}")
            st.caption(
                f"Record: {paper.get('publication_status', 'Status not established')} · "
                f"Provider: {', '.join(paper.get('providers') or [paper.get('provider', 'unknown')])}"
            )
            identifiers = []
            if paper.get("doi"):
                identifiers.append("DOI: " + paper["doi"])
            if paper.get("arxiv_id"):
                identifiers.append("arXiv: " + paper["arxiv_id"])
            if identifiers:
                st.caption(" · ".join(identifiers))
            if paper.get("has_leiden_affiliation"):
                st.caption("Leiden affiliation appears in the indexed authorship metadata.")
            if paper.get("requested_venue_match"):
                st.caption("Matches at least one requested venue/institution preference.")
            st.markdown("**Method note from indexed abstract**")
            st.write(paper.get("method_excerpt") or "No abstract method note returned.")
            st.markdown("**Why it may be relevant**")
            st.write(paper.get("why_relevant") or "Relevance needs manual assessment.")
            if paper.get("url"):
                st.link_button("Open publication / preprint record", paper["url"])
    errors = result.get("provider_errors") or []
    if errors:
        with st.expander("Provider messages"):
            for error in errors:
                st.warning(error)
    st.caption(
        "Search providers: " + ", ".join(result.get("providers") or []) +
        (" · results read from local cache" if result.get("from_cache") else "")
    )


def add_object_arguments(command: list[str], params: dict[str, Any]) -> None:
    if params.get("match_templates", True):
        command.append("--match-templates")
    if params.get("auto_z"):
        command.append("--auto-z")
    z = params.get("adopted_redshift")
    if z is not None:
        command.extend(["--z", str(z)])
    if params.get("lens_screen"):
        command.append("--lens-screen")
    if params.get("vis_cutout"):
        command.extend(["--vis-cutout", "--cutout-instrument", "VIS",
                        "--cutout-size", "12"])
    if params.get("art"):
        if z is not None:
            command.append("--art")
        else:
            st.warning("The illustration was not enabled because no adopted redshift was supplied.")


def write_id_file(run_dir: Path, ids: list[int]) -> Path:
    path = run_dir / "obj_ids.txt"
    path.write_text("\n".join(str(int(value)) for value in ids) + "\n", encoding="utf-8")
    return path


def build_commands(
    plan_data: dict[str, Any],
    run_dir: Path,
    uploaded_files: list[Any],
) -> tuple[list[tuple[str, list[str]]], Path, dict[str, Any]]:
    """Build existing repository CLI calls for an approved plan."""
    intent = plan_data["intent"]
    params = dict(plan_data.get("params", {}))
    release = params.get("release", st.session_state.get("last_release", "q1"))
    steps: list[tuple[str, list[str]]] = []
    output_dir = run_dir / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    def wb(label: str, *args: str) -> None:
        steps.append((label, [sys.executable, "-u", str(WORKBENCH), *map(str, args)]))

    def example(label: str, key: str, *args: str) -> None:
        steps.append((label, [sys.executable, "-u", str(SCRIPTS[key]), *map(str, args)]))

    if intent == "single_object":
        ids = params.get("obj_ids") or []
        if not ids:
            raise ValueError("No OBJ_ID was supplied.")
        id_file = write_id_file(run_dir, ids)
        args = ["--fetch-obj-ids", str(id_file), "--obj-id", str(ids[0]),
                "--release", release, "--out", str(output_dir)]
        add_object_arguments(args, params)
        wb("Retrieve and analyse the Euclid/NISP spectrum", *args)

    elif intent == "local_fits":
        if not uploaded_files:
            raise ValueError("Attach at least one FITS file in the sidebar.")
        input_dir = run_dir / "input_spectra"
        input_dir.mkdir(parents=True, exist_ok=True)
        local_paths = []
        for index, uploaded in enumerate(uploaded_files, start=1):
            suffix = Path(uploaded.name).suffix or ".fits"
            target = input_dir / f"{index:02d}_{Path(uploaded.name).stem}{suffix}"
            target.write_bytes(uploaded.getvalue())
            local_paths.append(str(target))
        args = [*local_paths, "--out", str(output_dir)]
        ids = params.get("obj_ids") or []
        if len(ids) == 1:
            args.extend(["--obj-id", str(ids[0])])
        add_object_arguments(args, params)
        wb("Analyse the attached FITS spectrum(s)", *args)

    elif intent in {"batch_verify", "lens_pairs"}:
        ids = params.get("obj_ids") or []
        if not ids:
            raise ValueError("The ID list is empty.")
        id_file = write_id_file(run_dir, ids)
        args = ["--fetch-obj-ids", str(id_file), "--release", release,
                "--out", str(output_dir)]
        if intent == "batch_verify":
            args.extend(["--batch-verify", str(id_file)])
            wb("Retrieve and verify the listed quasar candidates", *args)
        else:
            args.append("--lens-pairs")
            wb("Retrieve spectra and search for candidate lensed pairs", *args)

    elif intent == "snr_survey":
        wb("Run the NISP population sensitivity survey",
           "--snr-survey", str(params.get("sample_n", 70)),
           "--release", release, "--out", str(output_dir))
        st.session_state["last_snr_dir"] = str(output_dir)

    elif intent == "sky_cone":
        args = ["--dr1-cone", str(params["ra"]), str(params["dec"]),
                str(params["radius_arcmin"]), "--fetch-max",
                str(params.get("fetch_max", 100)), "--release", release,
                "--out", str(output_dir)]
        if params.get("pair_search"):
            args.append("--lens-pairs")
        wb("Query Euclid sources and retrieve available spectra", *args)

    elif intent == "quasar_clustering":
        example("Build the Q1 quasar clustering measurement", "quasar_clustering", str(run_dir))
        output_dir = run_dir
        st.session_state["last_clustering_dir"] = str(run_dir)

    elif intent == "quasar_cosmology":
        example("Build the Q1 quasar cosmology diagnostics", "quasar_cosmology", str(run_dir))
        output_dir = run_dir

    elif intent == "dark_matter_crosscorr":
        clustering_dir = params.get("run_dir") or st.session_state.get("last_clustering_dir")
        if params.get("chain_clustering") or not clustering_dir:
            clustering_dir = str(run_dir)
            example("Step 1/2 — build the required Q1 clustering sample",
                    "quasar_clustering", clustering_dir)
        else:
            clustering_dir = str(Path(clustering_dir).expanduser().resolve())
        sample = Path(clustering_dir) / "quasar_clustering_sample.csv"
        if not params.get("chain_clustering") and not sample.is_file():
            raise ValueError(
                f"The clustering sample was not found at {sample}. Run the Q1 "
                "clustering analysis first, or ask me to build it."
            )
        example("Step 2/2 — cross-correlate with galaxies and Planck CMB lensing",
                "dark_matter_crosscorr", clustering_dir)
        output_dir = Path(clustering_dir)
        st.session_state["last_clustering_dir"] = clustering_dir

    elif intent == "extragalactic_clusters":
        args = ["--run-dir", str(run_dir)]
        if params.get("offline"):
            args.append("--no-download")
        example("Run the extragalactic-cluster and blind-lens analysis",
                "extragalactic_clusters", *args)
        output_dir = run_dir
        st.session_state["last_example06_dir"] = str(run_dir)

    elif intent == "lens_snr_survey":
        shared_dir = params.get("run_dir") or st.session_state.get("last_example06_dir")
        chain = bool(params.get("chain_example06")) or not shared_dir
        if chain:
            shared_dir = str(run_dir)
            example("Step 1/2 — build the Example 06 lens catalogues",
                    "extragalactic_clusters", "--run-dir", shared_dir)
        else:
            shared_dir = str(Path(shared_dir).expanduser().resolve())
        args = ["--run-dir", shared_dir]
        if params.get("offline"):
            args.append("--no-download")
        example("Step 2/2 — measure lens S/N and sensitivity",
                "lens_snr_survey", *args)
        output_dir = Path(shared_dir)
        st.session_state["last_example06_dir"] = shared_dir

    elif intent in {"faint_tail", "bright_faint"}:
        source_dir = params.get("run_dir") or st.session_state.get("last_snr_dir")
        if not source_dir:
            raise ValueError("Run the NISP population S/N survey first.")
        source_dir = str(Path(source_dir).expanduser().resolve())
        if not Path(source_dir).is_dir():
            raise ValueError(f"The survey output directory does not exist: {source_dir}")
        key = "faint_tail" if intent == "faint_tail" else "bright_faint"
        if intent == "faint_tail" and not (Path(source_dir) / "snr_survey_objects.csv").is_file():
            raise ValueError("The survey's snr_survey_objects.csv is missing.")
        example("Inspect the faint/bright population diagnostics", key, source_dir)
        output_dir = Path(source_dir)
    else:
        raise ValueError(f"Unsupported research task: {intent}")

    return steps, output_dir, params


def run_steps(
    steps: list[tuple[str, list[str]]],
    run_dir: Path,
    output_dir: Path,
) -> tuple[int, str]:
    """Execute a reviewed plan, streaming output and preserving its commands."""
    full_log: list[str] = []
    commands = []
    with st.status("Running the research plan…", expanded=True) as status:
        console = st.empty()
        return_code = 0
        for index, (label, command) in enumerate(steps, start=1):
            commands.append(f"# {label}\n{shlex.join(command)}")
            full_log.append(f"\n{'=' * 14} {label} {'=' * 14}")
            console.code("\n".join(full_log[-80:]), language="text")
            status.update(label=f"Step {index}/{len(steps)} — {label}", state="running")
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
                assert process.stdout is not None
                for line in iter(process.stdout.readline, ""):
                    full_log.append(line.rstrip("\n"))
                    console.code("\n".join(full_log[-80:]), language="text")
                return_code = process.wait()
            except OSError as exc:
                full_log.append(f"Could not start process: {exc}")
                return_code = 127
            if return_code != 0:
                full_log.append(f"Step failed with exit status {return_code}; later steps were not run.")
                break
        status.update(
            label="Research plan completed" if return_code == 0 else "Research plan stopped on an error",
            state="complete" if return_code == 0 else "error",
            expanded=return_code != 0,
        )
    log = "\n".join(full_log)
    (run_dir / "run_command.txt").write_text("\n\n".join(commands) + "\n", encoding="utf-8")
    (run_dir / "console.log").write_text(log + "\n", encoding="utf-8")
    return return_code, log


def render_output(run_dir: Path) -> None:
    """Render output previews without reading entire survey catalogues into RAM."""
    if not run_dir.is_dir():
        return
    images = sorted(run_dir.rglob("*.png"))
    tables = sorted(run_dir.rglob("*.csv"))
    if images:
        st.markdown("#### Figures")
        tabs = st.tabs([p.name for p in images[:8]])
        for tab, path in zip(tabs, images[:8]):
            with tab:
                st.image(str(path), use_container_width=True)
                st.caption(str(path.relative_to(run_dir)))
        for path in images[8:]:
            with st.expander(path.name):
                st.image(str(path), use_container_width=True)
    if tables:
        st.markdown("#### Data products")
        for path in tables:
            with st.expander(f"{path.name} · {path.stat().st_size / 1024:.1f} kB"):
                try:
                    with path.open("r", encoding="utf-8-sig", newline="") as handle:
                        reader = csv.DictReader(handle)
                        preview = list(islice(reader, 200))
                    st.caption("First 200 rows shown at most; the download contains the full table.")
                    if preview:
                        st.dataframe(preview, use_container_width=True)
                    else:
                        st.info("This CSV is empty.")
                except Exception as exc:
                    st.warning(f"Could not preview the CSV: {exc}")
                if path.stat().st_size <= 25 * 1024 * 1024:
                    st.download_button(
                        "Download complete CSV",
                        data=path.read_bytes(),
                        file_name=path.name,
                        mime="text/csv",
                        key=f"download_{path.resolve()}",
                    )
                else:
                    st.caption("Large CSV: open it from the run directory to avoid loading it into the browser session.")
    with st.expander("Run files and reproducibility"):
        for path in sorted(p for p in run_dir.rglob("*") if p.is_file()):
            st.write(str(path.relative_to(run_dir)))


def execute_plan(plan_data: dict[str, Any]) -> None:
    run_dir = new_run_dir(plan_data.get("intent", "analysis"))
    uploaded = st.session_state.get("uploaded_spectra", [])
    output_dir = run_dir
    try:
        steps, output_dir, _ = build_commands(plan_data, run_dir, uploaded)
        st.markdown("**Execution plan**")
        for label, command in steps:
            with st.expander(label, expanded=False):
                st.code(shlex.join(command), language="bash")
        return_code, log = run_steps(steps, run_dir, output_dir)
    except Exception as exc:
        return_code = 2
        log = str(exc)
        (run_dir / "planning_error.txt").write_text(log, encoding="utf-8")
    st.session_state["last_run_dir"] = str(output_dir if return_code == 0 else run_dir)
    st.session_state["last_log"] = log
    st.session_state["last_return_code"] = return_code
    st.session_state["last_analysis_intent"] = plan_data.get("intent")
    st.session_state["show_latest_results"] = True
    st.session_state["literature_results"] = None
    st.session_state["run_counter"] += 1
    if return_code == 0:
        message = f"Finished successfully. The output is saved in {st.session_state['last_run_dir']}."
    else:
        message = f"The analysis stopped with an error (exit status {return_code}). The console log is available below and in {run_dir}."
    st.session_state["messages"].append({"role": "assistant", "content": message})
    st.session_state["pending_plan"] = None
    if return_code == 0 and st.session_state.get("auto_literature", True):
        try:
            query = literature_query_for_intent(plan_data.get("intent", ""))
            literature = run_literature_search(
                query, related_intent=plan_data.get("intent")
            )
            count = len(literature.get("papers") or [])
            st.session_state["messages"].append({
                "role": "assistant",
                "content": (
                    f"I also found {count} potentially relevant scholarly records. "
                    "I’ve listed the source, publication status and method notes below."
                ),
            })
        except Exception as exc:
            st.session_state["messages"].append({
                "role": "assistant",
                "content": f"The analysis completed, but the optional literature lookup failed: {exc}",
            })


def show_plan(plan_data: dict[str, Any]) -> None:
    st.markdown(
        f"""
<div class="plan-card">
  <div class="eyebrow">PROPOSED RESEARCH PLAN</div>
  <div class="plan-title">{plan_data.get('title', 'Research task')}</div>
  <div class="plan-summary">{plan_data.get('summary', '')}</div>
</div>
""",
        unsafe_allow_html=True,
    )
    warnings = plan_data.get("warnings") or []
    if warnings:
        with st.expander("Scientific notes and limitations", expanded=True):
            for warning in warnings:
                st.warning(warning)
    params = plan_data.get("params") or {}
    intent = plan_data.get("intent")
    release = params.get("release")
    st.caption(
        f"Workflow: {PLAN_LABELS.get(intent, intent)} · "
        f"Release: {release.upper() if release else 'local / fixed example configuration'}"
    )


st.set_page_config(
    page_title="NISP Research Assistant",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)
init_state()
st.markdown(
    """
<style>
.block-container {max-width: 1180px; padding-top: 1.4rem; padding-bottom: 4rem;}
[data-testid="stChatMessage"] {border: 1px solid rgba(128,128,128,.16); border-radius: 14px; padding: 1rem 1.1rem;}
.plan-card {border: 1px solid rgba(128,128,128,.32); border-radius: 14px; padding: 1rem 1.2rem; margin: .4rem 0 1rem 0;}
.eyebrow {font-size: .72rem; letter-spacing: .12em; opacity: .68; font-weight: 700; margin-bottom: .35rem;}
.plan-title {font-size: 1.15rem; font-weight: 700; margin-bottom: .35rem;}
.plan-summary {font-size: .98rem; line-height: 1.55;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.15);}
</style>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🔭 NISP Research Desk")
    st.caption("Your local Euclid/NISP research workspace")
    release = st.radio("Default Euclid release", ["Q1", "DR1"], horizontal=True, index=0)
    st.session_state["last_release"] = release.lower()
    auto_literature = st.checkbox(
        "Suggest papers after analyses", value=st.session_state.get("auto_literature", True),
        help="After a successful run, search academic metadata and show a short reading list.",
    )
    st.session_state["auto_literature"] = auto_literature
    st.divider()
    st.markdown("### Attach spectra")
    uploads = st.file_uploader(
        "FITS files (optional)",
        type=["fits", "fit", "fts", "gz"],
        accept_multiple_files=True,
        help="Attach local Euclid spectra here, then ask me to analyse the attached files.",
    )
    st.session_state["uploaded_spectra"] = uploads or []
    if uploads:
        st.caption(f"{len(uploads)} FITS file(s) attached.")
        for item in uploads:
            st.write(f"• {item.name}")
    st.divider()
    st.markdown("### Workspace context")
    for label, key in [
        ("Last S/N survey", "last_snr_dir"),
        ("Clustering sample", "last_clustering_dir"),
        ("Example 06 cache", "last_example06_dir"),
    ]:
        value = st.session_state.get(key)
        st.caption(label)
        st.code(Path(value).name if value else "Not created in this session", language="text")
    if st.session_state.get("last_run_dir"):
        if st.button("Show latest results", use_container_width=True):
            st.session_state["show_latest_results"] = True
    st.divider()
    st.caption("The assistant plans and launches existing repository scripts. It does not duplicate their scientific calculations.")

st.title("Research assistant")
st.caption("Describe the scientific question. You do not need to know which script to run.")

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

pending = st.session_state.get("pending_plan")
if pending:
    if pending.get("question"):
        st.info(pending.get("summary", ""))
        st.markdown(f"**{pending['question']}**")
    elif pending.get("intent") != "help":
        show_plan(pending)
        left, right = st.columns([1, 5])
        with left:
            if st.button("Run this analysis", type="primary", use_container_width=True, key="run_pending_plan"):
                try:
                    execute_plan(pending)
                except Exception as exc:
                    st.session_state["messages"].append({"role": "assistant", "content": f"I couldn't prepare the run: {exc}"})
                    st.session_state["pending_plan"] = None
                st.rerun()
        with right:
            st.caption("Nothing runs until you approve it. You can also reply “yeah, run it” in the chat.")

prompt = st.chat_input("What would you like to investigate?")
if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    pending = st.session_state.get("pending_plan")
    if pending and not pending.get("question") and pending.get("intent") != "help" and is_confirmation(prompt):
        try:
            execute_plan(pending)
        except Exception as exc:
            st.session_state["messages"].append({"role": "assistant", "content": f"I couldn't prepare the run: {exc}"})
            st.session_state["pending_plan"] = None
    else:
        try:
            plan = plan_request(
                prompt,
                default_release=release.lower(),
                has_uploaded_fits=bool(uploads),
                previous_plan=pending,
                last_snr_dir=st.session_state.get("last_snr_dir"),
                last_clustering_dir=st.session_state.get("last_clustering_dir"),
                last_example06_dir=st.session_state.get("last_example06_dir"),
                last_analysis_intent=st.session_state.get("last_analysis_intent"),
            )
            plan_data = asdict(plan)
            if plan.intent == "literature_search":
                try:
                    result = run_literature_search(
                        plan.params.get("query", prompt),
                        related_intent=plan.params.get("related_intent"),
                    )
                    count = len(result.get("papers") or [])
                    st.session_state["pending_plan"] = None
                    response = (
                        f"I found {count} potentially relevant records. "
                        "Have you considered these papers? The list includes source links, "
                        "publication status and a method note from each indexed abstract."
                    )
                except Exception as exc:
                    st.session_state["pending_plan"] = None
                    response = f"I couldn't complete the literature search: {exc}"
                st.session_state["messages"].append({"role": "assistant", "content": response})
                st.rerun()
            st.session_state["pending_plan"] = plan_data
            if plan.question:
                response = f"{plan.summary}\n\n{plan.question}"
            elif plan.intent == "help":
                response = plan.summary + "\n\n" + (plan.question or "")
            else:
                response = "Here's what I understood. Please check the plan below; nothing has run yet."
            st.session_state["messages"].append({"role": "assistant", "content": response})
        except Exception as exc:
            st.session_state["messages"].append({"role": "assistant", "content": f"I couldn't interpret that request safely: {exc}\n\nPlease rephrase the scientific goal or provide the missing OBJ_ID/coordinates."})
    st.rerun()

if st.session_state.get("show_latest_results") and st.session_state.get("last_run_dir"):
    st.divider()
    st.markdown("## Latest analysis")
    if st.session_state.get("last_return_code") == 0:
        st.success("The last repository pipeline completed successfully.")
    else:
        st.error("The last repository pipeline did not complete successfully.")
    with st.expander("Pipeline console log", expanded=st.session_state.get("last_return_code") != 0):
        st.code(st.session_state.get("last_log", ""), language="text")
    render_output(Path(st.session_state["last_run_dir"]))
    render_literature_results(st.session_state.get("literature_results"))

elif st.session_state.get("literature_results"):
    st.divider()
    render_literature_results(st.session_state.get("literature_results"))
