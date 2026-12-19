"""Natural-language request routing for the local NISP research assistant.

This module deliberately plans work; it does not perform any astronomy analysis.
A plan is translated into existing repository CLI commands by nisp_local_assistant.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


OBJ_ID_RE = re.compile(r"(?<!\d)-?\d{16,20}(?!\d)")
FLOAT_RE = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"


@dataclass
class ResearchPlan:
    intent: str
    title: str
    summary: str
    params: dict[str, Any] = field(default_factory=dict)
    question: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.question is None and self.intent != "help"


def extract_obj_ids(text: str) -> list[int]:
    """Extract unique Euclid-like 16–20 digit IDs from prose or pasted lists."""
    return list(dict.fromkeys(int(value) for value in OBJ_ID_RE.findall(text)))


def extract_adopted_redshift(text: str) -> float | None:
    """Only treat an explicitly supplied value as adopted; never infer one."""
    patterns = [
        rf"\bat\s+z\s*[:=]\s*{FLOAT_RE}",
        rf"\bz\s*[:=]\s*{FLOAT_RE}",
        rf"\badopt(?:ed)?\s+(?:the\s+)?redshift\s+(?:of\s+|=\s*|:\s*)?{FLOAT_RE}",
        rf"\bknown\s+redshift\s+(?:of\s+|=\s*|:\s*)?{FLOAT_RE}",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            value = float(match.group(1))
            if value >= 0:
                return value
    return None


def is_confirmation(text: str) -> bool:
    normal = re.sub(r"[^a-z0-9 ]", " ", text.lower()).strip()
    return bool(re.fullmatch(
        r"(?:yes|y|yeah|yep|sure|go ahead|do it|run it|execute|start|"
        r"run|looks good|that s right|proceed)(?:\s+(?:run it|please|go ahead))?",
        normal,
    ))


def _release(text: str, default_release: str) -> str:
    lower = text.lower()
    if re.search(r"\bq1\b|quick release", lower):
        return "q1"
    if re.search(r"\bdr\s*1\b|\bdr1\b|data release 1", lower):
        return "dr1"
    return default_release


def _requested_count(text: str, default: int = 70) -> int:
    patterns = [
        r"\b(?:sample|fetch|download|measure|analyse|analyze)\s+(?:about\s+)?(\d+)\s+(?:spectra|objects|sources|quasars)\b",
        r"\b(\d+)\s+(?:spectra|objects|sources|quasars)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return max(1, min(int(match.group(1)), 1000))
    return default


def _coordinates(text: str) -> tuple[float | None, float | None, float | None]:
    ra_match = re.search(rf"\bRA\s*(?:=|:)?\s*{FLOAT_RE}", text, re.IGNORECASE)
    dec_match = re.search(rf"\bDec(?:lination)?\s*(?:=|:)?\s*{FLOAT_RE}", text, re.IGNORECASE)
    radius_match = re.search(
        rf"\b(?:radius|within|r)\s*(?:=|:)?\s*{FLOAT_RE}\s*(?:arcmin|arcminutes|')?",
        text, re.IGNORECASE,
    )
    ra = float(ra_match.group(1)) if ra_match else None
    dec = float(dec_match.group(1)) if dec_match else None
    radius = float(radius_match.group(1)) if radius_match else None
    return ra, dec, radius


def _has(text: str, *terms: str) -> bool:
    return any(term in text for term in terms)


def plan_request(
    request: str,
    *,
    default_release: str = "q1",
    has_uploaded_fits: bool = False,
    previous_plan: ResearchPlan | dict[str, Any] | None = None,
    last_snr_dir: str | None = None,
    last_clustering_dir: str | None = None,
    last_example06_dir: str | None = None,
    last_analysis_intent: str | None = None,
) -> ResearchPlan:
    """Turn a short research request into an explainable, reviewable task plan."""
    raw = request.strip()
    text = raw.lower()
    ids = extract_obj_ids(raw)
    adopted_z = extract_adopted_redshift(raw)
    release = _release(raw, default_release)

    previous: dict[str, Any] | None
    if isinstance(previous_plan, ResearchPlan):
        previous = {"intent": previous_plan.intent, "params": previous_plan.params}
    else:
        previous = previous_plan

    # Literature discovery is a separate action from running science code.
    # "for this analysis" inherits the currently active/completed workflow.
    literature_request = _has(
        text, "paper", "papers", "article", "articles", "literature",
        "arxiv", "references", "journal studies", "research publications",
        "have you considered", "related studies",
    )
    if literature_request:
        related_intent = None
        if previous:
            related_intent = previous.get("intent")
        related_intent = related_intent or last_analysis_intent
        topic_markers = ("for this", "for this analysis", "for these results",
                         "related to this", "on this topic", "relevant to the research")
        if related_intent and _has(text, *topic_markers):
            query = f"Euclid astronomy cosmology methods relevant to {related_intent.replace('_', ' ')}"
        else:
            query = raw
        return ResearchPlan(
            "literature_search",
            "Find relevant scientific literature",
            "I will search arXiv, OpenAlex and Crossref, deduplicate matching records, and show bibliographic details, the abstract's method note, and why each result may be useful. NASA ADS is added when ADS_API_TOKEN is configured.",
            {"query": query, "related_intent": related_intent, "max_results": 7},
            warnings=[
                "An arXiv record is a preprint unless a journal reference/version of record is separately established.",
                "Method notes are taken from indexed abstracts, not a full-text critical review. Check each linked paper before transferring its method."
            ],
        )

    # Short follow-ups inherit the active target/task instead of requiring
    # the user to repeat an OBJ_ID or task description.
    if previous and isinstance(previous.get("params"), dict):
        old_intent = previous.get("intent")
        old_params = dict(previous["params"])
        if ids and old_intent in {"single_object", "batch_verify", "lens_pairs"}:
            old_params["obj_ids"] = ids
            return _complete_plan(old_intent, old_params, release)
        if old_intent == "single_object":
            changed = False
            if adopted_z is not None:
                old_params["adopted_redshift"] = adopted_z
                changed = True
            if _has(text, "vis cutout", "image cutout", "image of", "show the image"):
                old_params["vis_cutout"] = True
                changed = True
            if _has(text, "foreground absorber", "absorber screen", "lens screen", "lens screening"):
                old_params["lens_screen"] = True
                changed = True
            if _has(text, "independent line scan", "line scan", "auto-z"):
                old_params["auto_z"] = True
                changed = True
            if _has(text, "black hole mass", "black-hole mass", "bh mass", "estimate the mass",
                    "luminosity", "bolometric"):
                old_params["requested_mass"] = True
                changed = True
            if changed:
                return _complete_plan(old_intent, old_params, release)
        if old_intent == "sky_cone":
            ra, dec, radius = _coordinates(raw)
            old_params.setdefault("ra", None)
            old_params.setdefault("dec", None)
            old_params.setdefault("radius_arcmin", 2.0)
            if ra is not None:
                old_params["ra"] = ra
            if dec is not None:
                old_params["dec"] = dec
            if radius is not None:
                old_params["radius_arcmin"] = radius
            if old_params.get("ra") is None or old_params.get("dec") is None:
                bare = re.fullmatch(FLOAT_RE, raw)
                if bare:
                    value = float(bare.group(1))
                    if old_params.get("ra") is None:
                        old_params["ra"] = value
                    elif old_params.get("dec") is None:
                        old_params["dec"] = value
            return _complete_plan(old_intent, old_params, release)
        if old_intent in {"faint_tail", "bright_faint"} and _has(text, "run survey", "snr survey", "s/n survey", "sensitivity survey"):
            return _complete_plan("snr_survey", {
                "release": release,
                "sample_n": _requested_count(raw),
            }, release, ["I'll run the population survey first; ask me to inspect the faint tail afterwards."])
        if old_intent in {"faint_tail", "bright_faint"} and not old_params.get("run_dir"):
            old_params["run_dir"] = raw.strip().strip('"').strip("'")
            return _complete_plan(old_intent, old_params, release)
        if old_intent == "batch_verify" and _has(text, "pair", "lens", "lensed"):
            return _complete_plan("lens_pairs", old_params, release)
        if old_intent == "batch_verify" and _has(text, "verify", "classification", "classify"):
            return _complete_plan("batch_verify", old_params, release)
        if old_intent == "lens_pairs" and _has(text, "pair", "lens"):
            return _complete_plan("lens_pairs", old_params, release)
    # More specific, catalogue-level analyses must be considered before the
    # generic single-spectrum request.
    if _has(text, "cmb lens", "cmb-lens", "cmb-lensing", "kappa", "qκ", "cross-correlation with planck",
            "cross correlation with planck", "dark matter cross", "dark-matter cross", "example 05"):
        params = {"release": release, "run_dir": last_clustering_dir}
        warnings = []
        if not last_clustering_dir:
            warnings.append("No earlier clustering run is known to this session. The assistant will build the Example 04 clustering sample first, then run this cross-correlation.")
            params["chain_clustering"] = True
        return _complete_plan("dark_matter_crosscorr", params, release, warnings)

    if _has(text, "example 07", "lens snr", "lens s/n", "lensing sensitivity", "sensitivity of lens",
            "lens population survey"):
        return _complete_plan("lens_snr_survey", {
            "release": release, "run_dir": last_example06_dir, "offline": _has(text, "offline"),
            "chain_example06": not bool(last_example06_dir),
        }, release, ["Example 07 uses the Example 06 search catalogues. If this session has no Example 06 cache, that search will be run first."])

    if _has(text, "example 06", "globular cluster", "extragalactic cluster", "blind lens search",
            "blind lens", "arc search", "cluster lens search"):
        return _complete_plan("extragalactic_clusters", {
            "release": release, "offline": _has(text, "offline")
        }, release)

    if _has(text, "faint tail", "faintest spectra", "lowest snr", "lowest s/n", "low-snr tail"):
        if not last_snr_dir:
            return ResearchPlan(
                "faint_tail", "Inspect the faint spectral tail",
                "This post-processing figure needs the output and cached spectra from an earlier NISP S/N survey.",
                {"release": release}, "Run the population S/N survey first, or tell me the folder containing its output.",
            )
        return _complete_plan("faint_tail", {"run_dir": last_snr_dir}, release)

    if _has(text, "bright versus faint", "bright vs faint", "bright/faint", "bright and faint",
            "brightest and faintest"):
        return _complete_plan("bright_faint", {
            "run_dir": last_snr_dir, "release": release,
        }, release, ["This comparison queries the Q1 MER catalogue and re-measures the selected spectra; it is a population analysis, not a single-object measurement."])

    if _has(text, "quasar cosmology", "quasar demographics", "quasar demography",
            "quasar number density", "quasar abundance", "redshift distribution",
            "lookback time", "cosmic history of quasars"):
        return _complete_plan("quasar_cosmology", {"release": release}, release, [
            "The example counts the release's Q1 rank-1 SPE quasar candidates and uses its documented survey-area assumption. It is not a completeness-corrected luminosity function."
        ])

    if _has(text, "clustering", "two-point correlation", "two point correlation",
            "w(theta)", "w theta", "angular correlation", "quasar bias",
            "halo bias", "host halo mass", "halo masses of quasars",
            "example 04 clustering"):
        return _complete_plan("quasar_clustering", {"release": release}, release, [
            "This is the population-level Q1 clustering analysis. Its candidate selection and footprint assumptions are documented in the example."
        ])

    if (_has(text, "snr survey", "s/n survey", "sensitivity survey", "instrument limit",
             "instrument limits", "spectral sensitivity", "population snr",
             "population s/n", "how deep can nisp", "nisp depth")
            or ("sensitivity" in text and _has(text, "nisp", "spectra", "sample", "population"))):
        count = _requested_count(raw)
        return _complete_plan("snr_survey", {
            "release": release, "sample_n": count,
        }, release, [f"The workbench will query the candidate population and fetch/re-measure a stratified sample of {count} spectra."])

    ra, dec, radius = _coordinates(raw)
    pair_request = _has(text, "lensed pair", "lensed quasar pair", "close lensed",
                        "lens pair", "close pair", "multiple images",
                        "strongly lensed quasar", "strongly lensed quasars")
    cone_request = _has(text, "cone", "sky region", "patch of sky", "around ra",
                        "sources near", "objects near", "search around", "within")
    if cone_request and (ra is not None or dec is not None):
        missing = []
        if ra is None:
            missing.append("RA")
        if dec is None:
            missing.append("Dec")
        if missing:
            return ResearchPlan("sky_cone", "Search a region of sky",
                               "I can query Euclid sources with published spectra in a sky cone.",
                               {"release": release, "ra": ra, "dec": dec, "radius_arcmin": radius or 2.0,
                                "pair_search": pair_request},
                               "What are the " + " and ".join(missing) + " coordinates in degrees?")
        radius = radius or 2.0
        warnings = []
        if radius == 2.0 and not re.search(r"\b(?:radius|within|r)\s*(?:=|:)?\s*" + FLOAT_RE, raw, re.IGNORECASE):
            warnings.append("No radius was supplied; using a 2 arcmin cone.")
        if pair_request:
            warnings.append("The close-pair search runs on spectra retrieved inside the cone; pairs outside that retrieval are not tested.")
        return _complete_plan("sky_cone", {
            "release": release, "ra": ra, "dec": dec, "radius_arcmin": radius,
            "fetch_max": 100, "pair_search": pair_request,
        }, release, warnings)

    if pair_request:
        return _complete_plan("lens_pairs", {
            "obj_ids": ids, "release": release,
        }, release, ["The workbench tests angular separation, redshift consistency and spectral similarity. A candidate pair still requires imaging/physical validation."])

    if _has(text, "batch verify", "batch verification", "verify these", "verify the list",
            "recovery rate", "known quasars", "classify all", "all these objects"):
        return _complete_plan("batch_verify", {"obj_ids": ids, "release": release}, release)

    if has_uploaded_fits and (_has(text, "uploaded", "attached", "local fits", "this spectrum",
                                    "these spectra", "analyse the file", "analyze the file")
                              or not ids):
        params = {
            "obj_ids": ids,
            "adopted_redshift": adopted_z,
            "match_templates": True,
            "auto_z": _has(text, "line scan", "independent redshift scan", "auto-z"),
            "lens_screen": _has(text, "absorber", "foreground", "lens screening"),
            "vis_cutout": _has(text, "cutout", "image of", "vis image"),
            "art": _has(text, "illustration", "render the quasar", "artistic render"),
            "requested_mass": _has(text, "black hole mass", "black-hole mass", "bh mass"),
        }
        return _complete_plan("local_fits", params, release)

    object_request = (
        bool(ids)
        or _has(text, "spectrum", "spectra", "quasar", "black hole", "black-hole",
                "luminosity", "emission line", "emission-line", "classify this", "inspect this object",
                "analyse obj", "analyze obj", "fetch obj", "get the spectrum")
    )
    if object_request:
        params = {
            "obj_ids": ids,
            "release": release,
            "adopted_redshift": adopted_z,
            "match_templates": True,
            "auto_z": _has(text, "auto-z", "line scan", "independent line", "emission-line scan"),
            "lens_screen": _has(text, "absorber", "foreground", "lens screen", "lens screening"),
            "vis_cutout": _has(text, "cutout", "image of", "vis image"),
            "art": _has(text, "illustration", "render the quasar", "artistic render"),
            "requested_mass": _has(text, "black hole mass", "black-hole mass", "bh mass", "estimate the mass"),
        }
        return _complete_plan("single_object", params, release)

    return ResearchPlan(
        "help",
        "Let's shape the research task",
        "I can route requests to the analyses already implemented in this repository. I do not guess which scientific calculation you intended.",
        {},
        "Tell me the scientific goal, or try: “analyse OBJ_ID 2689353840663761572”, “measure NISP sensitivity for 70 spectra”, or “compare quasar clustering with Planck CMB lensing”.",
    )


def _complete_plan(
    intent: str,
    params: dict[str, Any],
    release: str,
    warnings: list[str] | None = None,
) -> ResearchPlan:
    """Attach human-readable summaries and one useful clarifying question."""
    warnings = list(warnings or [])
    params = dict(params)
    params.setdefault("release", release)
    fixed_release = {
        "quasar_clustering": "q1",
        "quasar_cosmology": "q1",
        "dark_matter_crosscorr": "q1",
        "extragalactic_clusters": "dr1",
        "lens_snr_survey": "dr1",
    }
    if intent in fixed_release:
        actual_release = fixed_release[intent]
        if release != actual_release:
            warnings.append(
                f"This repository example is configured for Euclid {actual_release.upper()}; "
                f"the sidebar release setting ({release.upper()}) does not change that script's catalogue."
            )
        params["release"] = actual_release

    if intent == "single_object":
        ids = params.get("obj_ids") or []
        if not ids:
            return ResearchPlan(intent, "Analyse one Euclid/NISP source",
                               "I will retrieve the public spectrum and run the existing object-level workbench.",
                               params, "Which Euclid OBJ_ID should I retrieve? If you do not have it, give me RA, Dec and a search radius instead.")
        if len(ids) > 1:
            return ResearchPlan("batch_verify", "Analyse a list of Euclid sources",
                               f"I found {len(ids)} OBJ_IDs. I can verify them against the workbench's quasar templates.",
                               {**params, "obj_ids": ids}, "Do you want quasar verification or a search for close/lensed pairs?")
        z = params.get("adopted_redshift")
        if params.get("requested_mass") and z is None:
            warnings.append("A candidate redshift from template matching is not an adopted redshift. This run will report the candidate; redshift-dependent luminosity and black-hole mass estimates will wait until you explicitly provide an adopted spectroscopic redshift.")
        summary = f"Fetch OBJ_ID {ids[0]} from Euclid {release.upper()} and run quasar/star template matching"
        if params.get("auto_z"):
            summary += " plus the independent emission-line scan"
        if z is not None:
            summary += f"; use your supplied adopted redshift z={z:g} for luminosity and derived-property calculations"
        else:
            summary += "; do not assume an adopted redshift"
        if params.get("lens_screen"):
            summary += "; screen foreground absorbers"
        if params.get("vis_cutout"):
            summary += "; retrieve an image cutout"
        if params.get("art"):
            summary += "; render the illustrative quasar view"
        return ResearchPlan(intent, "Analyse Euclid OBJ_ID " + str(ids[0]), summary + ".", params, warnings=warnings)

    if intent in {"batch_verify", "lens_pairs"}:
        ids = params.get("obj_ids") or []
        title = "Verify known quasars" if intent == "batch_verify" else "Search for candidate lensed-quasar pairs"
        if not ids:
            question = "Paste the Euclid OBJ_ID list (one per line is easiest)."
            return ResearchPlan(intent, title, "I will retrieve the listed spectra and use the repository's existing batch analysis.", params, question, warnings)
        mode = "template-match the listed objects and report quasar recovery" if intent == "batch_verify" else "template-match the list and compare close pairs by separation, redshift and spectral similarity"
        return ResearchPlan(intent, title, f"I found {len(ids)} unique OBJ_IDs. I will {mode}.", params, warnings=warnings)

    if intent == "sky_cone":
        if params.get("ra") is None or params.get("dec") is None:
            missing = "RA" if params.get("ra") is None else "Dec"
            return ResearchPlan(intent, "Search Euclid spectra in a sky cone",
                                "I can query the archive for sources with published spectra.",
                                params, f"What is the {missing} coordinate in degrees?", warnings)
        return ResearchPlan(intent, "Search Euclid spectra in a sky cone",
                            f"Query Euclid {release.upper()} around RA={params['ra']:.6f}°, Dec={params['dec']:.6f}°, radius={params['radius_arcmin']:.3g} arcmin; fetch up to {params.get('fetch_max', 100)} spectra.",
                            params, warnings=warnings)

    if intent == "snr_survey":
        return ResearchPlan(intent, "Measure the NISP population sensitivity",
                            f"Run the repository S/N survey on a stratified sample of {params['sample_n']} real spectra from Euclid {release.upper()}.",
                            params, warnings=warnings)

    titles = {
        "quasar_clustering": "Measure Q1 quasar clustering",
        "quasar_cosmology": "Build the quasar cosmology diagnostics",
        "dark_matter_crosscorr": "Cross-correlate quasars with galaxies and CMB lensing",
        "extragalactic_clusters": "Run the extragalactic-cluster and blind-lens analysis",
        "lens_snr_survey": "Run the lens sensitivity survey",
        "faint_tail": "Inspect the faint spectral tail",
        "bright_faint": "Compare the bright and faint quasar samples",
        "local_fits": "Analyse locally uploaded FITS spectra",
    }
    summaries = {
        "quasar_clustering": "Run Example 04's Q1 catalogue clustering analysis, including w(theta), Limber inversion, quasar bias and inferred host-halo mass.",
        "quasar_cosmology": "Run the existing quasar-count, comoving-density and lookback-time analysis using Planck18.",
        "dark_matter_crosscorr": "Run the three-way quasar autocorrelation, quasar–galaxy cross-correlation and quasar–Planck CMB-lensing comparison.",
        "extragalactic_clusters": "Run the existing DR1 cluster, globular-cluster and blind strong-lens search example.",
        "lens_snr_survey": "Run the lens S/N and sensitivity analysis; reuse the Example 06 search cache where available.",
        "faint_tail": "Build the low-S/N spectrum inspection figure from a completed NISP S/N survey.",
        "bright_faint": "Build the bright/faint comparison from the existing repository analysis.",
        "local_fits": "Run quasar/star template matching and diagnostics on the uploaded FITS files.",
    }
    params.setdefault("release", release)
    question = None
    if intent in {"faint_tail", "bright_faint"} and not params.get("run_dir"):
        question = "Which folder contains the previous S/N survey output?"
    if intent == "dark_matter_crosscorr" and not params.get("run_dir") and not params.get("chain_clustering"):
        question = "I need the Example 04 clustering output folder. Where did you save quasar_clustering_sample.csv?"
    if intent == "lens_snr_survey" and params.get("chain_example06") is None:
        params["chain_example06"] = not bool(params.get("run_dir"))
    if intent == "local_fits" and not params.get("uploaded_files"):
        question = "Please attach the FITS spectrum(s) in the sidebar, then send the request again."
    return ResearchPlan(intent, titles.get(intent, intent), summaries.get(intent, "Run the selected repository analysis."), params, question, warnings)
