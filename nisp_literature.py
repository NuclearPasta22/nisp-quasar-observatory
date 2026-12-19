"""Small, auditable academic-literature search for the NISP research assistant.

Providers:
- arXiv Atom API (preprints and any journal reference reported by arXiv)
- OpenAlex Works API (cross-disciplinary scholarly metadata and affiliations)
- Crossref REST API (DOI / publisher metadata, including Nature and RAS venues)
- NASA ADS (optional, only when ADS_API_TOKEN is present)

No paper is fabricated or assigned a peer-review status from an arXiv identifier
alone. Provider records and the exact abstract/method excerpt are retained.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


USER_AGENT = "NISP-Research-Assistant/0.1 (local research literature search)"
CACHE_TTL_SECONDS = 7 * 24 * 3600
DEFAULT_LIMIT = 7
ARXIV_ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
STOP_WORDS = {
    "about", "after", "also", "and", "are", "for", "from", "have", "into",
    "its", "more", "our", "paper", "papers", "relevant", "research", "that",
    "the", "their", "these", "this", "through", "with", "using", "what",
    "which", "would", "could", "should", "how", "method", "methods",
    "find", "search", "show", "suggest", "article", "articles", "literature",
    "arxiv", "nature", "mnras", "ras", "leiden", "observatory", "university",
    "journal", "journals", "publication", "publications", "related",
    "considered", "consider", "have", "yet", "this", "analysis",
}


def _tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9][a-z0-9.+-]{1,}", (text or "").lower())
        if token not in STOP_WORDS and not token.isdigit()
    }


def _clean(text: str | None) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _year(date_value: str | None) -> int | None:
    if not date_value:
        return None
    match = re.search(r"\b(19|20)\d{2}\b", str(date_value))
    return int(match.group(0)) if match else None


def _normalise_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    doi = str(doi).strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.I)
    return doi.lower() or None


def _arxiv_id(url: str | None) -> str | None:
    if not url:
        return None
    match = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5})(?:v\d+)?", url)
    if match:
        return match.group(1)
    match = re.search(r"arxiv\.org/(?:abs|pdf)/([a-z-]+/\d{7})(?:v\d+)?", url)
    return match.group(1) if match else None


def _cache_db(cache_path: str | Path | None = None) -> Path:
    if cache_path is not None:
        path = Path(cache_path)
    else:
        path = Path("assistant_runs") / "literature_cache.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS literature_cache "
            "(cache_key TEXT PRIMARY KEY, fetched_at REAL NOT NULL, payload TEXT NOT NULL)"
        )
    return path


def _cache_get(path: Path, key: str) -> list[dict[str, Any]] | None:
    try:
        with sqlite3.connect(path) as con:
            row = con.execute(
                "SELECT fetched_at, payload FROM literature_cache WHERE cache_key=?",
                (key,),
            ).fetchone()
        if row and time.time() - float(row[0]) < CACHE_TTL_SECONDS:
            return json.loads(row[1])
    except (sqlite3.Error, ValueError, TypeError):
        return None
    return None


def _cache_put(path: Path, key: str, papers: list[dict[str, Any]]) -> None:
    try:
        with sqlite3.connect(path) as con:
            con.execute(
                "INSERT OR REPLACE INTO literature_cache(cache_key, fetched_at, payload) "
                "VALUES (?, ?, ?)",
                (key, time.time(), json.dumps(papers)),
            )
    except sqlite3.Error:
        # A cache write must never make a live literature query fail.
        pass


def _read_url(url: str, headers: dict[str, str] | None = None, timeout: int = 18) -> bytes:
    request_headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(url, headers=request_headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _paper(
    *,
    title: str,
    authors: list[str] | None = None,
    publication_date: str | None = None,
    venue: str | None = None,
    doi: str | None = None,
    arxiv_id: str | None = None,
    url: str | None = None,
    abstract: str | None = None,
    provider: str = "unknown",
    record_type: str | None = None,
    journal_ref: str | None = None,
    cited_by_count: int | None = None,
    affiliations: list[str] | None = None,
) -> dict[str, Any]:
    doi = _normalise_doi(doi)
    arxiv_id = _arxiv_id(arxiv_id) or arxiv_id or _arxiv_id(url)
    if doi:
        canonical_url = f"https://doi.org/{doi}"
    elif arxiv_id:
        canonical_url = f"https://arxiv.org/abs/{arxiv_id}"
    else:
        canonical_url = url
    venue = _clean(venue) or None
    journal_ref = _clean(journal_ref) or None
    if provider == "arxiv":
        status = (
            f"arXiv record reports journal reference: {journal_ref}; verify the version of record"
            if journal_ref else "arXiv preprint record; arXiv moderation is not peer review"
        )
    elif provider in {"crossref", "NASA ADS"} and venue:
        status = "Journal bibliographic record; metadata alone does not establish peer-review status"
    elif provider == "openalex" and venue:
        status = "Indexed journal/source record; verify the publisher version and review status"
    else:
        status = "Scholarly-index metadata record; publication status not established"
    abstract_text = _clean(abstract)
    return {
        "title": _clean(title),
        "authors": [a for a in (authors or []) if a],
        "publication_date": publication_date or None,
        "year": _year(publication_date),
        "venue": venue,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "url": canonical_url,
        "abstract": abstract_text,
        "provider": provider,
        "record_type": record_type,
        "journal_ref": journal_ref,
        "publication_status": status,
        "cited_by_count": cited_by_count,
        "affiliations": sorted(set(affiliations or [])),
    }


def _search_arxiv(query: str, limit: int) -> list[dict[str, Any]]:
    # Keep the archive query broad enough to find related work. Requiring every
    # word in a natural-language request (e.g. "Euclid NISP quasar luminosity
    # function completeness") is too restrictive for title/abstract indexing.
    # A small OR query maximises recall; the local ranker sorts the results.
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", query) if len(t) > 2]
    terms = [t for t in dict.fromkeys(terms) if t not in STOP_WORDS]
    terms = terms[:6]
    if not terms:
        return []
    search_query = " OR ".join(f"all:{term}" for term in terms)
    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": 0,
        "max_results": limit,
        "sortBy": "relevance",
        "sortOrder": "descending",
    })
    raw = _read_url("https://export.arxiv.org/api/query?" + params)
    root = ET.fromstring(raw)
    results = []
    for entry in root.findall(f"{ARXIV_ATOM}entry"):
        link = next((e.attrib.get("href") for e in entry.findall(f"{ARXIV_ATOM}link")
                     if e.attrib.get("rel") == "alternate"), None)
        authors = [
            _clean(a.findtext(f"{ARXIV_ATOM}name"))
            for a in entry.findall(f"{ARXIV_ATOM}author")
        ]
        categories = [
            c.attrib.get("term", "") for c in entry.findall(f"{ARXIV_NS}primary_category")
        ]
        journal_ref = entry.findtext(f"{ARXIV_NS}journal_ref")
        doi = entry.findtext(f"{ARXIV_NS}doi")
        paper = _paper(
            title=entry.findtext(f"{ARXIV_ATOM}title", ""),
            authors=authors,
            publication_date=entry.findtext(f"{ARXIV_ATOM}published"),
            venue=journal_ref,
            doi=doi,
            arxiv_id=_arxiv_id(link or entry.findtext(f"{ARXIV_ATOM}id")),
            url=link or entry.findtext(f"{ARXIV_ATOM}id"),
            abstract=entry.findtext(f"{ARXIV_ATOM}summary"),
            provider="arxiv",
            record_type="preprint",
            journal_ref=journal_ref,
        )
        paper["categories"] = categories
        paper["updated_date"] = entry.findtext(f"{ARXIV_ATOM}updated")
        results.append(paper)
    return results


def _search_openalex(query: str, limit: int) -> list[dict[str, Any]]:
    params = {
        "search": query,
        "per-page": str(limit),
        "select": (
            "id,doi,title,authorships,publication_date,publication_year,"
            "primary_location,locations,open_access,cited_by_count,type,ids,abstract_inverted_index"
        ),
    }
    mailto = os.getenv("OPENALEX_MAILTO")
    if mailto:
        params["mailto"] = mailto
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    payload = json.loads(_read_url(url, {"Accept": "application/json"}))
    results = []
    for item in payload.get("results", []):
        authors, affiliations = [], []
        for authorship in item.get("authorships") or []:
            author = (authorship.get("author") or {}).get("display_name")
            if author:
                authors.append(author)
            for institution in authorship.get("institutions") or []:
                name = institution.get("display_name")
                if name:
                    affiliations.append(name)
        location = item.get("primary_location") or {}
        source = location.get("source") or {}
        venue = source.get("display_name")
        url = location.get("landing_page_url") or item.get("doi") or item.get("id")
        inverted = item.get("abstract_inverted_index") or {}
        abstract = ""
        if inverted:
            words = {}
            for word, positions in inverted.items():
                for position in positions:
                    words[int(position)] = word
            abstract = " ".join(words[k] for k in sorted(words))
        paper = _paper(
            title=item.get("title") or "",
            authors=authors,
            publication_date=item.get("publication_date"),
            venue=venue,
            doi=item.get("doi"),
            arxiv_id=(item.get("ids") or {}).get("arxiv"),
            url=url,
            abstract=abstract,
            provider="openalex",
            record_type=item.get("type"),
            cited_by_count=item.get("cited_by_count"),
            affiliations=affiliations,
        )
        oa = item.get("open_access") or {}
        paper["open_access_url"] = oa.get("oa_url")
        paper["is_open_access"] = oa.get("is_oa")
        results.append(paper)
    return results


def _search_crossref(query: str, limit: int) -> list[dict[str, Any]]:
    params = {
        "query.bibliographic": query,
        "rows": str(limit),
        "select": "DOI,title,author,published,published-online,published-print,issued,created,container-title,type,URL,abstract",
    }
    mailto = os.getenv("CROSSREF_MAILTO")
    if mailto:
        params["mailto"] = mailto
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    payload = json.loads(_read_url(url, {"Accept": "application/json"}))
    results = []
    for item in (payload.get("message") or {}).get("items") or []:
        date_parts = (
            (item.get("published-online") or item.get("published-print") or
             item.get("issued") or {}).get("date-parts") or [[None]]
        )
        parts = date_parts[0]
        date_text = "-".join(str(v) for v in parts if v is not None)
        authors = [
            " ".join(filter(None, (a.get("given"), a.get("family"))))
            for a in item.get("author") or []
        ]
        venue_list = item.get("container-title") or []
        results.append(_paper(
            title=(item.get("title") or [""])[0],
            authors=authors,
            publication_date=date_text or None,
            venue=venue_list[0] if venue_list else None,
            doi=item.get("DOI"),
            url=item.get("URL"),
            abstract=item.get("abstract"),
            provider="crossref",
            record_type=item.get("type"),
        ))
    return results


def _search_ads(query: str, limit: int) -> list[dict[str, Any]]:
    token = os.getenv("ADS_API_TOKEN")
    if not token:
        return []
    params = urllib.parse.urlencode({
        "q": query,
        "rows": str(limit),
        "fl": "bibcode,title,author,pubdate,pub,doi,identifier,abstract,citation_count,doctype",
        "sort": "date desc",
    })
    url = "https://api.adsabs.harvard.edu/v1/search/query?" + params
    payload = json.loads(_read_url(url, {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }))
    results = []
    for item in (payload.get("response") or {}).get("docs") or []:
        identifiers = item.get("identifier") or []
        arxiv_id = next((v.split(":", 1)[-1] for v in identifiers if v.startswith("arXiv:")), None)
        dois = item.get("doi") or []
        results.append(_paper(
            title=(item.get("title") or [""])[0],
            authors=item.get("author") or [],
            publication_date=item.get("pubdate"),
            venue=item.get("pub"),
            doi=dois[0] if dois else None,
            arxiv_id=arxiv_id,
            url=f"https://ui.adsabs.harvard.edu/abs/{item.get('bibcode')}/abstract"
                if item.get("bibcode") else None,
            abstract=item.get("abstract"),
            provider="NASA ADS",
            record_type="ADS bibliographic record",
            cited_by_count=item.get("citation_count"),
        ))
    return results


def _method_excerpt(abstract: str) -> str:
    if not abstract:
        return "No abstract was returned by the provider; open the source record to inspect the method."
    sentences = re.split(r"(?<=[.!?])\s+", abstract)
    specific = re.compile(
        r"\b(injection|recovery|selection function|completeness|cross-correlation|"
        r"point spread function|PSF|denois|wavelet|jackknife|bootstrap|Landy|"
        r"likelihood|covariance|simulation|estimator|deconvolution|segmentation)\b",
        re.I,
    )
    generic = re.compile(
        r"\b(we (use|used|develop|present|apply|applied|measure|measured|estimate|estimated|"
        r"construct|train|fit|model)|method|pipeline|algorithm)\b",
        re.I,
    )
    selected = next((s for s in sentences if specific.search(s)), None)
    if selected is None:
        selected = next((s for s in sentences if generic.search(s)), sentences[0])
    selected = selected.strip()
    return selected[:360] + ("…" if len(selected) > 360 else "")


def _why_relevant(query: str, paper: dict[str, Any]) -> str:
    q = _tokens(query)
    text = _tokens(paper.get("title", "") + " " + paper.get("abstract", ""))
    overlap = sorted(q & text)
    if overlap:
        return "Topic overlap: " + ", ".join(overlap[:8]) + ". Inspect the linked abstract/full text to decide whether its data and assumptions transfer to this Euclid analysis."
    return "The paper was returned by the academic search provider for this query. Check the abstract and data scope before transferring its method."


def _query_preferences(query: str) -> tuple[str, dict[str, bool]]:
    """Remove request/venue words from topical search terms, retain preferences."""
    lower = query.lower()
    words = set(re.findall(r"[a-z]+", lower))
    preferences = {
        "nature": "nature" in words,
        "mnras_ras": bool({"mnras", "ras"} & words)
        or "monthly notices" in lower
        or "royal astronomical society" in lower,
        "leiden": "leiden" in words,
    }
    terms = [t for t in re.findall(r"[A-Za-z0-9.+-]+", lower)
             if len(t) > 1 and t not in STOP_WORDS and not t.isdigit()]
    topic = " ".join(dict.fromkeys(terms)).strip()
    return topic or query, preferences


def _venue_preference_match(paper: dict[str, Any], preferences: dict[str, bool]) -> bool:
    venue_text = " ".join([
        str(paper.get("venue") or ""),
        str(paper.get("journal_ref") or ""),
    ]).lower()
    affiliations = " ".join(paper.get("affiliations") or []).lower()
    requested = []
    if preferences.get("nature"):
        requested.append("nature" in venue_text)
    if preferences.get("mnras_ras"):
        requested.append(any(t in venue_text for t in (
            "monthly notices", "mnras", "royal astronomical society",
        )))
    if preferences.get("leiden"):
        requested.append("leiden" in affiliations)
    return bool(requested) and any(requested)


def _score(query: str, paper: dict[str, Any]) -> float:
    query_tokens = _tokens(query)
    title_tokens = _tokens(paper.get("title", ""))
    abstract_tokens = _tokens(paper.get("abstract", ""))
    if not query_tokens:
        return 0.0
    title_overlap = len(query_tokens & title_tokens) / max(1, len(query_tokens))
    abstract_overlap = len(query_tokens & abstract_tokens) / max(1, len(query_tokens))
    year = paper.get("year")
    current_year = datetime.now(timezone.utc).year
    recency = max(0.0, min(1.0, ((year or current_year - 12) - (current_year - 12)) / 12.0))
    cites = paper.get("cited_by_count") or 0
    citation_boost = min(1.0, np_log1p(cites) / 8.0)
    return 0.62 * title_overlap + 0.28 * abstract_overlap + 0.07 * recency + 0.03 * citation_boost


def np_log1p(value: float) -> float:
    import math
    return math.log1p(max(0.0, float(value)))


def _merge_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    aliases: dict[tuple[str, str], str] = {}

    for record in records:
        doi = _normalise_doi(record.get("doi"))
        arxiv_id = _arxiv_id(record.get("arxiv_id")) or record.get("arxiv_id") or _arxiv_id(record.get("url"))
        title = re.sub(r"[^a-z0-9]+", " ", record.get("title", "").lower()).strip()
        candidates = []
        if doi:
            candidates.append(("doi", doi))
        if arxiv_id:
            candidates.append(("arxiv", str(arxiv_id)))
        if title:
            candidates.append(("title", title))

        key = next((aliases[candidate] for candidate in candidates if candidate in aliases), None)
        if key is None:
            if doi:
                key = "doi:" + doi
            elif arxiv_id:
                key = "arxiv:" + str(arxiv_id)
            else:
                key = "title:" + title + ":" + str(record.get("year"))

        if key not in unique:
            record["doi"], record["arxiv_id"] = doi, arxiv_id
            unique[key] = record
        else:
            target = unique[key]
            for field in ("venue", "journal_ref", "abstract", "url", "publication_date",
                          "record_type", "publication_status", "cited_by_count"):
                if not target.get(field) and record.get(field):
                    target[field] = record[field]
            target["authors"] = target.get("authors") or record.get("authors") or []
            target["affiliations"] = sorted(set(target.get("affiliations", [])) |
                                            set(record.get("affiliations", [])))
            providers = set(target.get("providers", [target.get("provider", "")]))
            providers.add(record.get("provider", ""))
            target["providers"] = sorted(v for v in providers if v)
            if not target.get("doi") and doi:
                target["doi"] = doi
            if not target.get("arxiv_id") and arxiv_id:
                target["arxiv_id"] = arxiv_id
            if record.get("provider") in {"crossref", "NASA ADS"} and record.get("venue"):
                if target.get("arxiv_id"):
                    target["publication_status"] = (
                        "arXiv preprint plus a separate journal bibliographic record; "
                        "open the DOI/publisher link to verify the version of record"
                    )
                else:
                    target["publication_status"] = (
                        "Journal bibliographic record from Crossref/ADS; metadata alone "
                        "does not establish peer-review status"
                    )

        # Every discovered identifier and exact normalized title now points
        # to the merged record, even when the first record had no DOI and a
        # later publisher record supplies one.
        for alias in candidates:
            aliases[alias] = key
        target = unique[key]
        if target.get("doi"):
            aliases[("doi", _normalise_doi(target["doi"]))] = key
            target["url"] = f"https://doi.org/{target['doi']}"
        elif target.get("arxiv_id"):
            aliases[("arxiv", str(target["arxiv_id"]))] = key
            target["url"] = f"https://arxiv.org/abs/{target['arxiv_id']}"

    return list(unique.values())

def literature_query_for_intent(intent: str, detail: str = "") -> str:
    topics = {
        "single_object": "Euclid NISP quasar spectroscopy redshift emission line black hole mass",
        "local_fits": "astronomical FITS spectroscopy quasar redshift spectral analysis",
        "batch_verify": "Euclid quasar classification spectroscopic redshift validation",
        "lens_pairs": "strongly lensed quasars close pairs spectroscopy lens identification",
        "sky_cone": "Euclid survey catalogue selection sky footprint completeness",
        "snr_survey": "Euclid NISP spectroscopic sensitivity signal to noise selection function",
        "quasar_clustering": "quasar angular clustering Landy Szalay estimator bias host halo mass",
        "quasar_cosmology": "quasar redshift distribution luminosity function completeness cosmic evolution",
        "dark_matter_crosscorr": "quasar galaxy cross correlation CMB lensing Planck large scale structure",
        "extragalactic_clusters": "Euclid strong gravitational lenses cluster lensing catalogue selection",
        "lens_snr_survey": "strong lens population Einstein radius lensing optical depth selection function",
        "faint_tail": "astronomical low signal to noise spectroscopy quasar spectra",
        "bright_faint": "quasar survey flux limit spectral signal to noise selection effects",
        "vis_denoising": "Euclid VIS image denoising background noise point spread function wavelet astronomical imaging",
    }
    base = topics.get(intent, "Euclid cosmology galaxy clustering gravitational lensing")
    return (base + " " + detail).strip() if detail else base


def search_literature(
    query: str,
    *,
    max_results: int = DEFAULT_LIMIT,
    cache_path: str | Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Search academic metadata sources, cache and rank auditable paper records."""
    query = _clean(query)
    if not query:
        return {"query": query, "papers": [], "provider_errors": ["Empty search query."]}
    topic_query, preferences = _query_preferences(query)
    limit = max(1, min(int(max_results), 15))
    providers = ["arxiv", "openalex", "crossref"]
    if os.getenv("ADS_API_TOKEN"):
        providers.append("NASA ADS")
    cache_key = hashlib.sha256(
        (query.lower() + "|" + str(limit) + "|" + "|".join(providers)).encode("utf-8")
    ).hexdigest()
    db_path = _cache_db(cache_path)
    if not force_refresh:
        cached = _cache_get(db_path, cache_key)
        if cached is not None:
            return {"query": query, "papers": cached, "provider_errors": [],
                    "from_cache": True, "providers": providers}

    records: list[dict[str, Any]] = []
    errors = []
    provider_calls = [
        ("arXiv", lambda: _search_arxiv(topic_query, limit)),
        ("OpenAlex", lambda: _search_openalex(topic_query, limit)),
        ("Crossref", lambda: _search_crossref(topic_query, limit)),
    ]
    if os.getenv("ADS_API_TOKEN"):
        provider_calls.append(("NASA ADS", lambda: _search_ads(topic_query, limit)))

    # Provider calls are independent. Execute concurrently so one slow index
    # does not make the entire local chat wait for every provider timeout.
    from concurrent.futures import ThreadPoolExecutor

    def safe_call(item):
        label, call = item
        try:
            return label, call(), None
        except Exception as exc:
            return label, [], f"{label}: {type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(max_workers=len(provider_calls)) as pool:
        provider_results = list(pool.map(safe_call, provider_calls))
    for label, papers_from_provider, error in provider_results:
        records.extend(papers_from_provider)
        if error:
            errors.append(error)

    papers = _merge_records(records)
    for paper in papers:
        venue_match = _venue_preference_match(paper, preferences)
        paper["requested_venue_match"] = venue_match
        paper["relevance_score"] = round(
            min(1.0, _score(topic_query, paper) + (0.12 if venue_match else 0.0)), 4
        )
        paper["method_excerpt"] = _method_excerpt(paper.get("abstract", ""))
        paper["why_relevant"] = _why_relevant(query, paper)
        paper["has_leiden_affiliation"] = any(
            "leiden" in affiliation.lower() for affiliation in paper.get("affiliations", [])
        )
        paper["citation_line"] = (
            f"{'; '.join(paper.get('authors', [])[:3])}"
            f"{' et al.' if len(paper.get('authors', [])) > 3 else ''} "
            f"({paper.get('year') or 'n.d.'}), {paper.get('title', '')}. "
            f"{paper.get('venue') or 'arXiv / scholarly record'}"
            + (f", DOI: {paper['doi']}" if paper.get("doi") else
               f", arXiv:{paper['arxiv_id']}" if paper.get("arxiv_id") else "")
        )
    papers.sort(key=lambda p: (p["relevance_score"], p.get("year") or 0), reverse=True)
    papers = papers[:limit]
    if not errors:
        _cache_put(db_path, cache_key, papers)
    return {
        "query": query,
        "search_terms": topic_query,
        "venue_preferences": preferences,
        "papers": papers,
        "provider_errors": errors,
        "from_cache": False,
        "providers": providers,
        "ads_enabled": "NASA ADS" in providers,
    }
