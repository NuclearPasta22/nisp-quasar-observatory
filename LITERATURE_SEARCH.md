# Scientific literature search in the local assistant

## What happens when you ask

Examples:

- \`Have you got papers on denoising Euclid VIS images?\`
- \`Find Nature and MNRAS papers about quasar clustering and bias.\`
- \`Have you considered relevant articles for this analysis?\`
- \`Find Leiden Observatory papers on strong gravitational lensing.\`

The chat assistant searches academic metadata and shows a short list headed **“Have you considered these papers?”**. For each match it displays:
- title and available author list;
- publication date/year and journal/source venue when indexed;
- DOI and/or arXiv identifier with a stable link;
- provider provenance;
- publication-status wording;
- an abstract-derived method note;
- a short topical-overlap explanation;
- Leiden affiliation when OpenAlex authorship metadata includes a Leiden institution.

The literature search is a separate action. It never launches or changes a scientific pipeline.

## Providers and what each contributes

| Provider | API used | Value | Limits |
|---|---|---|---|
| arXiv | Atom API | Preprint title, authors, abstract, category, submission/update dates, DOI and journal reference where available | An arXiv record is not peer review. A journal reference is a clue; open the version of record before describing it as peer reviewed |
| OpenAlex | Works API | Journal/source, DOI, publication date, abstract index, citation count, open-access location and institution affiliations | Coverage and affiliation metadata vary; no guarantee that every Leiden co-author is indexed |
| Crossref | Works REST API | DOI, title, authors, journal/publisher container and publication-date metadata, including Nature and RAS/MNRAS records where deposited | Publisher metadata is bibliographic evidence, not an independent review of the paper's method |
| NASA ADS | Search API, optional | Astronomy-focused bibliographic records, abstracts, identifiers and citation counts | Requires an ADS API token; not needed for the default search |

Nature, Monthly Notices of the Royal Astronomical Society and other RAS/publisher venues are found through Crossref/OpenAlex/ADS metadata. Leiden Observatory work is detected through indexed institutional affiliations and query terms. This first implementation does **not** scrape every Nature, RAS or Leiden web page, and it cannot guarantee exhaustive coverage of their publication lists.

## Configuration

No API key is needed for arXiv, OpenAlex or Crossref in the basic workflow. Optional environment variables:

- \`ADS_API_TOKEN\`: NASA ADS bearer token. When present, ADS results are added.
- \`OPENALEX_MAILTO\`: contact email for the OpenAlex polite pool.
- \`CROSSREF_MAILTO\`: contact email for Crossref's polite pool.

Set environment variables before launching Streamlit. Do not commit credentials to Git or put them in the SQLite database.

## Cache, deduplication and ranking

- Results are cached for seven days in \`assistant_runs/literature_cache.sqlite3\`.
- Records are deduplicated by DOI first, arXiv identifier second, and normalized title/year as a fallback.
- The ranker weights title overlap most strongly, then abstract overlap, recency and a small citation-count bonus. Explicit Nature/MNRAS/RAS venue preferences and Leiden affiliation preferences add a ranking bonus; they are not strict provider-side filters, so inspect the displayed venue/affiliation before treating a result as satisfying the request.
- The exact abstract returned by the provider is retained in the local cache; the displayed method note is a short excerpt chosen from the abstract.
- The local run can save the displayed result set as \`literature_suggestions.json\` next to the analysis output.

The method note is **not a full-paper review**. It is an index-level clue to a method used or claimed in the abstract. Open and inspect the source before adopting a method. The chat preserves provider name, metadata, DOI/arXiv ID and the link so that the recommendation can be audited.

## Publication-status language

- **arXiv preprint record:** arXiv moderation is not peer review.
- **arXiv record reports journal reference:** the arXiv metadata contains a journal reference; open the publisher record to verify the version of record.
- **Journal bibliographic record:** Crossref/ADS metadata indicates a journal venue, but metadata alone does not establish peer-review status.
- **Indexed journal/source record:** OpenAlex reports a journal/source. Confirm the publisher page for final publication status.

The assistant deliberately avoids declaring a paper peer-reviewed solely because it appears in an index or because an arXiv record has a journal reference.

## Source and method traceability

A recommended paper is mapped to the current analysis through the query topic and abstract keywords. The user-facing card shows which method note was extracted and why the paper matched. It does not claim that the source's method is directly transferable to Euclid VIS or to the current Q1/DR1 catalogues. The corresponding experiment/assumption must be validated against the repository's own data.

## API documentation

- [arXiv API User Manual](https://info.arxiv.org/help/api/user-manual.html)
- [OpenAlex API documentation](https://docs.openalex.org/)
- [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
- [NASA ADS API documentation](https://ui.adsabs.harvard.edu/help/api/)

