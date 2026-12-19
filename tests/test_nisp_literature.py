"""Offline tests for academic metadata parsing, ranking and provenance."""
import tempfile
import unittest
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

import nisp_literature as lit


ARXIV_XML = b"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns='http://www.w3.org/2005/Atom' xmlns:arxiv='http://arxiv.org/schemas/atom'>
  <entry>
    <id>https://arxiv.org/abs/2502.16807v2</id>
    <updated>2025-03-01T10:00:00Z</updated>
    <published>2025-02-20T10:00:00Z</published>
    <title>Astronomical image denoising with restoration processes</title>
    <summary>We train a self-supervised denoising model and restore anomalous pixels to original values.</summary>
    <author><name>Example Author</name></author>
    <link href='https://arxiv.org/abs/2502.16807' rel='alternate' type='text/html'/>
    <arxiv:primary_category term='astro-ph.IM'/>
  </entry>
</feed>
"""


class LiteratureTests(unittest.TestCase):
    def test_arxiv_query_uses_broad_or_search(self):
        with patch.object(lit, "_read_url", return_value=ARXIV_XML) as fetch:
            papers = lit._search_arxiv("Euclid VIS denoising background", 5)
        self.assertEqual(len(papers), 1)
        query = parse_qs(urlparse(fetch.call_args.args[0]).query)["search_query"][0]
        self.assertIn(" OR ", query)
        self.assertEqual(papers[0]["arxiv_id"], "2502.16807")
        self.assertIn("arXiv preprint record", papers[0]["publication_status"])
        self.assertIn("self-supervised", papers[0]["abstract"])

    def test_paper_with_journal_reference_does_not_claim_verified_review(self):
        paper = lit._paper(
            title="A paper", provider="arxiv",
            journal_ref="Nature Astronomy (2025)",
            arxiv_id="2502.16807",
        )
        self.assertIn("journal reference", paper["publication_status"])
        self.assertNotIn("peer reviewed", paper["publication_status"].lower())

    def test_deduplicate_arxiv_and_doi_records(self):
        a = lit._paper(title="Euclid VIS paper", provider="arxiv",
                       arxiv_id="2502.16807", doi="10.1234/EXAMPLE",
                       abstract="A method is described.")
        b = lit._paper(title="Euclid VIS paper", provider="crossref",
                       doi="https://doi.org/10.1234/example",
                       venue="Nature Astronomy", publication_date="2025-03-01")
        merged = lit._merge_records([a, b])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["doi"], "10.1234/example")
        self.assertEqual(merged[0]["arxiv_id"], "2502.16807")
        self.assertIn("crossref", merged[0]["providers"])

    def test_method_note_is_derived_from_abstract(self):
        note = lit._method_excerpt(
            "We present a new sample. We apply injection and recovery simulations "
            "to estimate selection completeness."
        )
        self.assertIn("injection and recovery", note)

    def test_literature_cache_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = lit._cache_db(tmp + "/papers.sqlite3")
            expected = [{"title": "test"}]
            lit._cache_put(path, "key", expected)
            self.assertEqual(lit._cache_get(path, "key"), expected)

    def test_intent_query_topics_include_cosmology_and_vis(self):
        self.assertIn("Landy", lit.literature_query_for_intent("quasar_clustering"))
        self.assertIn("point spread", lit.literature_query_for_intent("vis_denoising"))

    def test_publisher_names_are_preferences_not_topic_keywords(self):
        topic, preferences = lit._query_preferences(
            "Find Nature and MNRAS papers about Euclid VIS denoising"
        )
        self.assertIn("euclid", topic)
        self.assertIn("denoising", topic)
        self.assertNotIn("nature", topic)
        self.assertNotIn("mnras", topic)
        self.assertTrue(preferences["nature"])
        self.assertTrue(preferences["mnras_ras"])

    def test_leiden_affiliation_is_a_ranking_preference(self):
        topic, preferences = lit._query_preferences(
            "Find Leiden Observatory papers on strong gravitational lensing"
        )
        self.assertIn("gravitational", topic)
        self.assertTrue(preferences["leiden"])
        paper = {"venue": "MNRAS", "affiliations": ["Leiden University"]}
        self.assertTrue(lit._venue_preference_match(paper, preferences))

    def test_arxiv_and_journal_records_merge_provenance(self):
        preprint = lit._paper(
            title="Euclid VIS paper", provider="arxiv",
            arxiv_id="2502.16807", abstract="A method is described.",
        )
        journal = lit._paper(
            title="Euclid VIS paper", provider="crossref",
            doi="10.1234/example", venue="Nature Astronomy",
            publication_date="2025-03-01",
        )
        merged = lit._merge_records([preprint, journal])
        self.assertEqual(len(merged), 1)
        self.assertIn("separate journal bibliographic record", merged[0]["publication_status"])


if __name__ == "__main__":
    unittest.main()
