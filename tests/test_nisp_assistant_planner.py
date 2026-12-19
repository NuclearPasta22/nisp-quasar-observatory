"""Unit tests for natural-language research-task planning."""
import unittest

from nisp_assistant_planner import (
    ResearchPlan,
    extract_adopted_redshift,
    extract_obj_ids,
    is_confirmation,
    plan_request,
)


class PlannerTests(unittest.TestCase):
    def test_single_object_id_and_candidate_redshift_not_adopted(self):
        plan = plan_request(
            "Find the Euclid spectrum for OBJ_ID 2689353840663761572, classify it, estimate its redshift and check whether a black-hole mass measurement is supportable"
        )
        self.assertEqual(plan.intent, "single_object")
        self.assertTrue(plan.ready)
        self.assertEqual(plan.params["obj_ids"], [2689353840663761572])
        self.assertIsNone(plan.params["adopted_redshift"])
        self.assertTrue(any("not an adopted redshift" in warning for warning in plan.warnings))

    def test_explicit_redshift_is_adopted(self):
        self.assertEqual(extract_adopted_redshift("Use the adopted redshift z=2.31"), 2.31)
        plan = plan_request("Measure black hole mass for OBJ_ID 2689353840663761572 at z=2.31")
        self.assertEqual(plan.params["adopted_redshift"], 2.31)

    def test_id_followup_inherits_single_object_task(self):
        first = plan_request("Analyse one Euclid quasar and estimate its redshift")
        self.assertFalse(first.ready)
        second = plan_request("2689353840663761572", previous_plan=first)
        self.assertEqual(second.intent, "single_object")
        self.assertTrue(second.ready)
        self.assertEqual(second.params["obj_ids"], [2689353840663761572])

    def test_object_followup_adds_cutout_without_repeating_id(self):
        first = plan_request("Analyse OBJ_ID 2689353840663761572")
        second = plan_request(
            "Also retrieve a VIS cutout and run an independent line scan",
            previous_plan=first,
        )
        self.assertEqual(second.intent, "single_object")
        self.assertTrue(second.params["vis_cutout"])
        self.assertTrue(second.params["auto_z"])
        self.assertEqual(second.params["obj_ids"], [2689353840663761572])

    def test_sky_cone_followup_supplies_missing_coordinate(self):
        first = plan_request("Search the cone around RA=267.78")
        self.assertFalse(first.ready)
        second = plan_request("Dec=65.53", previous_plan=first)
        self.assertTrue(second.ready)
        self.assertEqual(second.params["ra"], 267.78)
        self.assertEqual(second.params["dec"], 65.53)

    def test_batch_verification(self):
        plan = plan_request(
            "Verify these known quasars: 2689353840663761572, 2664764876670636991"
        )
        self.assertEqual(plan.intent, "batch_verify")
        self.assertEqual(len(plan.params["obj_ids"]), 2)

    def test_lensed_pair_search(self):
        plan = plan_request(
            "Search these OBJ_IDs for close lensed quasar pairs: 2689353840663761572 2664764876670636991"
        )
        self.assertEqual(plan.intent, "lens_pairs")

    def test_population_snr_sample_size(self):
        plan = plan_request("Measure NISP sensitivity for 120 spectra in Q1")
        self.assertEqual(plan.intent, "snr_survey")
        self.assertEqual(plan.params["sample_n"], 120)
        self.assertEqual(plan.params["release"], "q1")

    def test_sky_cone(self):
        plan = plan_request("Search the cone at RA=267.78 Dec=65.53 within 3 arcmin in DR1")
        self.assertEqual(plan.intent, "sky_cone")
        self.assertEqual(plan.params["ra"], 267.78)
        self.assertEqual(plan.params["dec"], 65.53)
        self.assertEqual(plan.params["radius_arcmin"], 3.0)

    def test_clustering_vs_dark_matter_crosscorr(self):
        clustering = plan_request("Measure the quasar angular clustering and halo bias")
        self.assertEqual(clustering.intent, "quasar_clustering")
        cross = plan_request("Compare the quasar clustering with Planck CMB lensing")
        self.assertEqual(cross.intent, "dark_matter_crosscorr")
        self.assertTrue(cross.params["chain_clustering"])

    def test_extragalactic_cluster_and_lens_snr(self):
        clusters = plan_request("Run the blind globular cluster lens search")
        self.assertEqual(clusters.intent, "extragalactic_clusters")
        lens_snr = plan_request("Run the lens SNR survey")
        self.assertEqual(lens_snr.intent, "lens_snr_survey")

    def test_confirmation(self):
        self.assertTrue(is_confirmation("yeah, run it"))
        self.assertTrue(is_confirmation("go ahead"))
        self.assertFalse(is_confirmation("not yet"))

    def test_extract_unique_ids(self):
        self.assertEqual(
            extract_obj_ids("IDs 2689353840663761572 and 2689353840663761572"),
            [2689353840663761572],
        )

    def test_negative_euclid_ids_keep_their_sign(self):
        self.assertEqual(
            extract_obj_ids("Analyse OBJ_ID -651989843487383185"),
            [-651989843487383185],
        )

    def test_explicit_literature_request(self):
        plan = plan_request("Find arXiv and Nature papers about Euclid VIS denoising")
        self.assertEqual(plan.intent, "literature_search")
        self.assertIn("Euclid VIS denoising", plan.params["query"])

    def test_literature_followup_uses_last_analysis_context(self):
        plan = plan_request(
            "Have you considered relevant papers for this analysis?",
            last_analysis_intent="quasar_clustering",
        )
        self.assertEqual(plan.intent, "literature_search")
        self.assertEqual(plan.params["related_intent"], "quasar_clustering")
        self.assertIn("quasar clustering", plan.params["query"])

    def test_missing_identifier_is_a_question(self):
        plan = plan_request("Fetch the Euclid spectrum and classify the quasar")
        self.assertIsInstance(plan, ResearchPlan)
        self.assertFalse(plan.ready)
        self.assertIn("OBJ_ID", plan.question)


if __name__ == "__main__":
    unittest.main()
