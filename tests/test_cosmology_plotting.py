"""Regression tests for the Q1 quasar cosmology volume and count intervals."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples/04_snr_survey/make_cosmology_demo.py"
)
SPEC = importlib.util.spec_from_file_location("make_cosmology_demo_test", SCRIPT)
COSMO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COSMO)


class CosmologyPlotTests(unittest.TestCase):
    def test_survey_area_is_applied_once_to_shell_volume(self):
        edges = np.array([0.5, 1.0, 1.5])
        full_sky = COSMO.comoving_shell_volumes(edges, COSMO.FULL_SKY_DEG2)
        half_sky = COSMO.comoving_shell_volumes(edges, COSMO.FULL_SKY_DEG2 / 2.0)
        self.assertTrue(np.all(full_sky > 0))
        self.assertTrue(np.allclose(half_sky, 0.5 * full_sky))
        self.assertGreater(full_sky[1], full_sky[0])

    def test_garwood_poisson_intervals_cover_zero_and_positive_counts(self):
        counts = np.array([0, 1, 10, 100])
        lower, upper = COSMO.poisson_interval(counts)
        self.assertEqual(lower[0], 0.0)
        self.assertGreater(upper[0], 0.0)
        self.assertTrue(np.all(lower[1:] < counts[1:]))
        self.assertTrue(np.all(upper[1:] > counts[1:]))

    def test_invalid_area_and_redshift_edges_are_rejected(self):
        with self.assertRaises(ValueError):
            COSMO.comoving_shell_volumes(np.array([0.5, 1.0]), 0.0)
        with self.assertRaises(ValueError):
            COSMO.comoving_shell_volumes(np.array([0.5, 0.5, 1.0]), 20.0)


if __name__ == "__main__":
    unittest.main()
