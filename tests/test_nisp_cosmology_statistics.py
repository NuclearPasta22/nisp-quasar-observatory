"""Tests for jackknife covariance and GLS fitting."""
import unittest

import numpy as np

from nisp_cosmology_statistics import (
    correlation_from_covariance,
    generalized_least_squares,
    jackknife_covariance,
)


class CosmologyStatisticsTests(unittest.TestCase):
    def test_jackknife_covariance_uses_jackknife_mean(self):
        samples = np.array([
            [1.0, 2.0],
            [2.0, 4.0],
            [3.0, 6.0],
            [4.0, 8.0],
        ])
        cov, error, valid = jackknife_covariance(samples)
        centre = samples.mean(axis=0)
        expected = 0.75 * (samples - centre).T @ (samples - centre)
        self.assertTrue(valid.all())
        self.assertTrue(np.allclose(cov, expected))
        self.assertTrue(np.allclose(error, np.sqrt(np.diag(expected))))
        self.assertGreater(cov[0, 1], 0.0)

    def test_invalid_bins_are_nan_not_pairwise_filled(self):
        samples = np.array([
            [1.0, 2.0, np.nan],
            [2.0, 4.0, 1.0],
            [3.0, np.nan, 2.0],
            [4.0, 8.0, 3.0],
        ])
        cov, error, valid = jackknife_covariance(samples, min_valid_fraction=1.0)
        self.assertTrue(valid[0])
        self.assertFalse(valid[1])
        self.assertFalse(valid[2])
        self.assertTrue(np.isfinite(cov[0, 0]))
        self.assertTrue(np.isnan(cov[1, 1]))
        self.assertTrue(np.isnan(error[2]))

    def test_correlation_matrix_has_unit_diagonal(self):
        covariance = np.array([[4.0, 1.0], [1.0, 9.0]])
        corr = correlation_from_covariance(covariance)
        self.assertTrue(np.allclose(np.diag(corr), 1.0))
        self.assertAlmostEqual(corr[0, 1], 1.0 / 6.0)

    def test_gls_recovers_linear_model_and_covariance(self):
        x1 = np.linspace(-1.0, 1.0, 8)
        design = np.column_stack([np.ones_like(x1), x1])
        beta_true = np.array([0.3, -1.8])
        values = design @ beta_true
        covariance = np.diag(np.full(values.size, 0.04))
        beta, parameter_cov, chi2 = generalized_least_squares(
            design, values, covariance
        )
        self.assertTrue(np.allclose(beta, beta_true, atol=1e-10))
        self.assertEqual(parameter_cov.shape, (2, 2))
        self.assertLess(chi2, 1e-10)


if __name__ == "__main__":
    unittest.main()
