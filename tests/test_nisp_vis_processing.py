"""Tests for conservative VIS image presentation processing."""
import unittest

import numpy as np

from nisp_vis_processing import estimate_background_mesh, psf_matched_display


class VISProcessingTests(unittest.TestCase):
    def test_background_model_tracks_smooth_gradient(self):
        y, x = np.indices((96, 96))
        rng = np.random.default_rng(42)
        image = 12.0 + 0.02 * x + 0.01 * y + rng.normal(0, 0.8, (96, 96))
        background, level, noise = estimate_background_mesh(image, box_size=24)
        self.assertEqual(background.shape, image.shape)
        self.assertAlmostEqual(level, 13.4, delta=0.8)
        self.assertGreater(noise, 0.3)
        self.assertLess(noise, 1.5)

    def test_psf_matched_view_keeps_shape_and_does_not_mutate_input(self):
        y, x = np.indices((128, 128))
        rng = np.random.default_rng(7)
        source = 100.0 * np.exp(-((x - 64) ** 2 + (y - 64) ** 2) / (2 * 2.0 ** 2))
        image = 5.0 + source + rng.normal(0, 2.0, (128, 128))
        original = image.copy()
        result = psf_matched_display(image, psf_fwhm_arcsec=0.16,
                                     pixel_scale_arcsec=0.1, box_size=24)
        self.assertEqual(result.psf_matched.shape, image.shape)
        self.assertTrue(np.allclose(image, original))
        self.assertTrue(np.isfinite(result.significance[40:88, 40:88]).any())
        self.assertIn("Display-only", result.caveats[0])

    def test_cr_region_flag_masks_entire_quadrant(self):
        from nisp_vis_processing import VISImagePlanes

        image = np.ones((8, 8), dtype=float)
        flags = np.zeros((8, 8), dtype=np.uint16)
        flags[3, 3] = 512
        planes = VISImagePlanes(science=image, header={}, flags=flags)
        self.assertFalse(planes.valid.any())

    def test_supplied_rms_and_invalid_mask(self):
        rng = np.random.default_rng(4)
        image = 3.0 + rng.normal(0, 1.0, (64, 64))
        rms = np.ones_like(image)
        valid = np.ones_like(image, dtype=bool)
        valid[10:20, 10:20] = False
        result = psf_matched_display(image, rms=rms, valid=valid,
                                     psf_fwhm_arcsec=0.16,
                                     pixel_scale_arcsec=0.1)
        self.assertFalse(result.valid[12, 12])
        self.assertTrue(np.isnan(result.psf_matched[12, 12]))
        self.assertEqual(result.noise_method, "per-pixel RMS plane")


if __name__ == "__main__":
    unittest.main()
