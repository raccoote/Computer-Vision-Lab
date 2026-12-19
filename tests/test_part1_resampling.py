import unittest

import numpy as np

from part1_image_processing.gaussian import gaussian_filter, gaussian_kernel
from part1_image_processing.report_experiment import (
    prefilter,
    split_bands,
    sweep,
    verify_against_libraries,
    zone_plate,
)
from part1_image_processing.resampling import (
    downsample,
    upsample_bilinear,
    upsample_nearest,
)


class GaussianResamplingTests(unittest.TestCase):
    def test_gaussian_kernel_is_normalized_and_odd_sized(self):
        sigma = 1.2
        size = 2 * int(np.ceil(3 * sigma)) + 1
        kernel = gaussian_kernel(size, sigma)

        self.assertEqual(kernel.shape, (size, size))
        self.assertAlmostEqual(float(kernel.sum()), 1.0)
        with self.assertRaises(ValueError):
            gaussian_kernel(size - 1, sigma)

    def test_symmetric_gaussian_filter_preserves_constant_image(self):
        image = np.full((20, 18), 73, dtype=np.uint8)
        filtered = gaussian_filter(image, gaussian_kernel(7, 1.0))

        np.testing.assert_allclose(filtered, image, atol=1e-10)
        np.testing.assert_array_equal(downsample(image, 1.0), image[::2, ::2])

    def test_zero_insert_x2_interpolators_preserve_original_samples(self):
        image = np.arange(30, dtype=np.uint8).reshape(5, 6)
        for interpolate in (upsample_nearest, upsample_bilinear):
            result = interpolate(image)
            self.assertEqual(result.shape, (10, 12))
            np.testing.assert_array_equal(result[::2, ::2], image)

        nearest = upsample_nearest(image)
        np.testing.assert_array_equal(nearest[1::2, 1::2], image)

    def test_implementation_matches_libraries(self):
        image = np.random.default_rng(0).integers(0, 256, (32, 40), dtype=np.uint8)
        for check in verify_against_libraries(image):
            self.assertLess(check["max_abs_error"], 1e-9, check["operation"])


class AliasingMeasurementTests(unittest.TestCase):
    def test_zone_plate_source_is_not_aliased(self):
        # An aliased source would repeat its centre disc at the borders.
        plate = zone_plate(128)
        steps = np.abs(np.diff(plate[64].astype(int)))
        self.assertGreater(steps[:8].mean(), 150)
        self.assertLess(steps[62:66].mean(), 10)

    def test_smooth_ramp_has_no_border_aliasing(self):
        ramp = np.tile(np.linspace(0, 255, 64), (64, 1))
        _, high = split_bands(ramp)
        self.assertLess(np.abs(high).max(), 2.0)

    def test_error_is_the_sum_of_blur_and_alias(self):
        image = np.random.default_rng(1).uniform(0, 255, (32, 32))
        low, high = split_bands(image)
        np.testing.assert_allclose(
            prefilter(image, 0.8), prefilter(low, 0.8) + prefilter(high, 0.8), atol=1e-9)
        rows = sweep(image)
        self.assertAlmostEqual(rows[0]["blur_rms"], 0.0)
        self.assertGreater(rows[0]["alias_rms"], rows[-1]["alias_rms"])
        self.assertLess(rows[0]["blur_rms"], rows[-1]["blur_rms"])


if __name__ == "__main__":
    unittest.main()