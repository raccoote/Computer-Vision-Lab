import unittest

import numpy as np

from part2_baseline.dataset import SELECTED_SCENES
from part2_baseline.matcher import match
from part2_baseline.report_experiment import (
    VARIANTS,
    correct_matches,
    grouped,
    precision_per_query,
    transform_points,
)


class MatcherAgainstBruteForce(unittest.TestCase):
    def test_matches_follow_the_definition(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(size=(30, 8)), rng.normal(size=(25, 8))
        distances = np.linalg.norm(a[:, None] - b[None], axis=2)
        for threshold in (0.7, 0.9, 0.99):
            expected = []
            for i in range(len(a)):
                j = int(distances[i].argmin())
                if distances[:, j].argmin() != i:
                    continue
                best = distances[i, j]
                if (best < threshold * np.sort(distances[i])[1]
                        and best < threshold * np.sort(distances[:, j])[1]):
                    expected.append((i, j))
            self.assertEqual([m[:2] for m in match(a, b, threshold)], expected)

    def test_duplicate_descriptors_are_ambiguous(self):
        a = np.array([[0.0, 0.0], [5.0, 5.0]])
        self.assertEqual(match(a, np.array([[0.0, 0.0], [0.0, 0.0]])), [])


class RetrievalScoreTests(unittest.TestCase):
    def test_scene_set_is_balanced(self):
        self.assertEqual(len(set(SELECTED_SCENES)), 30)
        self.assertEqual(sum(scene.startswith("i_") for scene in SELECTED_SCENES), 15)

    def test_precision_excludes_the_query_itself(self):
        scenes = np.repeat(["i_a", "v_b"], 6)
        scores = (scenes[:, None] == scenes[None]).astype(float)
        np.testing.assert_allclose(precision_per_query(scores, scenes), 1.0)
        # Reversed scores put all six other-scene images first.
        np.testing.assert_allclose(precision_per_query(-scores, scenes), 0.0)

    def test_change_types_are_averaged_separately(self):
        result = grouped(np.array([1.0, 0.5]), np.array(["i_a", "v_b"]))
        self.assertEqual(result, {"illumination": 1.0, "viewpoint": 0.5, "overall": 0.75})


class ResamplingGeometryTests(unittest.TestCase):
    def test_each_variant_moves_a_pixel_where_its_matrix_says(self):
        image = np.zeros((32, 32), dtype=np.uint8)
        image[12, 8] = 255
        for name, (transform, matrix) in VARIANTS.items():
            result = transform(image)
            y, x = np.unravel_index(result.argmax(), result.shape)
            expected = transform_points(np.array([[8.0, 12.0]]), matrix)[0]
            np.testing.assert_allclose([x, y], expected, err_msg=name)

    def test_correct_matches_uses_the_known_mapping(self):
        points = np.array([[0.0, 0.0], [10.0, 0.0]])
        shifted = points + [5.0, 0.0]
        matrix = np.array([[1.0, 0, 5], [0, 1, 0], [0, 0, 1]])
        result = correct_matches(points, shifted, [(0, 0, 0.0), (1, 0, 0.0)], matrix)
        self.assertEqual(result.tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
