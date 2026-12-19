import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from part2_baseline.evaluation import evaluate
from part2_baseline.matcher import match
from part2_baseline.retrieval import SELECTED_SCENES, _load_hpatches_images
from part2_baseline.resampling_experiment import (
    _precision_at_five,
    _summarize_variant,
)


class MatcherTests(unittest.TestCase):
    def test_returns_mutual_matches_that_pass_ratio_test(self):
        descriptors_a = np.array([[0, 0], [10, 10], [100, 100]], dtype=np.float32)
        descriptors_b = np.array(
            [[0.1, 0], [10.1, 10], [100.1, 100], [500, 500]], dtype=np.float32
        )

        self.assertEqual([(a, b) for a, b, _ in match(descriptors_a, descriptors_b)],
                         [(0, 0), (1, 1), (2, 2)])

    def test_rejects_ambiguous_nearest_neighbour(self):
        descriptors_a = np.array([[0, 0], [10, 10]], dtype=np.float32)
        descriptors_b = np.array([[0.08, 0], [0.1, 0]], dtype=np.float32)

        self.assertEqual(match(descriptors_a, descriptors_b), [])


class EvaluationTests(unittest.TestCase):
    def test_computes_map_and_top1_accuracy(self):
        metrics = evaluate([{
            "relevant_ids": {"same-a", "same-b"},
            "ranked_ids": ["same-a", "other", "same-b"],
        }])

        self.assertAlmostEqual(metrics["mean_average_precision"], (1 + 2 / 3) / 2)
        self.assertEqual(metrics["top1_accuracy"], 1.0)
        self.assertEqual(metrics["query_count"], 1)

    def test_reports_precision_at_relevant_count_by_change_type(self):
        metrics = evaluate([
            {
                "relevant_ids": {"a", "b"},
                "ranked_ids": ["a", "x"],
                "change_type": "illumination",
            },
            {
                "relevant_ids": {"c", "d"},
                "ranked_ids": ["c", "d"],
                "change_type": "viewpoint",
            },
        ])

        self.assertEqual(metrics["precision_at_relevant_count"], 0.75)
        self.assertEqual(metrics["precision_by_change_type"]["illumination"], 0.5)
        self.assertEqual(metrics["precision_by_change_type"]["viewpoint"], 1.0)


class DatasetSelectionTests(unittest.TestCase):
    def test_selected_scene_set_is_balanced(self):
        illumination = [scene for scene in SELECTED_SCENES if scene.startswith("i_")]
        viewpoint = [scene for scene in SELECTED_SCENES if scene.startswith("v_")]

        self.assertEqual(len(SELECTED_SCENES), 30)
        self.assertEqual(len(illumination), 15)
        self.assertEqual(len(viewpoint), 15)

    def test_loader_uses_one_preferred_encoding_for_each_of_six_views(self):
        with TemporaryDirectory() as temporary_directory:
            sequence = Path(temporary_directory) / "i_test"
            sequence.mkdir()
            for image_number in range(1, 7):
                (sequence / f"{image_number}.ppm").write_bytes(b"ppm")
            (sequence / "5.png").write_bytes(b"duplicate")

            images = _load_hpatches_images(
                temporary_directory, scene_ids=("i_test",)
            )

        self.assertEqual(len(images), 6)
        self.assertEqual(images[4]["path"].name, "5.ppm")


class ResamplingEvaluationTests(unittest.TestCase):
    def test_precision_at_five_uses_same_scene_relevance(self):
        ranked = [
            {"image_id": "i_scene/2.ppm"},
            {"image_id": "other/1.ppm"},
            {"image_id": "i_scene/3.ppm"},
            {"image_id": "other/2.ppm"},
            {"image_id": "i_scene/4.ppm"},
        ]

        self.assertEqual(
            _precision_at_five(ranked, {
                "i_scene/2.ppm", "i_scene/3.ppm", "i_scene/4.ppm",
                "i_scene/5.ppm", "i_scene/6.ppm",
            }),
            0.6,
        )

    def test_variant_summary_separates_change_types(self):
        per_scene = [
            {
                "change_type": "illumination",
                "precision_at_5": {"match_count": 1.0, "normalized_match_count": 0.8},
            },
            {
                "change_type": "viewpoint",
                "precision_at_5": {"match_count": 0.6, "normalized_match_count": 0.4},
            },
        ]

        summary = _summarize_variant(per_scene)
        self.assertEqual(summary["match_count"]["overall"], 0.8)
        self.assertEqual(summary["match_count"]["illumination"], 1.0)
        self.assertEqual(summary["match_count"]["viewpoint"], 0.6)


if __name__ == "__main__":
    unittest.main()