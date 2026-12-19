import unittest

import numpy as np

from part3_bovw.report_experiment import rerank
from part3_bovw.vocabulary import (
    assign_words,
    inverse_document_frequency,
    learn_vocabulary,
    normalise,
    word_frequencies,
)


class VocabularyTests(unittest.TestCase):
    def test_kmeans_finds_two_separate_groups(self):
        rng = np.random.default_rng(0)
        data = np.concatenate([rng.normal(0, 0.1, (50, 4)), rng.normal(9, 0.1, (50, 4))])
        words = assign_words(data, learn_vocabulary(data, 2))
        self.assertEqual(len(set(words[:50])), 1)
        self.assertNotEqual(words[0], words[-1])

    def test_frequencies_and_rare_word_weight(self):
        words = np.array([[0.0, 0.0], [9.0, 9.0]])
        common = word_frequencies(np.zeros((4, 2)), words)
        mixed = word_frequencies(np.array([[0.0, 0], [0, 0], [0, 0], [9, 9]]), words)
        np.testing.assert_allclose(mixed, [0.75, 0.25])
        weights = inverse_document_frequency(np.array([common, mixed]))
        self.assertGreater(weights[1], weights[0])
        self.assertAlmostEqual(np.linalg.norm(normalise(mixed * weights)), 1.0)


class RerankTests(unittest.TestCase):
    def test_only_the_shortlist_is_reordered(self):
        scores = np.array([[0, 5.0, 4, 3], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        counts = np.array([[0, 1, 2, 99], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        order = np.argsort(-rerank(scores, counts, 2)[0])
        self.assertEqual(order[:3].tolist(), [2, 1, 3])


if __name__ == "__main__":
    unittest.main()
