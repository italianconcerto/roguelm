import unittest

import numpy as np

from summarize import compare, draws, estimate, layer_metrics, usage


class TestRouting(unittest.TestCase):
    def test_overlap_ignores_order_and_tracks_token_position(self):
        ref = np.array([[[0, 1], [1, 2]]])
        edited = np.array([[[2, 1], [1, 0]]])
        np.testing.assert_array_equal(compare(ref, ref[:, :, ::-1]), [[1, 1]])
        np.testing.assert_array_equal(compare(ref, edited), [[.5, .5]])
        np.testing.assert_array_equal(usage(ref, 4), usage(edited, 4))

    def test_concentration_and_coverage(self):
        hits = usage(np.array([[[0, 2], [1, 2]], [[0, 1], [2, 3]]]), 4)
        metrics = layer_metrics(hits, 2)
        np.testing.assert_allclose(metrics['busiest_token_fraction'], [1, .5])
        np.testing.assert_array_equal(metrics['experts_used'], [3, 4])
        np.testing.assert_allclose(metrics['effective_experts'], [np.sqrt(8), 4])

    def test_prompt_clusters_and_token_weighting(self):
        lengths = np.array([1, 3])
        coverage = np.array([[0, 1, 1, 1], [0, 1, 1, 1]])
        resampling = draws(lengths, np.array(['a', 'b']))
        self.assertEqual(estimate(coverage, lengths, resampling), [.75, .75, .75])
        self.assertEqual(estimate(coverage - coverage, lengths, resampling), [0, 0, 0])


if __name__ == '__main__':
    unittest.main()
