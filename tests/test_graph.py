import unittest
from unittest.mock import patch

import numpy as np

from src.components.construct_graph import build_graph
from src.components.lsh import LSH


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0., 0.], [0., 0.], [1., 0.],
                           [2., 0.], [10., 0.], [11., 0.]])

    def test_hash_reproducibility_and_self_exclusion(self):
        a = LSH(seed=7).fit(self.X)
        b = LSH(seed=7).fit(self.X)
        for i in range(len(self.X)):
            np.testing.assert_array_equal(a.candidates(i), b.candidates(i))
            self.assertNotIn(i, a.candidates(i))
        self.assertIn(1, a.candidates(0))  # Identical feature vectors

    def test_graphs_with_full_candidate_coverage(self):
        # A controlled candidate provider makes this independent of hash luck.
        X = np.array([[0., 0.], [0.2, 0.], [1., 0.],
                      [2.4, 0.], [10., 0.], [11., 0.]])

        def all_candidates(index, i):
            return np.delete(np.arange(len(X)), i)

        with patch.object(LSH, "candidates", all_candidates):
            for method, options in [("knn", {"k": 2}), ("rnn", {"radius": 1.1})]:
                for weighted in (False, True):
                    exact = build_graph(X, method, weighted=weighted, **options)
                    approx = build_graph(X, method, weighted=weighted,
                                         search="lsh", **options)
                    np.testing.assert_allclose(approx.toarray(), exact.toarray())
                    self.assertFalse(approx.diagonal().any())

    def test_knn_fallback_preserves_k(self):
        with patch.object(LSH, "candidates", return_value=np.array([], dtype=int)):
            graph = build_graph(self.X, k=2, search="lsh")
        self.assertTrue(np.all(graph.getnnz(axis=1) >= 2))
        self.assertEqual((graph != graph.T).nnz, 0)
        self.assertFalse(graph.diagonal().any())

    def test_radius_uses_actual_distance_and_does_not_fallback(self):
        exact = build_graph(self.X, "rnn", radius=1.1, weighted=True)
        graph = build_graph(self.X, "rnn", radius=1.1, weighted=True, search="lsh")
        rows, cols = graph.nonzero()
        self.assertTrue(np.all(np.linalg.norm(self.X[rows] - self.X[cols], axis=1) <= 1.1))
        np.testing.assert_allclose(graph.toarray()[rows, cols], exact.toarray()[rows, cols])
        self.assertEqual(graph[0, 1], 1.0)
        with patch.object(LSH, "candidates", return_value=np.array([], dtype=int)):
            empty = build_graph(self.X, "rnn", radius=1.1, search="lsh")
        self.assertEqual(empty.nnz, 0)

    def test_invalid_method(self):
        with self.assertRaises(ValueError):
            build_graph(self.X, "mutual_knn")


if __name__ == "__main__":
    unittest.main()
