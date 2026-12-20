"""Euclidean LSH using concatenated Gaussian hashes (lecture 17)."""

import numpy as np


class LSH:
    def __init__(self, bucket_width=5.0, n_hashes=3, n_tables=12, seed=42):
        if not np.isfinite(bucket_width) or bucket_width <= 0:
            raise ValueError("bucket_width must be positive and finite")
        if n_hashes < 1 or n_tables < 1:
            raise ValueError("n_hashes and n_tables must be positive")

        self.bucket_width = bucket_width
        self.n_hashes = n_hashes
        self.n_tables = n_tables
        self.seed = seed

    def fit(self, X):
        """Hash each data point into one bucket per independent table."""
        X = np.asarray(X)
        rng = np.random.default_rng(self.seed)
        self.tables = []
        self.keys = []

        for _ in range(self.n_tables):
            # One Gaussian direction and random offset per hash function.
            a = rng.standard_normal((X.shape[1], self.n_hashes))
            b = rng.uniform(0, self.bucket_width, self.n_hashes)

            # g(x) = (h_1(x), ..., h_k(x)), using the same hashes for all points.
            hashes = np.floor((X @ a + b) / self.bucket_width).astype(np.int64)
            keys = [tuple(row) for row in hashes]
            table = {}

            for i, key in enumerate(keys):
                table.setdefault(key, []).append(i)

            self.tables.append(table)
            self.keys.append(keys)

        return self

    def candidates(self, i):
        """Union matching buckets across all tables; exclude the query itself."""
        candidates = set()

        for table, keys in zip(self.tables, self.keys):
            candidates.update(table[keys[i]])

        candidates.discard(i)
        return np.array(sorted(candidates), dtype=np.intp)
