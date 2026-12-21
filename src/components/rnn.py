import numpy as np
import scipy.sparse as sp

PRIME = 2_147_483_647
SMALL_BUCKET = 64
PAIR_CHUNK = 2_000_000


# -------------------- Distances --------------------

def prepare(X, metric):
    """Cosine: scale rows to unit length so that cos(a, b) = a.b."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    if metric == "cosine":
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    elif metric != "euclidean":
        raise ValueError(f"Unknown metric: {metric}")
    return X


def tile_distances(A, B, a_sq, b_sq, metric):
    dot = A @ B.T
    if metric == "cosine":
        D = 1.0 - dot
    else:
        D = a_sq[:, None] + b_sq[None, :] - 2.0 * dot
        np.maximum(D, 0.0, out=D)
        np.sqrt(D, out=D)
    return np.maximum(D, 0.0, out=D)


def pair_distances(X, sq, a, b, metric):
    dot = np.einsum("ij,ij->i", X[a], X[b])
    if metric == "cosine":
        return np.maximum(1.0 - dot, 0.0)
    return np.sqrt(np.maximum(sq[a] + sq[b] - 2.0 * dot, 0.0))


def edges_to_graph(rows, cols, dists, n, weighted):
    weights = 1.0 / (1.0 + dists) if weighted else np.ones(len(rows))
    upper = sp.coo_matrix((weights.astype(np.float32), (rows, cols)), shape=(n, n))
    return (upper + upper.T).tocsr()


# -------------------- Exact rNN --------------------

def build_rnn_graph(X, radius, metric="euclidean", weighted=True, block_size=4096):
    """All pairs i < j with distance <= radius, computed tile by tile."""
    X = prepare(X, metric)
    n = len(X)
    sq = np.einsum("ij,ij->i", X, X)
    rows, cols, dists = [], [], []

    for i in range(0, n, block_size):
        for j in range(i, n, block_size):
            D = tile_distances(X[i:i + block_size], X[j:j + block_size],
                               sq[i:i + block_size], sq[j:j + block_size], metric)
            li, lj = np.nonzero(D <= radius)
            keep = lj + j > li + i
            rows.append((li[keep] + i).astype(np.int32))
            cols.append((lj[keep] + j).astype(np.int32))
            dists.append(D[li[keep], lj[keep]])

    graph = edges_to_graph(np.concatenate(rows), np.concatenate(cols),
                           np.concatenate(dists), n, weighted)
    return graph, {"candidate_pairs": n * (n - 1) // 2}


# -------------------- LSH rNN --------------------

def hash_codes(X, a, b, width, metric):
    """One table of k hash values per point: SimHash (cosine) or p-stable (Euclidean)."""
    projection = X @ a
    if metric == "cosine":
        return (projection >= 0).astype(np.int64)
    return np.floor((projection + b) / width).astype(np.int64)


def random_table(d, k, width, metric, rng):
    a = rng.standard_normal((d, k)).astype(np.float32)
    b = rng.uniform(0, width, k).astype(np.float32) if metric == "euclidean" else None
    return a, b


def bucket_ids(codes, rng):
    """One bucket id per k-tuple of hash values."""
    coefficients = rng.integers(1, PRIME, size=codes.shape[1], dtype=np.int64)
    ids = np.zeros(len(codes), dtype=np.int64)
    for column in range(codes.shape[1]):
        ids = (ids * 31 + (codes[:, column] % PRIME) * coefficients[column]) % PRIME
    return ids


def candidate_pairs_in_table(ids):
    """Pairs of points that share a bucket, small buckets vectorized."""
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    sizes = np.diff(np.r_[starts, len(ids)])
    keep = sizes >= 2
    starts, sizes = starts[keep], sizes[keep]

    a_parts, b_parts = [], []
    for size in np.unique(sizes[sizes <= SMALL_BUCKET]):
        members = order[starts[sizes == size][:, None] + np.arange(size)]
        i, j = np.triu_indices(size, k=1)
        a_parts.append(members[:, i].ravel())
        b_parts.append(members[:, j].ravel())

    large = [order[s:s + z] for s, z in zip(starts, sizes) if z > SMALL_BUCKET]
    n_pairs = int(np.sum(sizes * (sizes - 1) // 2))
    small = (np.concatenate(a_parts), np.concatenate(b_parts)) if a_parts else (np.zeros(0, int),) * 2
    return small, large, n_pairs


def build_lsh_rnn_graph(X, radius, metric="euclidean", weighted=True,
                        n_hashes=8, n_tables=10, bucket_width=None, seed=42):
    """Approximate rNN graph: k hashes per table (AND), L tables (OR)."""
    rng = np.random.default_rng(seed)
    X = prepare(X, metric)
    n = len(X)
    sq = np.einsum("ij,ij->i", X, X)
    width = (bucket_width or 2.0 * radius) if metric == "euclidean" else None

    keys = np.zeros(0, dtype=np.int64)
    dists = np.zeros(0, dtype=np.float32)
    candidates = 0

    for _ in range(n_tables):
        a, b = random_table(X.shape[1], n_hashes, width, metric, rng)
        (pa, pb), large, n_pairs = candidate_pairs_in_table(bucket_ids(hash_codes(X, a, b, width, metric), rng))
        candidates += n_pairs

        rows, cols, ds = [], [], []
        for s in range(0, len(pa), PAIR_CHUNK):
            ca, cb = pa[s:s + PAIR_CHUNK], pb[s:s + PAIR_CHUNK]
            d = pair_distances(X, sq, ca, cb, metric)
            keep = d <= radius
            rows.append(ca[keep]); cols.append(cb[keep]); ds.append(d[keep])

        for members in large:
            for s in range(0, len(members), 2048):
                block, rest = members[s:s + 2048], members[s:]
                D = tile_distances(X[block], X[rest], sq[block], sq[rest], metric)
                li, lj = np.nonzero(D <= radius)
                keep = lj > li
                rows.append(block[li[keep]]); cols.append(rest[lj[keep]]); ds.append(D[li[keep], lj[keep]])

        r = np.concatenate(rows).astype(np.int64)
        c = np.concatenate(cols).astype(np.int64)
        new_keys = np.minimum(r, c) * n + np.maximum(r, c)
        keys, first = np.unique(np.concatenate([keys, new_keys]), return_index=True)
        dists = np.concatenate([dists, np.concatenate(ds).astype(np.float32)])[first]

    graph = edges_to_graph(keys // n, keys % n, dists, n, weighted)
    return graph, {"candidate_pairs": candidates,
                   "candidate_fraction": candidates / max(n * (n - 1) / 2, 1)}
