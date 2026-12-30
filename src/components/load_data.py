from pathlib import Path

import h5py
import numpy as np
from sklearn.decomposition import PCA


DATA_DIR = Path(__file__).resolve().parents[2] / "Data" / "Raw"


def reduce_dimensions_pca(X, n_features=784):
    """Reduce the number of features with PCA."""
    if n_features == X.shape[1]:
        return X

    pca = PCA(
        n_components=n_features,
        random_state=42
    )

    return pca.fit_transform(X)


def load_dataset(n_samples):
    """Load the first n_samples images, with pixels scaled to [0, 1], and their labels."""
    with h5py.File(DATA_DIR / "MNIST8M_data.h5", "r") as file:
        data = file["MNIST8M"]

        if not 1 <= n_samples <= data.shape[1]:
            raise ValueError("Invalid number of samples")

        X = data[:, :n_samples].T

    X = X.astype(np.float32)
    X /= 255.0

    y = np.loadtxt(
        DATA_DIR / "labels.txt",
        dtype=np.int64,
        max_rows=n_samples
    )
    y = np.atleast_1d(y)

    if len(y) != n_samples:
        raise ValueError("Image and label counts do not match")

    return X, y
