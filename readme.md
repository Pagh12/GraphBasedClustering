# Graph-Based Clustering on MNIST8M

DM8106 – Mining Massive Data Sets.

Exact and LSH-based kNN and rNN graphs (Euclidean or cosine distance) on MNIST8M, clustered with Louvain and spectral clustering.

## Dataset

MNIST8M contains 8,100,000 grayscale images of handwritten digits (0–9), each 28 × 28 pixels (784 features). The images are stored in an HDF5 file under the key `MNIST8M` with shape `(784, 8100000)`. The pixel values (0–255) are divided by 255 when loaded.

Download both files from [Hugging Face](https://huggingface.co/datasets/MarveenLee/MNIST8M) and place them in `Data/Raw/`:

```bash
mkdir -p Data/Raw
curl -fL -o Data/Raw/MNIST8M_data.h5 https://huggingface.co/datasets/MarveenLee/MNIST8M/resolve/main/MNIST8M_data.h5
curl -fL -o Data/Raw/labels.txt https://huggingface.co/datasets/MarveenLee/MNIST8M/resolve/main/labels.txt
```

`MNIST8M_data.h5` is 6.35 GB and `labels.txt` is 24.3 MB. Neither is included in Git. The experiments use the first n images. `large` and `knn_large` reduce all images to 50 dimensions with PCA the first time they run and cache the result in `Data/Processed/`.

## Setup

Build the Docker image and start a container from the repository root:

```bash
docker build -t mmd .
docker run --rm -it -v "$PWD:/app" mmd
```

The project folder is mounted at `/app`, so the data and results stay on the host. The container can only use the memory Docker allows it (Docker Desktop: Settings → Resources → Memory). `rnn` and `knn` run with 8 GB; give Docker as much memory as possible for `large` and `knn_large`.

Without Docker, use Python 3.11 and install the pinned versions with `pip install -r requirements.txt`.

## Running the experiments

```bash
python -m src.main rnn          # exact and LSH rNN, 5k–50k images      -> results/rnn_benchmark.csv
python -m src.main knn          # exact and LSH kNN, 5k–50k images      -> results/knn_benchmark.csv
python -m src.main large        # exact and LSH rNN, 50k–8.1M images    -> results/large_benchmark.csv
python -m src.main knn_large    # exact and LSH kNN, 50k–250k images    -> results/knn_large_benchmark.csv
```

The settings are at the top of each section in `src/main.py`. `rnn` and `knn` overwrite their CSV when run again. `large` and `knn_large` skip the results already in their CSV, so they can be stopped and restarted.

## Plots

```bash
python -m src.plot rnn                                  # from results/rnn_benchmark.csv
python -m src.plot rnn results/large_benchmark.csv
python -m src.plot knn                                  # from results/knn_benchmark.csv
python -m src.plot knn results/knn_large_benchmark.csv
python -m src.plot report                               # the four report figures (needs all four CSVs)
```

The plots are saved as PNG files in `results/`.
