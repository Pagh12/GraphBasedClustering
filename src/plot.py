"""Save experimental results and generate plots from the saved CSV."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def save_results(results, filename="benchmark.csv"):
    """Save pipeline results without running plotting inside the experiment."""
    if not results:
        raise ValueError("No experiment results to save")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename

    # Preserve the order of the fields and support optional metrics.
    fields = list(dict.fromkeys(key for row in results for key in row))

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    return path


def graph_label(row):
    """Distinguish graph methods and their parameter settings."""
    method = row["graph_method"]

    if method == "rnn":
        return f"rNN (r={row['radius']})"

    label = "Mutual kNN" if method == "mutual_knn" else "kNN"
    return f"{label} (k={row['k']})"


def plot_results(csv_path=None):
    """Plot quality and runtime for each size/dimension/weight configuration."""
    csv_path = Path(csv_path) if csv_path else RESULTS_DIR / "benchmark.csv"

    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The CSV contains no results")

    experiments = defaultdict(list)

    for row in rows:
        key = (row["samples"], row["dimensions"], row["weighted"])
        experiments[key].append(row)

    output_paths = []

    for (samples, dimensions, weighted), group in experiments.items():
        algorithms = list(dict.fromkeys(row["algorithm"] for row in group))
        graphs = list(dict.fromkeys(graph_label(row) for row in group))

        x = np.arange(len(algorithms))
        width = 0.8 / len(graphs)

        fig, axes = plt.subplots(2, 2, figsize=(13, 8),
                                 constrained_layout=True)

        fig.suptitle(
            f"{int(samples):,} samples | {dimensions} dimensions | "
            f"{'Weighted' if weighted.lower() == 'true' else 'Unweighted'}"
        )

        for ax, metric, title in [
            (axes[0, 0], "ari", "Adjusted Rand Index"),
            (axes[0, 1], "nmi", "Normalized Mutual Information"),
            (axes[1, 0], "clustering_time", "Clustering time (seconds)")
        ]:
            for i, graph in enumerate(graphs):
                values = []

                for algorithm in algorithms:
                    measurements = [
                        float(row[metric]) for row in group
                        if graph_label(row) == graph
                        and row["algorithm"] == algorithm
                    ]
                    values.append(mean(measurements) if measurements
                                  else np.nan)