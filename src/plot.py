import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


# -------------------- Save results --------------------

def save_results(results, filename="benchmark.csv"):

    if not results:
        raise ValueError("No experiment results to save")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename

    fields = list(dict.fromkeys(
        key for row in results for key in row
    ))

    with path.open("w", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fields)

        writer.writeheader()
        writer.writerows(results)

    return path


# -------------------- Graph labels --------------------

def graph_label(row):

    method = row["graph_method"]

    if method == "rnn":
        return f"rNN (r={row['radius']})"

    if method == "mutual_knn":
        return f"Mutual kNN (k={row['k']})"

    return f"kNN (k={row['k']})"


# -------------------- Generate plots --------------------

def plot_results(csv_path=None):

    csv_path = (
        Path(csv_path)
        if csv_path
        else RESULTS_DIR / "benchmark.csv"
    )

    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError("The CSV contains no results")

    experiments = defaultdict(list)

    for row in rows:

        key = (
            row["samples"],
            row["dimensions"],
            row["weighted"]
        )

        experiments[key].append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_paths = []

    for (samples, dimensions, weighted), group in experiments.items():

        algorithms = list(dict.fromkeys(
            row["algorithm"] for row in group
        ))

        graphs = list(dict.fromkeys(
            graph_label(row) for row in group
        ))

        x = np.arange(len(algorithms))
        width = 0.8 / len(graphs)

        fig, axes = plt.subplots(
            2, 2,
            figsize=(14, 9),
            constrained_layout=True
        )

        weight_label = (
            "weighted"
            if weighted.lower() == "true"
            else "unweighted"
        )

        fig.suptitle(
            f"{int(samples):,} samples | "
            f"{dimensions} dimensions | "
            f"{weight_label.capitalize()}",
            fontsize=16
        )

        # ARI, NMI and clustering runtime
        metrics = [
            (axes[0, 0], "ari", "Adjusted Rand Index"),
            (axes[0, 1], "nmi", "Normalized Mutual Information"),
            (axes[1, 0], "clustering_time", "Clustering Time (s)")
        ]

        for ax, metric, title in metrics:

            for i, graph in enumerate(graphs):

                values = []

                for algorithm in algorithms:

                    measurements = [
                        float(row[metric])
                        for row in group
                        if graph_label(row) == graph
                        and row["algorithm"] == algorithm
                    ]

                    values.append(
                        mean(measurements)
                        if measurements
                        else np.nan
                    )

                offset = (i - (len(graphs) - 1) / 2) * width

                ax.bar(
                    x + offset,
                    values,
                    width,
                    label=graph
                )

            ax.set_title(title)
            ax.set_xticks(x)
            ax.set_xticklabels(algorithms, rotation=15)
            ax.legend()
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.25)

        # Graph construction runtime
        ax = axes[1, 1]

        graph_times = [
            mean(
                float(row["graph_time"])
                for row in group
                if graph_label(row) == graph
            )
            for graph in graphs
        ]

        ax.bar(graphs, graph_times)

        ax.set_title("Graph Construction Time (s)")
        ax.tick_params(axis="x", labelrotation=15)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)

        # Save figure
        output_path = RESULTS_DIR / (
            f"benchmark_{samples}_{dimensions}_{weight_label}.png"
        )

        fig.savefig(output_path, dpi=200)
        plt.close(fig)

        output_paths.append(output_path)

    return output_paths


# -------------------- Run plotting --------------------

if __name__ == "__main__":

    for plot_path in plot_results():
        print(f"Plot saved to: {plot_path}")