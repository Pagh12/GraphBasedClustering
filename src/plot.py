import csv
import re

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import sys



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

    return f"kNN (k={row['k']})"


# -------------------- Experiment settings --------------------

def experiment_settings(experiment):

    if experiment == "sample_scalability":
        return "samples", "Number of samples"

    if experiment == "dimension_scalability":
        return "dimensions", "Number of features"

    if experiment == "weight_comparison":
        return "weighted", "Graph weighting"

    raise ValueError(f"Unknown experiment: {experiment}")


def x_value(row, x_key):

    if x_key == "weighted":
        return int(row[x_key].lower() == "true")

    return int(row[x_key])


def configure_axis(ax, x_key, x_label):

    ax.set_xlabel(x_label)
    ax.grid(alpha=0.25)

    if x_key == "weighted":

        ax.set_xticks([0, 1])

        ax.set_xticklabels([
            "Unweighted",
            "Weighted"
        ])


# -------------------- Calculate statistics --------------------

def calculate_statistics(
    rows,
    metric,
    x_key,
    graph_only=False
):

    grouped = defaultdict(list)

    for row in rows:

        if row.get(metric) in (None, ""):
            continue

        grouped[x_value(row, x_key)].append(row)

    x_values = []
    averages = []
    deviations = []

    for x, group in sorted(grouped.items()):

        # Graph measurements are shared by all algorithms.
        # Count each seed only once.
        if graph_only:

            unique = {}

            for row in group:

                unique[row["seed"]] = row

            group = list(unique.values())

        values = [
            float(row[metric])
            for row in group
        ]

        x_values.append(x)

        averages.append(mean(values))

        deviations.append(
            stdev(values) if len(values) > 1 else 0
        )

    return x_values, averages, deviations


# -------------------- Plot a series --------------------

def plot_series(
    ax,
    rows,
    metric,
    x_key,
    label,
    graph_only=False
):

    x, averages, deviations = calculate_statistics(
        rows,
        metric,
        x_key,
        graph_only
    )

    if not x:
        return

    ax.errorbar(
        x,
        averages,
        yerr=deviations,
        marker="o",
        capsize=3,
        label=label
    )


# -------------------- Clustering performance --------------------

def plot_clustering_results(
    rows,
    experiment,
    x_key,
    x_label
):

    output_paths = []

    graph_groups = defaultdict(list)

    for row in rows:

        graph_groups[graph_label(row)].append(row)

    metrics = [
        ("ari", "Adjusted Rand Index"),
        ("nmi", "Normalized Mutual Information"),
        ("clustering_time", "Clustering Runtime (s)"),
        (
            "clustering_peak_memory_mib",
            "Clustering Peak Memory (MiB)"
        )
    ]

    for graph, graph_rows in graph_groups.items():

        fig, axes = plt.subplots(
            2, 2,
            figsize=(13, 9),
            constrained_layout=True
        )

        fig.suptitle(
            f"{experiment.replace('_', ' ').title()} | {graph}",
            fontsize=16
        )

        algorithms = list(dict.fromkeys(
            row["algorithm"]
            for row in graph_rows
        ))

        for ax, (metric, title) in zip(
            axes.flat, metrics
        ):

            for algorithm in algorithms:

                algorithm_rows = [
                    row for row in graph_rows
                    if row["algorithm"] == algorithm
                ]

                plot_series(
                    ax,
                    algorithm_rows,
                    metric,
                    x_key,
                    algorithm
                )

            ax.set_title(title)

            configure_axis(ax, x_key, x_label)

            ax.legend()

        safe_graph = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            graph
        ).strip("_").lower()

        output_path = RESULTS_DIR / (
            f"{experiment}_{safe_graph}_clustering.png"
        )

        fig.savefig(output_path, dpi=200)

        plt.close(fig)

        output_paths.append(output_path)

    return output_paths


# -------------------- Graph construction performance --------------------

def plot_graph_results(
    rows,
    experiment,
    x_key,
    x_label
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9),
        constrained_layout=True
    )

    fig.suptitle(
        f"{experiment.replace('_', ' ').title()} | Graph Construction",
        fontsize=16
    )

    metrics = [
        ("graph_time", "Graph Construction Runtime (s)"),
        (
            "graph_peak_memory_mib",
            "Graph Construction Peak Memory (MiB)"
        ),
        ("average_degree", "Average Graph Degree"),
        ("reduction_time", "Dimensionality Reduction Runtime (s)")
    ]

    graphs = list(dict.fromkeys(
        graph_label(row)
        for row in rows
    ))

    for ax, (metric, title) in zip(
        axes.flat, metrics
    ):

        for graph in graphs:

            graph_rows = [
                row for row in rows
                if graph_label(row) == graph
            ]

            plot_series(
                ax,
                graph_rows,
                metric,
                x_key,
                graph,
                graph_only=True
            )

        ax.set_title(title)

        configure_axis(ax, x_key, x_label)

        ax.legend()

    output_path = RESULTS_DIR / (
        f"{experiment}_graph_construction.png"
    )

    fig.savefig(output_path, dpi=200)

    plt.close(fig)

    return output_path


# -------------------- Generate all plots --------------------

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

    if "experiment" not in rows[0]:

        raise ValueError(
            "Run the updated main.py before generating plots"
        )

    experiments = defaultdict(list)

    for row in rows:

        experiments[row["experiment"]].append(row)

    output_paths = []

    for experiment, group in experiments.items():

        x_key, x_label = experiment_settings(
            experiment
        )

        clustering_paths = plot_clustering_results(
            group,
            experiment,
            x_key,
            x_label
        )

        output_paths.extend(clustering_paths)

        graph_path = plot_graph_results(
            group,
            experiment,
            x_key,
            x_label
        )

        output_paths.append(graph_path)

    return output_paths


# ==================== rNN and kNN plots ====================

PLOTS = {
    "radius": {"experiments": ["rnn_radius", "lsh_radius"], "x": "radius",
               "series": "graph_method"},
    "lsh_and_or": {"experiments": ["lsh_and_or"], "x": "lsh_tables",
                   "series": "lsh_hashes"},
    "sample_scalability": {"experiments": ["sample_scalability"], "x": "samples",
                           "series": "graph_method", "log": True},
    "large_scalability": {"experiments": ["large_scalability"], "x": "samples",
                          "series": "graph_method", "log": True,
                          "extra": ["radius", "lsh_hashes", "lsh_tables"]},
}

KNN_PLOTS = {
    "k": {"experiments": ["knn_k", "lsh_knn_k"], "x": "k",
          "series": "graph_method", "extra": ["found_neighbor_fraction"]},
    "lsh_and_or": {"experiments": ["lsh_knn_and_or"], "x": "lsh_tables",
                   "series": "lsh_hashes", "extra": ["found_neighbor_fraction"]},
    "sample_scalability": {"experiments": ["knn_sample_scalability"], "x": "samples",
                           "series": "graph_method", "log": True},
    "large_scalability": {"experiments": ["knn_large_scalability"], "x": "samples",
                          "series": "graph_method", "log": True,
                          "extra": ["lsh_hashes", "lsh_tables"]},
}

CLUSTERING_METRICS = ["ami", "nmi", "clusters_found", "clustering_time"]
GRAPH_METRICS = ["graph_time", "graph_peak_memory_mib", "average_degree", "isolated_fraction",
                 "edge_recall", "candidate_pairs"]

NAMES = {"louvain": "Louvain", "spectral_lcc": "Spectral", "rnn": "exact rNN", "lsh_rnn": "LSH rNN",
         "knn": "exact kNN", "lsh_knn": "LSH kNN"}


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def plot_figure(rows, spec, metrics, by_algorithm, title, path):

    metrics = [m for m in metrics if m != spec["x"] and any(number(r.get(m)) is not None for r in rows)]
    if not metrics:
        return

    groups = defaultdict(list)
    for row in rows:
        series = f"{spec['series']}={row[spec['series']]}" if spec["series"] == "lsh_hashes" \
            else NAMES.get(row[spec["series"]], row[spec["series"]])
        label = f"{NAMES.get(row['algorithm'], row['algorithm'])}, {series}" if by_algorithm else series
        groups[label].append(row)

    fig, axes = plt.subplots((len(metrics) + 1) // 2, 2, figsize=(13, 4.3 * ((len(metrics) + 1) // 2)),
                             constrained_layout=True, squeeze=False)
    fig.suptitle(title, fontsize=15)

    for ax, metric in zip(axes.flat, metrics):
        for label, group in sorted(groups.items()):
            values = defaultdict(dict)
            for row in group:
                x, v = number(row.get(spec["x"])), number(row.get(metric))
                if x is not None and v is not None:
                    values[x][(row["seed"], row["algorithm"]) if by_algorithm else row["seed"]] = v
            if values:
                xs = sorted(values)
                ys = [list(values[x].values()) for x in xs]
                ax.errorbar(xs, [mean(y) for y in ys], yerr=[stdev(y) if len(y) > 1 else 0 for y in ys],
                            marker="o", capsize=3, label=label)

        ax.set_title(metric)
        ax.set_xlabel(spec["x"])
        ax.grid(alpha=0.25)
        if spec.get("log"):
            ax.set_xscale("log")
            if metric.endswith(("_time", "_mib")) or metric == "candidate_pairs":
                ax.set_yscale("log")
        ax.legend(fontsize=8)

    for ax in list(axes.flat)[len(metrics):]:
        ax.set_visible(False)

    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Plot saved to: {path}")


def plot_experiments(csv_path, plots=PLOTS, prefix="rnn"):

    rows = [r for r in csv.DictReader(open(csv_path)) if r.get("step", "cluster") == "cluster"]

    for name, spec in plots.items():
        by_metric = defaultdict(list)
        for row in rows:
            if row.get("experiment") in spec["experiments"]:
                by_metric[row["metric"]].append(row)

        for metric, group in by_metric.items():
            stem = RESULTS_DIR / f"{prefix}_{name}_{re.sub('[^a-z0-9]+', '_', metric)}"
            plot_figure(group, spec, CLUSTERING_METRICS, True, f"{name} | {metric} | clustering",
                        f"{stem}_clustering.png")
            plot_figure(group, spec, GRAPH_METRICS + spec.get("extra", []), False, f"{name} | {metric} | graph construction",
                        f"{stem}_graph.png")


# -------------------- Run plotting --------------------

if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "rnn":
        plot_experiments(sys.argv[2] if len(sys.argv) > 2 else RESULTS_DIR / "rnn_benchmark.csv")

    elif len(sys.argv) > 1 and sys.argv[1] == "knn":
        plot_experiments(sys.argv[2] if len(sys.argv) > 2 else RESULTS_DIR / "knn_benchmark.csv",
                         KNN_PLOTS, "knn")

    else:

        for plot_path in plot_results():

            print(f"Plot saved to: {plot_path}")
