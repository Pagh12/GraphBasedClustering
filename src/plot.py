import csv
import re

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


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


# -------------------- Labels and settings --------------------

def graph_label(row):

    if row["graph_method"] == "rnn":
        return f"rNN (r={row['radius']})"

    return f"kNN (k={row['k']})"


def search_label(row):

    return (row.get("search") or "exact").lower()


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


# -------------------- Statistics --------------------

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

        # Graph measurements are shared by all clustering
        # algorithms, so count each seed only once.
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
    graph_only=False,
    color=None,
    linestyle="-"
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
        label=label,
        color=color,
        linestyle=linestyle
    )


# -------------------- Save a figure --------------------

def save_figure(fig, filename):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / filename

    fig.savefig(path, dpi=200)

    plt.close(fig)

    return path


# -------------------- Clustering comparisons --------------------

def plot_clustering_results(
    rows,
    experiment,
    x_key,
    x_label
):

    output_paths = []

    graph_groups = defaultdict(list)

    # Group by graph construction method,
    # NOT by exact or LSH search.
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

    colors = {
        "spectral": "tab:blue",
        "louvain": "tab:green"
    }

    for graph, graph_rows in graph_groups.items():

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(13, 9),
            constrained_layout=True
        )

        fig.suptitle(
            f"{experiment.replace('_', ' ').title()} | {graph}",
            fontsize=16
        )

        combinations = sorted({
            (row["algorithm"], search_label(row))
            for row in graph_rows
        })

        for ax, (metric, title) in zip(
            axes.flat, metrics
        ):

            for algorithm, search in combinations:

                selected = [
                    row for row in graph_rows
                    if row["algorithm"] == algorithm
                    and search_label(row) == search
                ]

                plot_series(
                    ax,
                    selected,
                    metric,
                    x_key,
                    f"{algorithm.title()} - {search.upper()}",
                    color=colors.get(algorithm),
                    linestyle="--" if search == "lsh" else "-"
                )

            ax.set_title(title)

            configure_axis(ax, x_key, x_label)

            ax.legend()

        safe_graph = re.sub(
            r"[^a-zA-Z0-9]+",
            "_",
            graph
        ).strip("_").lower()

        path = save_figure(
            fig,
            f"{experiment}_{safe_graph}_clustering.png"
        )

        output_paths.append(path)

    return output_paths


# -------------------- Graph construction comparisons --------------------

def plot_graph_results(
    rows,
    experiment,
    x_key,
    x_label
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        constrained_layout=True
    )

    fig.suptitle(
        f"{experiment.replace('_', ' ').title()} | Graph Construction",
        fontsize=16
    )

    metrics = [
        ("graph_time", "Graph Construction Runtime (s)"),
        ("graph_peak_memory_mib", "Graph Peak Memory (MiB)"),
        ("average_degree", "Average Graph Degree"),
        ("pca_time", "PCA Preprocessing Runtime (s)")
    ]

    combinations = sorted({
        (graph_label(row), search_label(row))
        for row in rows
    })

    colors = {
        "knn": "tab:blue",
        "rnn": "tab:orange"
    }

    for ax, (metric, title) in zip(
        axes.flat, metrics
    ):

        for graph, search in combinations:

            selected = [
                row for row in rows
                if graph_label(row) == graph
                and search_label(row) == search
            ]

            plot_series(
                ax,
                selected,
                metric,
                x_key,
                f"{graph} - {search.upper()}",
                graph_only=True,
                color=colors.get(selected[0]["graph_method"]),
                linestyle="--" if search == "lsh" else "-"
            )

        ax.set_title(title)

        configure_axis(ax, x_key, x_label)

        ax.legend()

    return save_figure(
        fig,
        f"{experiment}_graph_construction.png"
    )


# -------------------- Pair exact and LSH results --------------------

def compare_search_methods(
    rows,
    metric,
    x_key,
    comparison
):

    pairs = defaultdict(dict)

    for row in rows:

        if row.get(metric) in (None, ""):
            continue

        key = (
            x_value(row, x_key),
            row["seed"]
        )

        pairs[key][search_label(row)] = float(row[metric])

    grouped = defaultdict(list)

    for (x, seed), values in pairs.items():

        if "exact" not in values or "lsh" not in values:
            continue

        exact = values["exact"]
        lsh = values["lsh"]

        if comparison == "speedup":

            if lsh <= 0:
                continue

            value = exact / lsh

        elif comparison == "difference":

            value = lsh - exact

        else:

            raise ValueError("Unknown comparison")

        grouped[x].append(value)

    x_values = []
    averages = []
    deviations = []

    for x, values in sorted(grouped.items()):

        x_values.append(x)
        averages.append(mean(values))

        deviations.append(
            stdev(values) if len(values) > 1 else 0
        )

    return x_values, averages, deviations


# -------------------- LSH speedup and quality difference --------------------

def plot_lsh_comparison(
    rows,
    experiment,
    x_key,
    x_label
):

    graphs = sorted({
        graph_label(row)
        for row in rows
    })

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9),
        constrained_layout=True
    )

    fig.suptitle(
        f"{experiment.replace('_', ' ').title()} | LSH vs Exact",
        fontsize=16
    )

    metrics = [
        ("graph_time", "Graph Construction Speedup", "speedup"),
        (
            "graph_peak_memory_mib",
            "Peak Memory Difference (MiB)",
            "difference"
        ),
        ("ari", "ARI Difference", "difference"),
        ("nmi", "NMI Difference", "difference")
    ]

    has_data = False

    for ax, (metric, title, comparison) in zip(
        axes.flat,
        metrics
    ):

        for graph in graphs:

            graph_rows = [
                row for row in rows
                if graph_label(row) == graph
            ]

            # ARI and NMI must be compared separately
            # for each clustering algorithm.
            if metric in ("ari", "nmi"):

                algorithms = sorted({
                    row["algorithm"]
                    for row in graph_rows
                })

            else:

                algorithms = [None]

            for algorithm in algorithms:

                selected = [
                    row for row in graph_rows
                    if algorithm is None
                    or row["algorithm"] == algorithm
                ]

                x, averages, deviations = compare_search_methods(
                    selected,
                    metric,
                    x_key,
                    comparison
                )

                if not x:
                    continue

                has_data = True

                label = graph

                if algorithm is not None:

                    label += f" - {algorithm.title()}"

                ax.errorbar(
                    x,
                    averages,
                    yerr=deviations,
                    marker="o",
                    capsize=3,
                    label=label
                )

        # Reference line:
        # Speedup = 1 means equal runtime.
        # Difference = 0 means no difference.

        reference = 1 if comparison == "speedup" else 0

        ax.axhline(
            reference,
            color="black",
            linestyle=":",
            alpha=0.6
        )

        ax.set_title(title)

        configure_axis(ax, x_key, x_label)

        if comparison == "speedup":
            ax.set_ylabel("Exact / LSH")
        else:
            ax.set_ylabel("LSH - Exact")

        handles, labels = ax.get_legend_handles_labels()

        if handles:
            ax.legend()

    # Skip experiments without matching exact and LSH results.
    if not has_data:

        plt.close(fig)

        return None

    return save_figure(
        fig,
        f"{experiment}_lsh_comparison.png"
    )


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

        raise ValueError("Missing experiment column")

    experiments = defaultdict(list)

    for row in rows:

        experiments[row["experiment"]].append(row)

    output_paths = []

    for experiment, group in experiments.items():

        x_key, x_label = experiment_settings(
            experiment
        )

        # Compare clustering algorithms and search methods
        clustering_paths = plot_clustering_results(
            group,
            experiment,
            x_key,
            x_label
        )

        output_paths.extend(clustering_paths)

        # Compare graph construction performance
        graph_path = plot_graph_results(
            group,
            experiment,
            x_key,
            x_label
        )

        output_paths.append(graph_path)

        # Compare LSH directly against exact search
        comparison_path = plot_lsh_comparison(
            group,
            experiment,
            x_key,
            x_label
        )

        if comparison_path is not None:

            output_paths.append(comparison_path)

    return output_paths


# -------------------- Run plotting --------------------

if __name__ == "__main__":

    for plot_path in plot_results():

        print(f"Plot saved to: {plot_path}")