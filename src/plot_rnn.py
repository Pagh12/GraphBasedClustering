import csv
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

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

CLUSTERING_METRICS = ["ami", "nmi", "clusters_found", "clustering_time"]
GRAPH_METRICS = ["graph_time", "graph_peak_memory_mib", "average_degree", "isolated_fraction",
                 "edge_recall", "candidate_pairs"]

NAMES = {"louvain": "Louvain", "spectral_lcc": "Spectral", "rnn": "exact rNN", "lsh_rnn": "LSH rNN"}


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


def plot_results(csv_path):

    rows = [r for r in csv.DictReader(open(csv_path)) if r.get("step", "cluster") == "cluster"]

    for name, spec in PLOTS.items():
        by_metric = defaultdict(list)
        for row in rows:
            if row.get("experiment") in spec["experiments"]:
                by_metric[row["metric"]].append(row)

        for metric, group in by_metric.items():
            stem = RESULTS_DIR / f"rnn_{name}_{re.sub('[^a-z0-9]+', '_', metric)}"
            plot_figure(group, spec, CLUSTERING_METRICS, True, f"{name} | {metric} | clustering",
                        f"{stem}_clustering.png")
            plot_figure(group, spec, GRAPH_METRICS + spec.get("extra", []), False, f"{name} | {metric} | graph construction",
                        f"{stem}_graph.png")


if __name__ == "__main__":
    plot_results(sys.argv[1] if len(sys.argv) > 1 else RESULTS_DIR / "rnn_benchmark.csv")
