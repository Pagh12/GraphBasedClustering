import csv
import re

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker
import sys



RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


# -------------------- Save results --------------------

def save_results(results, filename):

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


# ==================== Report figures ====================

GRAPH_STYLE = {"rnn": ("#257de0", "-"), "lsh_rnn": ("#257de0", "--"),
               "knn": ("#f47230", "-"), "lsh_knn": ("#f47230", "--")}


def read_rows(name, **match):
    rows = [r for r in csv.DictReader(open(RESULTS_DIR / name)) if r.get("step", "cluster") == "cluster"]
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def series(rows, x, y):
    points = sorted((number(r[x]), number(r[y])) for r in rows if number(r.get(y)) is not None)
    return [p[0] for p in points], [p[1] for p in points]


def size_ticks(ax, sizes):
    ax.set_xscale("log")
    ax.set_xticks(sizes, [f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}k" for n in sizes])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def style_axis(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_report(metric="euclidean"):
    """Two compact figures for the report, from the large and small benchmark CSVs."""
    large = read_rows("large_benchmark.csv", metric=metric, algorithm="louvain") + \
        read_rows("knn_large_benchmark.csv", metric=metric, algorithm="louvain")

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True)
    for method, (color, line) in GRAPH_STYLE.items():
        rows = [r for r in large if r["graph_method"] == method]
        axes[0].plot(*series(rows, "samples", "graph_time"), line, color=color, marker="o", ms=4, lw=1.5,
                     label=NAMES[method])
        axes[1].plot(*series(rows, "samples", "ami"), line, color=color, marker="o", ms=4, lw=1.5)
    for ax in axes:
        size_ticks(ax, [50_000, 250_000, 1_000_000, 8_100_000])
    axes[0].set_yscale("log")
    style_axis(axes[0], "Graph construction", "images (n)", "time (s)")
    style_axis(axes[1], "Quality with Louvain", "images (n)", "AMI")
    fig.legend(loc="outside right center", fontsize=7, frameon=False)
    fig.savefig(RESULTS_DIR / f"report_scalability_{metric}.png", dpi=300)
    plt.close(fig)

    lsh = read_rows("rnn_benchmark.csv", experiment="lsh_and_or", algorithm="louvain") + \
        read_rows("knn_benchmark.csv", experiment="lsh_knn_and_or", algorithm="louvain")
    small = [r for r in read_rows("rnn_benchmark.csv", experiment="sample_scalability", metric=metric) +
             read_rows("knn_benchmark.csv", experiment="knn_sample_scalability", metric=metric)
             if r["graph_method"] in ("rnn", "knn")]

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True)
    for method in ("lsh_rnn", "lsh_knn"):
        for m, marker in (("euclidean", "o"), ("cosine", "^")):
            rows = [r for r in lsh if r["graph_method"] == method and r["metric"] == m]
            axes[0].scatter([number(r["edge_recall"]) for r in rows], [number(r["ami"]) for r in rows],
                            color=GRAPH_STYLE[method][0], marker=marker, s=18,
                            label=f"{NAMES[method]}, {m}")
    for method in ("rnn", "knn"):
        color = GRAPH_STYLE[method][0]
        for algorithm, line in (("louvain", "-"), ("spectral_lcc", ":")):
            rows = [r for r in small if r["graph_method"] == method and r["algorithm"] == algorithm]
            axes[1].plot(*series(rows, "samples", "clustering_time"), line, color=color, marker="o", ms=4, lw=1.5,
                         label=f"{NAMES[method]}, {NAMES[algorithm]}")
    size_ticks(axes[1], [5_000, 10_000, 25_000, 50_000])
    axes[1].set_yscale("log")
    style_axis(axes[0], "LSH recall and quality (n = 10,000)", "edge recall", "AMI (Louvain)")
    style_axis(axes[1], f"Clustering time ({metric})", "images (n)", "time (s)")
    axes[0].legend(fontsize=6, frameon=False, loc="lower right")
    axes[1].legend(fontsize=6, frameon=False, loc="upper left")
    fig.savefig(RESULTS_DIR / "report_lsh_and_clustering.png", dpi=300)
    plt.close(fig)

    print(f"Report figures saved in: {RESULTS_DIR}")


# -------------------- Run plotting --------------------

if __name__ == "__main__":

    if len(sys.argv) > 1 and sys.argv[1] == "rnn":
        plot_experiments(sys.argv[2] if len(sys.argv) > 2 else RESULTS_DIR / "rnn_benchmark.csv")

    elif len(sys.argv) > 1 and sys.argv[1] == "knn":
        plot_experiments(sys.argv[2] if len(sys.argv) > 2 else RESULTS_DIR / "knn_benchmark.csv",
                         KNN_PLOTS, "knn")

    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        plot_report()

    else:
        sys.exit("usage: python -m src.plot {rnn|knn} [results.csv] | report")
