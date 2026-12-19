from src.pipeline import run_pipeline


def main():

    sample_sizes = [1000]

    graph_configs = [
        {
            "graph_method": "knn",
            "k": 20,
            "radius": None
        },
        {
            "graph_method": "mutual_knn",
            "k": 50,
            "radius": None
        },
        {
            "graph_method": "rnn",
            "k": None,
            "radius": 7.0
        }
    ]

    algorithms = [
        "spectral",
        "louvain",
        "label_propagation",
        "mst"
    ]

    for n_samples in sample_sizes:

        for graph_config in graph_configs:

            results = run_pipeline(
                n_samples=n_samples,
                n_clusters=10,
                weighted=True,
                seed=42,
                algorithms=algorithms,
                **graph_config
            )

            for result in results:

                print(
                    f"\n--- {result['graph_method']} + "
                    f"{result['algorithm']} ---"
                )

                for name, value in result.items():
                    print(f"{name}: {value}")


if __name__ == "__main__":
    main()