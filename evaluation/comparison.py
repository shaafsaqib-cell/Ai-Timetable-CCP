"""Helpers for comparing algorithm runs using shared metrics."""


def compare_run_metrics(
    genetic_algorithm_metrics: dict[str, float],
    simulated_annealing_metrics: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Group the metrics from GA and SA runs for display or export."""
    return {
        "Genetic Algorithm": genetic_algorithm_metrics,
        "Simulated Annealing": simulated_annealing_metrics,
    }
