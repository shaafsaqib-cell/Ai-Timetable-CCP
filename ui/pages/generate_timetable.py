"""Run the real GA or SA backend with live progress and saved outputs."""

from pathlib import Path

import streamlit as st

from algorithms.genetic_algorithm import (
    GeneticAlgorithmConfig,
    NoFeasibleTimetableError,
    run_genetic_algorithm,
)
from algorithms.simulated_annealing import (
    SimulatedAnnealingConfig,
    run_simulated_annealing,
)
from ui.components import page_header
from ui.state import OUTPUT_DIRECTORY, get_active_dataset, get_algorithm_runs, save_algorithm_run


def _show_result(label: str, result: object) -> None:
    """Display the active session's latest result and its convergence plot."""
    st.success(f"{label} timetable is ready and passed hard validation.")
    metrics = st.columns(3)
    metrics[0].metric("Soft cost", f"{result.best_cost:,.2f}")
    metrics[1].metric("Runtime", f"{result.runtime_seconds:.2f} s")
    metrics[2].metric("Meetings", len(result.best_timetable.assignments))
    graph_path = Path(result.output_directory) / ("ga_convergence.png" if label == "Genetic Algorithm" else "sa_convergence.png")
    if graph_path.is_file():
        st.image(str(graph_path), caption=f"{label} convergence · lower soft cost is better", use_container_width=True)
    st.caption(f"Result files saved in `{result.output_directory}`.")


def render() -> None:
    """Configure, execute, and show a real timetable-generation run."""
    page_header("Generate timetable", "Choose a search method, tune its controls, and generate a validated schedule.")
    try:
        dataset = get_active_dataset()
    except ValueError as error:
        st.error(str(error))
        st.info("Fix the CSV data on **Dataset Management** before running an algorithm.")
        return

    algorithm = st.selectbox("Scheduling algorithm", ["Genetic Algorithm", "Simulated Annealing"])
    config = None
    if algorithm == "Genetic Algorithm":
        st.subheader("Genetic Algorithm settings")
        first, second, third = st.columns(3)
        population_size = first.number_input("Population size", 2, 80, 30, 1)
        generations = second.number_input("Generations", 0, 500, 100, 1)
        selection_pressure = third.number_input("Selection pressure · tournament size", 1, 20, 3, 1)
        first, second, third = st.columns(3)
        mutation_rate = first.slider("Mutation rate", 0.0, 1.0, 0.08, 0.01)
        crossover_rate = second.slider("Crossover rate", 0.0, 1.0, 0.85, 0.01)
        elitism_count = third.number_input("Elite candidates", 0, int(population_size) - 1, min(2, int(population_size) - 1), 1)
        repair_attempts = st.number_input("Repair attempts per candidate", 1, 100, 30, 1)
        early_stop = st.checkbox("Stop after several generations without improvement")
        patience = st.number_input("No-improvement patience", 1, 100, 20, 1, disabled=not early_stop)
        random_seed = st.number_input("Random seed", 0, 2_147_483_647, 7, 1)
        config = GeneticAlgorithmConfig(
            population_size=int(population_size),
            generations=int(generations),
            mutation_rate=mutation_rate,
            crossover_rate=crossover_rate,
            selection_pressure=int(selection_pressure),
            elitism_count=int(elitism_count),
            repair_attempts=int(repair_attempts),
            early_stopping_patience=int(patience) if early_stop else None,
            random_seed=int(random_seed),
        )
    else:
        st.subheader("Simulated Annealing settings")
        first, second, third = st.columns(3)
        initial_temperature = first.number_input("Initial temperature", min_value=0.1, value=10.0, step=1.0)
        cooling_rate = second.slider("Cooling rate", 0.5, 0.999, 0.9, 0.001)
        minimum_maximum = max(0.001, float(initial_temperature) - 0.001)
        minimum_temperature = third.number_input(
            "Minimum temperature",
            min_value=0.001,
            max_value=minimum_maximum,
            value=min(0.05, minimum_maximum),
            step=0.01,
            format="%.3f",
        )
        first, second, third = st.columns(3)
        iterations_per_temperature = first.number_input("Iterations per temperature", 1, 500, 10, 1)
        max_temperature_steps = second.number_input("Maximum temperature steps", 1, 1000, 200, 1)
        repair_attempts = third.number_input("Repair attempts", 1, 100, 12, 1)
        neighbor_attempts = st.number_input("Neighbor proposals per iteration", 1, 30, 3, 1)
        random_seed = st.number_input("Random seed", 0, 2_147_483_647, 7, 1)
        config = SimulatedAnnealingConfig(
            initial_temperature=float(initial_temperature),
            cooling_rate=float(cooling_rate),
            minimum_temperature=float(minimum_temperature),
            iterations_per_temperature=int(iterations_per_temperature),
            max_temperature_steps=int(max_temperature_steps),
            repair_attempts=int(repair_attempts),
            neighbor_attempts=int(neighbor_attempts),
            random_seed=int(random_seed),
        )
    st.caption("Both methods use the same hard validator and weighted soft-cost objective. Hard-invalid schedules are never returned.")
    if st.button("Generate timetable", type="primary", use_container_width=True):
        progress = st.progress(0.0, text="Preparing a feasible starting timetable…")
        status = st.empty()

        def update_progress(completed: int, total: int, best_cost: float) -> None:
            ratio = 1.0 if total == 0 else min(1.0, completed / total)
            progress.progress(ratio, text=f"{algorithm}: {completed:,} / {total:,}")
            status.caption(f"Best feasible soft cost so far: {best_cost:,.2f}")

        try:
            if algorithm == "Genetic Algorithm":
                result = run_genetic_algorithm(
                    dataset,
                    config,
                    output_directory=OUTPUT_DIRECTORY,
                    progress_callback=update_progress,
                )
            else:
                result = run_simulated_annealing(
                    dataset,
                    config,
                    output_directory=OUTPUT_DIRECTORY,
                    progress_callback=update_progress,
                )
            save_algorithm_run(algorithm, result)
            st.session_state.last_generated_algorithm = algorithm
            st.rerun()
        except (NoFeasibleTimetableError, ValueError, RuntimeError) as error:
            progress.empty()
            st.error(f"Timetable generation could not finish: {error}")

    previous = get_algorithm_runs().get(algorithm)
    if previous is not None:
        st.divider()
        _show_result(algorithm, previous)
