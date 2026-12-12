"""A from-scratch Simulated Annealing timetable optimizer."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from algorithms.chromosome import (
    Chromosome,
    ScheduledClassGene,
    chromosome_to_timetable,
    clone_chromosome,
)
from algorithms.genetic_algorithm import (
    NoFeasibleTimetableError,
    GenePlacement,
    get_valid_placements_for_gene,
    initialize_population,
    repair_chromosome,
)
from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalty
from data.loader import UniversityDataset, fingerprint_dataset
from evaluation.fitness import assert_timetable_is_feasible
from models.timetable import Timetable


@dataclass
class SimulatedAnnealingConfig:
    """Controls for temperature, cooling, neighborhood search, and stopping."""

    initial_temperature: float = 10.0
    cooling_rate: float = 0.9
    minimum_temperature: float = 0.05
    iterations_per_temperature: int = 10
    max_temperature_steps: int = 200
    max_iterations: int | None = None
    repair_attempts: int = 12
    neighbor_attempts: int = 3
    random_seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the controls before starting a search."""
        if not math.isfinite(self.initial_temperature) or self.initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive.")
        if not math.isfinite(self.cooling_rate) or not 0 < self.cooling_rate < 1:
            raise ValueError("cooling_rate must be greater than 0 and less than 1.")
        if not math.isfinite(self.minimum_temperature) or self.minimum_temperature <= 0:
            raise ValueError("minimum_temperature must be positive.")
        if self.minimum_temperature >= self.initial_temperature:
            raise ValueError("minimum_temperature must be below initial_temperature.")
        for name, value in (
            ("iterations_per_temperature", self.iterations_per_temperature),
            ("max_temperature_steps", self.max_temperature_steps),
            ("repair_attempts", self.repair_attempts),
            ("neighbor_attempts", self.neighbor_attempts),
        ):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive whole number.")
        if self.max_iterations is not None and (
            not isinstance(self.max_iterations, int) or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive whole number when provided.")


@dataclass
class SimulatedAnnealingResult:
    """Best feasible timetable, histories, and runtime information."""

    best_timetable: Timetable
    best_cost: float
    iteration_history: list[dict[str, float | int | str | bool]]
    cost_history: list[dict[str, float | int]]
    runtime_seconds: float
    iterations_completed: int
    accepted_moves: int
    objective_evaluations: int
    dataset_fingerprint: str
    config: SimulatedAnnealingConfig
    output_directory: Path


def _placement_for(gene: ScheduledClassGene) -> GenePlacement:
    """Return the resource and time portion of a gene."""
    return GenePlacement(gene.teacher_id, gene.room_id, gene.day, gene.start_period)


def _replace_time(
    gene: ScheduledClassGene, *, day: str, start_period: int
) -> ScheduledClassGene:
    """Move a gene while keeping its teacher and room unchanged."""
    return gene.with_placement(
        teacher_id=gene.teacher_id,
        room_id=gene.room_id,
        day=day,
        start_period=start_period,
    )


def _propose_reassignment(
    chromosome: Chromosome, dataset: UniversityDataset, rng: random.Random
) -> tuple[Chromosome, str] | None:
    """Choose another allowed teacher, room, or time for one class meeting."""
    if not chromosome:
        return None
    indices = list(range(len(chromosome)))
    rng.shuffle(indices)
    for index in indices:
        gene = chromosome[index]
        alternatives = [
            placement
            for placement in get_valid_placements_for_gene(gene, dataset)
            if placement != _placement_for(gene)
        ]
        if not alternatives:
            continue
        choice = rng.choice(alternatives)
        neighbor = clone_chromosome(chromosome)
        neighbor[index] = gene.with_placement(
            teacher_id=choice.teacher_id,
            room_id=choice.room_id,
            day=choice.day,
            start_period=choice.start_period,
        )
        return neighbor, "reassignment"
    return None


def _propose_swap(
    chromosome: Chromosome, rng: random.Random
) -> tuple[Chromosome, str] | None:
    """Swap the weekday and start period of two different class meetings."""
    if len(chromosome) < 2:
        return None
    first_index, second_index = rng.sample(range(len(chromosome)), 2)
    first = chromosome[first_index]
    second = chromosome[second_index]
    if (first.day, first.start_period) == (second.day, second.start_period):
        return None

    neighbor = clone_chromosome(chromosome)
    neighbor[first_index] = _replace_time(
        first, day=second.day, start_period=second.start_period
    )
    neighbor[second_index] = _replace_time(
        second, day=first.day, start_period=first.start_period
    )
    return neighbor, "swap"


def generate_neighbor(
    chromosome: Chromosome,
    dataset: UniversityDataset,
    rng: random.Random | None = None,
    *,
    operation: str | None = None,
    repair_attempts: int = 30,
    neighbor_attempts: int = 8,
) -> tuple[Chromosome, str] | None:
    """Create a nearby feasible chromosome using a swap or reassignment.

    The proposed move is repaired with the GA's shared greedy repair function.
    If repair cannot produce a feasible neighbor, this function returns None;
    callers then leave the current SA state unchanged for that iteration.
    """
    if operation not in {None, "swap", "reassignment"}:
        raise ValueError("operation must be 'swap', 'reassignment', or None.")
    randomizer = rng or random.Random()
    operations = [operation] if operation else ["swap", "reassignment"]
    for _ in range(neighbor_attempts):
        selected_operation = randomizer.choice(operations) if operation is None else operation
        proposed = (
            _propose_swap(chromosome, randomizer)
            if selected_operation == "swap"
            else _propose_reassignment(chromosome, dataset, randomizer)
        )
        if proposed is None:
            continue
        proposed_chromosome, operation_name = proposed
        repaired = repair_chromosome(
            proposed_chromosome,
            dataset,
            randomizer,
            max_attempts=repair_attempts,
        )
        if repaired is None or repaired == chromosome:
            continue
        # Repair promises feasibility, and this second check protects the SA
        # acceptance loop if a future repair implementation changes.
        if find_all_hard_violations(chromosome_to_timetable(repaired), dataset):
            continue
        return repaired, operation_name
    return None


def acceptance_probability(delta: float, temperature: float) -> float:
    """Return exp(-delta / temperature) for a worse candidate move."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if delta <= 0:
        return 1.0
    return math.exp(-delta / temperature)


def _soft_cost(chromosome: Chromosome, dataset: UniversityDataset) -> float:
    """Use the same weighted soft objective as the Genetic Algorithm."""
    return calculate_soft_penalty(chromosome_to_timetable(chromosome), dataset)


def plot_convergence(
    cost_history: list[dict[str, float | int]], output_path: str | Path
) -> Path:
    """Save the best-soft-cost convergence chart as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    iterations = [int(row["iteration"]) for row in cost_history]
    best_costs = [float(row["best_cost"]) for row in cost_history]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(iterations, best_costs, color="#059669", linewidth=1.8)
    axis.set_title("Simulated Annealing Convergence")
    axis.set_xlabel("Iteration")
    axis.set_ylabel("Best soft cost (lower is better)")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def save_simulated_annealing_result(
    timetable: Timetable,
    iteration_history: list[dict[str, float | int | str | bool]],
    cost_history: list[dict[str, float | int]],
    config: SimulatedAnnealingConfig,
    best_cost: float,
    runtime_seconds: float,
    dataset_hash: str,
    objective_evaluations: int,
    output_directory: str | Path = "outputs",
) -> Path:
    """Save SA schedule, iteration and cost histories, runtime, and chart."""
    destination = Path(output_directory)
    destination.mkdir(parents=True, exist_ok=True)
    assignments = pd.DataFrame([
        {
            "course_id": item.course_id,
            "section_id": item.section_id,
            "teacher_id": item.teacher_id,
            "room_id": item.room_id,
            "day": item.day,
            "start_period": item.start_period,
            "duration": item.duration,
        }
        for item in timetable.assignments
    ])
    assignments.to_csv(destination / "sa_best_timetable.csv", index=False)
    pd.DataFrame(iteration_history).to_csv(destination / "sa_iteration_history.csv", index=False)
    pd.DataFrame(cost_history).to_csv(destination / "sa_cost_history.csv", index=False)
    with (destination / "sa_run.json").open("w", encoding="utf-8") as json_file:
        json.dump({
            "best_soft_cost": best_cost,
            "runtime_seconds": runtime_seconds,
            "dataset_fingerprint": dataset_hash,
            "iterations_completed": len(iteration_history),
            "accepted_moves": sum(bool(row["accepted"]) for row in iteration_history),
            "objective_evaluations": objective_evaluations,
            "soft_objective": "constraints.soft_constraints.calculate_soft_penalty",
            "hard_validator": "constraints.hard_constraints.find_all_hard_violations",
            "config": asdict(config),
        }, json_file, indent=2)
    plot_convergence(cost_history, destination / "sa_convergence.png")
    return destination


def run_simulated_annealing(
    dataset: UniversityDataset,
    config: SimulatedAnnealingConfig | None = None,
    *,
    output_directory: str | Path = "outputs",
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> SimulatedAnnealingResult:
    """Search for a low-penalty feasible timetable with simulated annealing."""
    settings = config or SimulatedAnnealingConfig()
    randomizer = random.Random(settings.random_seed)
    start_time = time.perf_counter()
    dataset_hash = fingerprint_dataset(dataset)

    try:
        current = initialize_population(
            dataset,
            1,
            randomizer,
            repair_attempts=settings.repair_attempts,
        )[0]
    except NoFeasibleTimetableError:
        raise

    current_cost = _soft_cost(current, dataset)
    objective_evaluations = 1
    best = clone_chromosome(current)
    best_cost = current_cost
    temperature = settings.initial_temperature
    temperature_step = 0
    iteration = 0
    accepted_moves = 0
    iteration_history: list[dict[str, float | int | str | bool]] = []
    cost_history: list[dict[str, float | int]] = [{
        "iteration": 0,
        "temperature": temperature,
        "current_cost": current_cost,
        "best_cost": best_cost,
        "objective_evaluations": objective_evaluations,
    }]
    estimated_temperature_steps = 0
    estimated_temperature = settings.initial_temperature
    while (
        estimated_temperature > settings.minimum_temperature
        and estimated_temperature_steps < settings.max_temperature_steps
    ):
        estimated_temperature_steps += 1
        estimated_temperature *= settings.cooling_rate
    estimated_iterations = estimated_temperature_steps * settings.iterations_per_temperature
    if settings.max_iterations is not None:
        estimated_iterations = min(estimated_iterations, settings.max_iterations)
    if progress_callback is not None:
        progress_callback(0, estimated_iterations, best_cost)

    while (
        temperature > settings.minimum_temperature
        and temperature_step < settings.max_temperature_steps
        and (settings.max_iterations is None or iteration < settings.max_iterations)
    ):
        temperature_step += 1
        for _ in range(settings.iterations_per_temperature):
            if settings.max_iterations is not None and iteration >= settings.max_iterations:
                break
            iteration += 1
            before_cost = current_cost
            neighbor = generate_neighbor(
                current,
                dataset,
                randomizer,
                repair_attempts=settings.repair_attempts,
                neighbor_attempts=settings.neighbor_attempts,
            )
            operation_name = "none"
            delta = 0.0
            probability = 0.0
            accepted = False

            if neighbor is not None:
                candidate, operation_name = neighbor
                candidate_timetable = chromosome_to_timetable(candidate)
                violations = find_all_hard_violations(candidate_timetable, dataset)
                if not violations:
                    candidate_cost = _soft_cost(candidate, dataset)
                    objective_evaluations += 1
                    delta = candidate_cost - current_cost
                    probability = acceptance_probability(delta, temperature)
                    accepted = delta <= 0 or randomizer.random() < probability
                    if accepted:
                        current = candidate
                        current_cost = candidate_cost
                        accepted_moves += 1
                    if candidate_cost < best_cost:
                        best = clone_chromosome(candidate)
                        best_cost = candidate_cost

            iteration_history.append({
                "iteration": iteration,
                "temperature_step": temperature_step,
                "temperature": temperature,
                "operation": operation_name,
                "delta": delta,
                "acceptance_probability": probability,
                "accepted": accepted,
                "cost_before": before_cost,
                "current_cost": current_cost,
                "best_cost": best_cost,
                "objective_evaluations": objective_evaluations,
            })
            cost_history.append({
                "iteration": iteration,
                "temperature": temperature,
                "current_cost": current_cost,
                "best_cost": best_cost,
            })
            if progress_callback is not None:
                progress_callback(iteration, estimated_iterations, best_cost)

        temperature *= settings.cooling_rate

    best_timetable = chromosome_to_timetable(best)
    assert_timetable_is_feasible(best_timetable, dataset)
    runtime_seconds = time.perf_counter() - start_time
    output_path = save_simulated_annealing_result(
        best_timetable,
        iteration_history,
        cost_history,
        settings,
        best_cost,
        runtime_seconds,
        dataset_hash,
        objective_evaluations,
        output_directory,
    )
    return SimulatedAnnealingResult(
        best_timetable=best_timetable,
        best_cost=best_cost,
        iteration_history=iteration_history,
        cost_history=cost_history,
        runtime_seconds=runtime_seconds,
        iterations_completed=iteration,
        accepted_moves=accepted_moves,
        objective_evaluations=objective_evaluations,
        dataset_fingerprint=dataset_hash,
        config=settings,
        output_directory=output_path,
    )


def generate_with_simulated_annealing(
    dataset: UniversityDataset,
    config: SimulatedAnnealingConfig | None = None,
    *,
    output_directory: str | Path = "outputs",
) -> Timetable:
    """Convenience API returning just the best hard-valid SA timetable."""
    return run_simulated_annealing(
        dataset, config, output_directory=output_directory
    ).best_timetable
