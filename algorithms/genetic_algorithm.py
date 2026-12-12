"""A from-scratch Genetic Algorithm for university timetable scheduling."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from algorithms.chromosome import (
    Chromosome,
    ScheduledClassGene,
    chromosome_to_timetable,
    clone_chromosome,
)
from constraints.hard_constraints import calculate_assignment_hours, find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalty
from data.loader import UniversityDataset, fingerprint_dataset
from evaluation.fitness import assert_timetable_is_feasible
from models.timetable import Assignment, Timetable


class NoFeasibleTimetableError(RuntimeError):
    """Raised when the input data cannot produce a hard-valid timetable."""


@dataclass
class GeneticAlgorithmConfig:
    """User-adjustable controls for a GA run."""

    population_size: int = 30
    generations: int = 100
    mutation_rate: float = 0.08
    crossover_rate: float = 0.85
    selection_pressure: int = 3
    elitism_count: int = 2
    repair_attempts: int = 30
    early_stopping_patience: int | None = None
    random_seed: int | None = None

    def __post_init__(self) -> None:
        """Reject parameter values that would make a run invalid."""
        integer_parameters = {
            "population_size": self.population_size,
            "generations": self.generations,
            "selection_pressure": self.selection_pressure,
            "elitism_count": self.elitism_count,
            "repair_attempts": self.repair_attempts,
        }
        for name, value in integer_parameters.items():
            if not isinstance(value, int):
                raise ValueError(f"{name} must be a whole number.")
        if self.early_stopping_patience is not None and not isinstance(self.early_stopping_patience, int):
            raise ValueError("early_stopping_patience must be a whole number when provided.")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if self.generations < 0:
            raise ValueError("generations cannot be negative.")
        for name, value in (("mutation_rate", self.mutation_rate), ("crossover_rate", self.crossover_rate)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.selection_pressure < 1:
            raise ValueError("selection_pressure must be at least 1.")
        if not 0 <= self.elitism_count < self.population_size:
            raise ValueError("elitism_count must be non-negative and smaller than population_size.")
        if self.repair_attempts < 1:
            raise ValueError("repair_attempts must be at least 1.")
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive when provided.")


@dataclass
class GeneticAlgorithmResult:
    """Best feasible schedule and the per-generation convergence record."""

    best_timetable: Timetable
    best_cost: float
    convergence_history: list[dict[str, float | int]]
    generations_completed: int
    runtime_seconds: float
    objective_evaluations: int
    dataset_fingerprint: str
    config: GeneticAlgorithmConfig
    output_directory: Path


@dataclass(frozen=True)
class GenePlacement:
    """Resource and time values for placing one required class meeting."""

    teacher_id: str
    room_id: str
    day: str
    start_period: int


def _split_ids(value: object) -> list[str]:
    """Read semicolon-separated IDs while preserving their CSV order."""
    if pd.isna(value) or not str(value).strip():
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def _row_by_id(frame: pd.DataFrame, column: str, value: str) -> pd.Series | None:
    """Find a dataset record by ID."""
    matches = frame.loc[frame[column].astype(str).str.strip().eq(str(value).strip())]
    return None if matches.empty else matches.iloc[0]


def _requires_consecutive_lab(course: pd.Series) -> bool:
    """Return whether this lab should be a single consecutive block."""
    if str(course["course_type"]).strip().lower() != "lab":
        return False
    try:
        if float(course["credit_hours"]) == 3:
            return True
    except (KeyError, TypeError, ValueError):
        pass
    if "requires_consecutive_periods" not in course.index:
        return False
    return str(course["requires_consecutive_periods"]).strip().lower() in {"true", "1", "yes"}


def build_gene_template(dataset: UniversityDataset) -> Chromosome:
    """Create fixed meeting genes for every enrolled course offering.

    Ordinary courses get one duration-one gene per weekly contact period.
    Labs marked as consecutive get one multi-period gene, which makes a lab
    block indivisible during crossover and mutation.
    """
    genes: Chromosome = []
    for _, section in dataset.sections.iterrows():
        section_id = str(section["section_id"])
        for course_id in _split_ids(section["enrolled_courses"]):
            course = _row_by_id(dataset.courses, "course_id", course_id)
            if course is None:
                raise ValueError(f"Section '{section_id}' references unknown course '{course_id}'.")
            try:
                contact_hours = float(course["weekly_contact_hours"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Course '{course_id}' has invalid weekly_contact_hours.") from error
            if contact_hours < 1 or not contact_hours.is_integer():
                raise ValueError(f"Course '{course_id}' weekly_contact_hours must be a positive whole number.")

            teachers = [
                str(row.teacher_id)
                for row in dataset.teachers.itertuples()
                if course_id in _split_ids(row.assigned_courses)
            ]
            rooms = [
                row
                for _, row in dataset.rooms.iterrows()
                if str(row["room_type"]).strip().lower()
                == str(course["course_type"]).strip().lower()
                and float(row["room_capacity"]) >= float(section["student_count"])
            ]
            if not teachers:
                raise NoFeasibleTimetableError(f"No teacher is assigned to course '{course_id}'.")
            if not rooms:
                raise NoFeasibleTimetableError(
                    f"No {course['course_type']} room can hold section '{section_id}' for course '{course_id}'."
                )

            duration = int(contact_hours) if _requires_consecutive_lab(course) else 1
            meeting_count = 1 if _requires_consecutive_lab(course) else int(contact_hours)
            for meeting_number in range(1, meeting_count + 1):
                genes.append(ScheduledClassGene(
                    course_id=course_id,
                    section_id=section_id,
                    meeting_number=meeting_number,
                    teacher_id=teachers[0],
                    room_id=str(rooms[0]["room_id"]),
                    day="Monday",
                    start_period=1,
                    duration=duration,
                ))
    return genes


def _eligible_resource_ids(
    gene: ScheduledClassGene, dataset: UniversityDataset
) -> tuple[list[str], list[str]]:
    """Return assigned teachers and compatible, large-enough rooms."""
    course = _row_by_id(dataset.courses, "course_id", gene.course_id)
    section = _row_by_id(dataset.sections, "section_id", gene.section_id)
    if course is None or section is None:
        return [], []
    teachers = [
        str(row.teacher_id)
        for row in dataset.teachers.itertuples()
        if gene.course_id in _split_ids(row.assigned_courses)
    ]
    try:
        needed_capacity = float(section["student_count"])
    except (TypeError, ValueError):
        return teachers, []
    rooms = []
    for _, room in dataset.rooms.iterrows():
        if str(room["room_type"]).strip().lower() != str(course["course_type"]).strip().lower():
            continue
        try:
            if float(room["room_capacity"]) >= needed_capacity:
                rooms.append(str(room["room_id"]))
        except (TypeError, ValueError):
            continue
    return teachers, rooms


def _slot_map(dataset: UniversityDataset) -> dict[tuple[str, int], pd.Series]:
    """Map each weekday and period to its time-slot row."""
    slots: dict[tuple[str, int], pd.Series] = {}
    for _, row in dataset.time_slots.iterrows():
        try:
            key = (str(row["day"]), int(float(row["slot_number"])))
        except (TypeError, ValueError):
            continue
        slots[key] = row
    return slots


def get_valid_placements_for_gene(
    gene: ScheduledClassGene, dataset: UniversityDataset
) -> list[GenePlacement]:
    """Enumerate valid teacher, room, and time options for one gene."""
    teacher_ids, room_ids = _eligible_resource_ids(gene, dataset)
    slots = _slot_map(dataset)
    days = list(dict.fromkeys(dataset.time_slots["day"].astype(str).tolist()))
    periods_by_day: dict[str, list[int]] = {}
    for day, period in slots:
        periods_by_day.setdefault(day, []).append(period)

    options: list[GenePlacement] = []
    for teacher_id in teacher_ids:
        teacher = _row_by_id(dataset.teachers, "teacher_id", teacher_id)
        if teacher is None:
            continue
        available_slots = set(_split_ids(teacher["available_time_slots"]))
        for day in days:
            periods = periods_by_day.get(day, [])
            for start_period in periods:
                occupied = range(start_period, start_period + gene.duration)
                if not set(occupied).issubset(set(periods)):
                    continue
                occupied_slots = [slots.get((day, period)) for period in occupied]
                if any(slot is None for slot in occupied_slots):
                    continue
                if any(
                    str(slot.get("is_schedulable", "true")).strip().lower() != "true"
                    or str(slot["time_slot_id"]) not in available_slots
                    for slot in occupied_slots
                ):
                    continue
                for room_id in room_ids:
                    options.append(GenePlacement(teacher_id, room_id, day, start_period))
    return options


def _conflicts_with_placed(
    gene: ScheduledClassGene,
    placement: GenePlacement,
    placed_genes: Sequence[ScheduledClassGene],
    dataset: UniversityDataset,
) -> bool:
    """Check teacher, room, and section overlap against already placed genes."""
    start = placement.start_period
    end = start + gene.duration
    teacher = _row_by_id(dataset.teachers, "teacher_id", placement.teacher_id)
    if teacher is not None:
        try:
            daily_limit = float(teacher["max_daily_teaching_hours"])
        except (KeyError, TypeError, ValueError):
            daily_limit = float("inf")
        proposed = gene.with_placement(
            teacher_id=placement.teacher_id,
            room_id=placement.room_id,
            day=placement.day,
            start_period=placement.start_period,
        )
        daily_hours = calculate_assignment_hours(proposed.to_assignment(), dataset)
        daily_hours += sum(
            calculate_assignment_hours(other.to_assignment(), dataset)
            for other in placed_genes
            if other.teacher_id == placement.teacher_id and other.day == placement.day
        )
        if daily_hours > daily_limit + 1e-9:
            return True
    for other in placed_genes:
        if other.day != placement.day:
            continue
        other_end = other.start_period + other.duration
        overlaps = start < other_end and other.start_period < end
        if overlaps and (
            other.teacher_id == placement.teacher_id
            or other.room_id == placement.room_id
            or other.section_id == gene.section_id
        ):
            return True
    return False


def repair_chromosome(
    chromosome: Chromosome,
    dataset: UniversityDataset,
    rng: random.Random | None = None,
    *,
    max_attempts: int = 30,
) -> Chromosome | None:
    """Reassign resources and periods until every gene is hard-feasible.

    The repair places the most constrained and longest genes first. It returns
    ``None`` when its bounded randomized greedy search cannot find a valid
    repair. Course, section, meeting identity, and duration never change.
    """
    randomizer = rng or random.Random()
    if not chromosome:
        candidate = []
        return candidate if not find_all_hard_violations(Timetable(candidate), dataset) else None

    options_by_index = {
        index: get_valid_placements_for_gene(gene, dataset)
        for index, gene in enumerate(chromosome)
    }
    if any(not options for options in options_by_index.values()):
        return None
    order = sorted(
        range(len(chromosome)),
        key=lambda index: (len(options_by_index[index]), -chromosome[index].duration),
    )
    repaired_genes: list[ScheduledClassGene] | None = None

    for _ in range(max_attempts):
        placed: list[ScheduledClassGene] = []
        placed_by_index: dict[int, ScheduledClassGene] = {}
        randomized_order = list(order)
        # Shuffle equal-difficulty genes so independent repair attempts differ.
        for group_start in range(len(randomized_order)):
            same_difficulty = [
                index for index in randomized_order[group_start:]
                if len(options_by_index[index]) == len(options_by_index[randomized_order[group_start]])
                and chromosome[index].duration == chromosome[randomized_order[group_start]].duration
            ]
            randomizer.shuffle(same_difficulty)
            randomized_order[group_start : group_start + len(same_difficulty)] = same_difficulty
        success = True

        for index in randomized_order:
            gene = chromosome[index]
            options = list(options_by_index[index])
            randomizer.shuffle(options)
            preferred = GenePlacement(gene.teacher_id, gene.room_id, gene.day, gene.start_period)
            if preferred in options:
                options.remove(preferred)
                options.insert(0, preferred)
            chosen = next(
                (option for option in options if not _conflicts_with_placed(gene, option, placed, dataset)),
                None,
            )
            if chosen is None:
                success = False
                break
            placed_gene = gene.with_placement(
                teacher_id=chosen.teacher_id,
                room_id=chosen.room_id,
                day=chosen.day,
                start_period=chosen.start_period,
            )
            placed.append(placed_gene)
            placed_by_index[index] = placed_gene

        if success:
            ordered_candidate = [placed_by_index[index] for index in range(len(chromosome))]
            violations = find_all_hard_violations(
                chromosome_to_timetable(ordered_candidate), dataset
            )
            if not violations:
                repaired_genes = ordered_candidate
                break
    return repaired_genes


def initialize_population(
    dataset: UniversityDataset,
    population_size: int,
    rng: random.Random | None = None,
    *,
    repair_attempts: int = 30,
) -> list[Chromosome]:
    """Create a population of complete, hard-valid schedules."""
    if population_size < 1:
        raise ValueError("population_size must be positive.")
    randomizer = rng or random.Random()
    template = build_gene_template(dataset)
    population: list[Chromosome] = []
    for _ in range(population_size):
        repaired = repair_chromosome(
            clone_chromosome(template), dataset, randomizer, max_attempts=repair_attempts
        )
        if repaired is None:
            raise NoFeasibleTimetableError(
                "Could not build a hard-valid initial timetable. Check teacher availability, "
                "room capacity, weekly contact hours, and total schedule capacity."
            )
        population.append(repaired)
    return population


def select_parent(
    population: Sequence[Chromosome],
    costs: Sequence[float],
    rng: random.Random,
    selection_pressure: int = 3,
) -> Chromosome:
    """Select the lowest-cost chromosome from a random tournament."""
    if not population or len(population) != len(costs):
        raise ValueError("Population and cost lists must be non-empty and the same length.")
    tournament_size = min(max(1, selection_pressure), len(population))
    contestants = rng.sample(range(len(population)), tournament_size)
    winner = min(contestants, key=lambda index: costs[index])
    return clone_chromosome(population[winner])


def crossover_chromosomes(
    first_parent: Chromosome,
    second_parent: Chromosome,
    rng: random.Random,
    crossover_rate: float = 0.85,
) -> tuple[Chromosome, Chromosome]:
    """Apply one-point crossover to aligned meeting genes."""
    if not 0 <= crossover_rate <= 1:
        raise ValueError("crossover_rate must be between 0 and 1.")
    if len(first_parent) != len(second_parent):
        raise ValueError("Parent chromosomes must have the same number of genes.")
    first = clone_chromosome(first_parent)
    second = clone_chromosome(second_parent)
    if len(first) < 2 or rng.random() >= crossover_rate:
        return first, second
    cut = rng.randint(1, len(first) - 1)
    return first[:cut] + second[cut:], second[:cut] + first[cut:]


def mutate_chromosome(
    chromosome: Chromosome,
    dataset: UniversityDataset,
    rng: random.Random,
    mutation_rate: float = 0.08,
) -> Chromosome:
    """Randomly change teacher, room, or time for selected genes."""
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")
    mutated = clone_chromosome(chromosome)
    for index, gene in enumerate(mutated):
        if rng.random() < mutation_rate:
            options = get_valid_placements_for_gene(gene, dataset)
            if options:
                chosen = rng.choice(options)
                mutated[index] = gene.with_placement(
                    teacher_id=chosen.teacher_id,
                    room_id=chosen.room_id,
                    day=chosen.day,
                    start_period=chosen.start_period,
                )
    return mutated


def _chromosome_cost(chromosome: Chromosome, dataset: UniversityDataset) -> float:
    """Calculate soft cost for a chromosome already accepted by repair."""
    return calculate_soft_penalty(chromosome_to_timetable(chromosome), dataset)


def _record_generation(
    generation: int,
    population: Sequence[Chromosome],
    costs: Sequence[float],
    best_cost_so_far: float | None = None,
) -> dict[str, float | int]:
    """Summarize best-so-far, current-generation, and mean soft cost."""
    generation_best = min(costs)
    return {
        "generation": generation,
        "best_cost": generation_best if best_cost_so_far is None else best_cost_so_far,
        "generation_best_cost": generation_best,
        "average_cost": sum(costs) / len(costs),
    }


def plot_convergence(
    convergence_history: list[dict[str, float | int]], output_path: str | Path
) -> Path:
    """Save a PNG line chart of best soft cost against generation number."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    generations = [int(row["generation"]) for row in convergence_history]
    best_costs = [float(row["best_cost"]) for row in convergence_history]

    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(generations, best_costs, color="#2563eb", marker="o", markersize=3)
    axis.set_title("Genetic Algorithm Convergence")
    axis.set_xlabel("Generation")
    axis.set_ylabel("Best soft cost (lower is better)")
    axis.grid(True, alpha=0.25)
    figure.tight_layout()
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    return destination


def save_genetic_algorithm_result(
    timetable: Timetable,
    convergence_history: list[dict[str, float | int]],
    config: GeneticAlgorithmConfig,
    best_cost: float,
    runtime_seconds: float,
    dataset_hash: str,
    objective_evaluations: int,
    output_directory: str | Path = "outputs",
) -> Path:
    """Save the timetable, convergence CSV, run metadata, and cost graph."""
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
    assignments.to_csv(destination / "ga_best_timetable.csv", index=False)
    pd.DataFrame(convergence_history).to_csv(destination / "ga_convergence.csv", index=False)
    with (destination / "ga_run.json").open("w", encoding="utf-8") as json_file:
        json.dump({
            "best_soft_cost": best_cost,
            "runtime_seconds": runtime_seconds,
            "dataset_fingerprint": dataset_hash,
            "objective_evaluations": objective_evaluations,
            "soft_objective": "constraints.soft_constraints.calculate_soft_penalty",
            "hard_validator": "constraints.hard_constraints.find_all_hard_violations",
            "config": asdict(config),
        }, json_file, indent=2)
    plot_convergence(convergence_history, destination / "ga_convergence.png")
    return destination


def run_genetic_algorithm(
    dataset: UniversityDataset,
    config: GeneticAlgorithmConfig | None = None,
    *,
    output_directory: str | Path = "outputs",
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> GeneticAlgorithmResult:
    """Run the GA and save the best hard-valid timetable plus convergence data."""
    settings = config or GeneticAlgorithmConfig()
    rng = random.Random(settings.random_seed)
    start_time = time.perf_counter()
    dataset_hash = fingerprint_dataset(dataset)
    population = initialize_population(
        dataset,
        settings.population_size,
        rng,
        repair_attempts=settings.repair_attempts,
    )
    costs = [_chromosome_cost(chromosome, dataset) for chromosome in population]
    best_index = min(range(len(population)), key=lambda index: costs[index])
    best_chromosome = clone_chromosome(population[best_index])
    best_cost = costs[best_index]
    history = [_record_generation(0, population, costs)]
    if progress_callback is not None:
        progress_callback(0, settings.generations, best_cost)
    generations_completed = 0
    generations_without_improvement = 0

    for generation in range(1, settings.generations + 1):
        ranked_indices = sorted(range(len(population)), key=lambda index: costs[index])
        next_population = [
            clone_chromosome(population[index])
            for index in ranked_indices[: settings.elitism_count]
        ]

        while len(next_population) < settings.population_size:
            first_parent = select_parent(
                population, costs, rng, settings.selection_pressure
            )
            second_parent = select_parent(
                population, costs, rng, settings.selection_pressure
            )
            children = crossover_chromosomes(
                first_parent, second_parent, rng, settings.crossover_rate
            )
            for child in children:
                child = mutate_chromosome(child, dataset, rng, settings.mutation_rate)
                repaired = repair_chromosome(
                    child, dataset, rng, max_attempts=settings.repair_attempts
                )
                if repaired is None:
                    # The parent is already valid, so failed repairs cannot
                    # introduce an invalid chromosome into the next generation.
                    repaired = clone_chromosome(first_parent)
                next_population.append(repaired)
                if len(next_population) >= settings.population_size:
                    break

        population = next_population
        costs = [_chromosome_cost(chromosome, dataset) for chromosome in population]
        generation_best_index = min(range(len(population)), key=lambda index: costs[index])
        generation_best_cost = costs[generation_best_index]
        generations_completed = generation

        if generation_best_cost < best_cost:
            best_cost = generation_best_cost
            best_chromosome = clone_chromosome(population[generation_best_index])
            generations_without_improvement = 0
        else:
            generations_without_improvement += 1

        history.append(_record_generation(generation, population, costs, best_cost))
        if progress_callback is not None:
            progress_callback(generation, settings.generations, best_cost)

        if (
            settings.early_stopping_patience is not None
            and generations_without_improvement >= settings.early_stopping_patience
        ):
            break

    best_timetable = chromosome_to_timetable(best_chromosome)
    assert_timetable_is_feasible(best_timetable, dataset)
    runtime_seconds = time.perf_counter() - start_time
    objective_evaluations = len(population) * (generations_completed + 1)
    output_path = save_genetic_algorithm_result(
        best_timetable,
        history,
        settings,
        best_cost,
        runtime_seconds,
        dataset_hash,
        objective_evaluations,
        output_directory,
    )
    return GeneticAlgorithmResult(
        best_timetable=best_timetable,
        best_cost=best_cost,
        convergence_history=history,
        generations_completed=generations_completed,
        runtime_seconds=runtime_seconds,
        objective_evaluations=objective_evaluations,
        dataset_fingerprint=dataset_hash,
        config=settings,
        output_directory=output_path,
    )


def generate_with_genetic_algorithm(
    dataset: UniversityDataset,
    config: GeneticAlgorithmConfig | None = None,
    *,
    output_directory: str | Path = "outputs",
) -> Timetable:
    """Convenience API that returns only the generated feasible timetable."""
    return run_genetic_algorithm(
        dataset, config, output_directory=output_directory
    ).best_timetable
