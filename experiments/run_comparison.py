"""Reproducible GA/SA experiments on paired datasets and search budgets."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms.genetic_algorithm import (
    GeneticAlgorithmConfig,
    run_genetic_algorithm,
)
from algorithms.simulated_annealing import (
    SimulatedAnnealingConfig,
    run_simulated_annealing,
)
from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalties
from data.loader import UniversityDataset, fingerprint_dataset


DEFAULT_SEEDS = tuple(range(101, 111))
DEFAULT_EVALUATION_BUDGET = 120
DATASET_SCALES = (50, 100, 150)
GA_POPULATION_SIZES = (10, 20, 30)
GA_MUTATION_RATES = (0.02, 0.08, 0.20)
GA_SELECTION_PRESSURES = (1, 3, 5)
SA_INITIAL_TEMPERATURES = (1.0, 10.0, 100.0)
SA_COOLING_RATES = (0.80, 0.90, 0.98)

HARD_CONSTRAINT_NAMES = (
    "Invalid assignments or references",
    "Duplicate assignments",
    "Teacher clashes",
    "Room clashes",
    "Section clashes",
    "Room capacity",
    "Room type",
    "Teacher availability",
    "Teacher daily hours",
    "Weekly contact hours",
    "Consecutive lab blocks",
    "Friday prayer break",
)


@dataclass
class ExperimentFrameworkConfig:
    """Settings for the full scalability, seed, and sensitivity study."""

    seeds: tuple[int, ...] = DEFAULT_SEEDS
    evaluation_budget: int = DEFAULT_EVALUATION_BUDGET
    sensitivity_runs: bool = True
    repair_attempts: int = 10
    output_directory: str | Path = "outputs/experiments"

    def __post_init__(self) -> None:
        if len(self.seeds) < 10:
            raise ValueError("At least 10 independent random seeds are required.")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Every experiment seed must be unique.")
        if self.evaluation_budget < 60:
            raise ValueError("evaluation_budget must be at least 60 for the configured GA populations.")
        if any(self.evaluation_budget % population for population in GA_POPULATION_SIZES):
            raise ValueError(
                "evaluation_budget must be divisible by 10, 20, and 30 to keep GA budgets exact."
            )
        if self.repair_attempts < 1:
            raise ValueError("repair_attempts must be positive.")


def scale_dataset(dataset: UniversityDataset, size_percent: int) -> UniversityDataset:
    """Scale section offerings to 50/100/150 percent, returning one paired input."""
    if size_percent not in DATASET_SCALES:
        raise ValueError(f"size_percent must be one of {DATASET_SCALES}.")
    base_sections = dataset.sections.reset_index(drop=True)
    target_count = max(1, math.ceil(len(base_sections) * size_percent / 100))
    sections = base_sections.iloc[: min(target_count, len(base_sections))].copy()

    if target_count > len(base_sections):
        extra_rows = []
        for new_index in range(len(base_sections), target_count):
            source = base_sections.iloc[new_index % len(base_sections)].copy()
            source["section_id"] = f"{source['section_id']}-EXP{new_index + 1}"
            source["batch"] = f"{source['batch']}-EXP{new_index + 1}"
            extra_rows.append(source)
        sections = pd.concat([sections, pd.DataFrame(extra_rows)], ignore_index=True)

    teachers = dataset.teachers.copy()
    if target_count > len(base_sections):
        available_slots = dataset.time_slots.loc[
            dataset.time_slots["is_schedulable"].astype(str).str.lower().eq("true"),
            "time_slot_id",
        ].astype(str).tolist()
        every_course = ";".join(dataset.courses["course_id"].astype(str).tolist())
        extra_teacher_rows = []
        for index in range(target_count - len(base_sections)):
            extra_teacher_rows.append({
                "teacher_id": f"EXP_T{index + 1:03d}",
                "teacher_name": f"Synthetic Expansion Faculty {index + 1}",
                "assigned_courses": every_course,
                "available_time_slots": ";".join(available_slots),
                "preferred_time_slots": "",
                "max_daily_teaching_hours": 5,
            })
        teachers = pd.concat([teachers, pd.DataFrame(extra_teacher_rows)], ignore_index=True)

    return UniversityDataset(
        courses=dataset.courses.copy(deep=True),
        sections=sections.reset_index(drop=True),
        teachers=teachers.reset_index(drop=True),
        rooms=dataset.rooms.copy(deep=True),
        time_slots=dataset.time_slots.copy(deep=True),
    )


def _save_scaled_dataset(dataset: UniversityDataset, path: Path) -> None:
    """Write the exact paired dataset tables used at one size level."""
    path.mkdir(parents=True, exist_ok=True)
    for name in ("courses", "sections", "teachers", "rooms", "time_slots"):
        getattr(dataset, name).to_csv(path / f"{name}.csv", index=False)


def _ga_config(
    budget: int,
    seed: int,
    repair_attempts: int,
    *,
    population_size: int = 20,
    mutation_rate: float = 0.08,
    selection_pressure: int = 3,
) -> GeneticAlgorithmConfig:
    """Build a GA config whose initial population plus generations use budget slots."""
    generations = budget // population_size - 1
    return GeneticAlgorithmConfig(
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=0.85,
        selection_pressure=selection_pressure,
        elitism_count=min(2, population_size - 1),
        repair_attempts=repair_attempts,
        early_stopping_patience=None,
        random_seed=seed,
    )


def _sa_config(
    budget: int,
    seed: int,
    repair_attempts: int,
    *,
    initial_temperature: float = 10.0,
    cooling_rate: float = 0.90,
) -> SimulatedAnnealingConfig:
    """Build an SA config capped at the same initial-plus-neighbor budget."""
    return SimulatedAnnealingConfig(
        initial_temperature=initial_temperature,
        cooling_rate=cooling_rate,
        minimum_temperature=0.001,
        iterations_per_temperature=10,
        max_temperature_steps=budget,
        max_iterations=budget - 1,
        repair_attempts=repair_attempts,
        neighbor_attempts=3,
        random_seed=seed,
    )


def _hard_constraint_name(violation: str) -> str:
    """Map validator messages to stable report categories."""
    if "exact duplicate assignment" in violation:
        return "Duplicate assignments"
    if "overlapping classes" in violation:
        if violation.startswith("Teacher "):
            return "Teacher clashes"
        if violation.startswith("Room "):
            return "Room clashes"
        if violation.startswith("Section "):
            return "Section clashes"
    if "capacity" in violation.lower() or "enrollment" in violation.lower():
        return "Room capacity"
    if "requires a" in violation:
        return "Room type"
    if "unavailable on" in violation:
        return "Teacher availability"
    if "daily maximum" in violation:
        return "Teacher daily hours"
    if "receives" in violation or "weekly_contact_hours" in violation:
        return "Weekly contact hours"
    if "Lab course" in violation:
        return "Consecutive lab blocks"
    if "Friday prayer" in violation:
        return "Friday prayer break"
    return "Invalid assignments or references"


def _progress_payload(
    timetable: object,
    dataset: UniversityDataset,
    algorithm: str,
    experiment_group: str,
    size_percent: int,
    seed: int,
    budget: int,
    result: object,
    config: object,
    parameter_name: str = "",
    parameter_value: object = "",
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    """Collect final validity, soft metrics, and convergence rows for one run."""
    violations = find_all_hard_violations(timetable, dataset)
    penalties = calculate_soft_penalties(timetable, dataset)
    objective_evaluations = int(getattr(result, "objective_evaluations", 0))
    if algorithm == "Genetic Algorithm":
        budget_units = int(config.population_size * (result.generations_completed + 1))
        history = result.convergence_history
        step_column = "generation"
        search_unit = "generation"
        per_step_units = int(config.population_size)
        step_offset = 1
    else:
        budget_units = int(result.iterations_completed + 1)
        history = result.cost_history
        step_column = "iteration"
        search_unit = "iteration"
        per_step_units = 1
        step_offset = 0

    row: dict[str, object] = {
        "experiment_group": experiment_group,
        "dataset_size_percent": size_percent,
        "algorithm": algorithm,
        "seed": seed,
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "search_budget_units": budget,
        "actual_budget_units": budget_units,
        "objective_evaluations": objective_evaluations,
        "runtime_seconds": float(result.runtime_seconds),
        "soft_cost": float(result.best_cost),
        "hard_violation_count": len(violations),
        "feasible": not violations,
        "assignment_count": len(timetable.assignments),
        "dataset_fingerprint": result.dataset_fingerprint,
        "run_output_directory": str(result.output_directory),
        "algorithm_config": json.dumps(asdict(config), sort_keys=True),
        "failure": "",
        **{f"penalty_{key}": float(value) for key, value in penalties.items()},
    }
    row.update({
        f"hard_{name.lower().replace(' ', '_')}_violations": sum(
            _hard_constraint_name(item) == name for item in violations
        )
        for name in HARD_CONSTRAINT_NAMES
    })

    convergence_rows: list[dict[str, object]] = []
    for item in history:
        step = int(item.get(step_column, 0))
        if algorithm == "Genetic Algorithm":
            budget_at_step = min(budget, (step + step_offset) * per_step_units)
        else:
            budget_at_step = min(budget, step + 1)
        convergence_rows.append({
            "experiment_group": experiment_group,
            "dataset_size_percent": size_percent,
            "algorithm": algorithm,
            "seed": seed,
            "parameter_name": parameter_name,
            "parameter_value": parameter_value,
            "search_unit": search_unit,
            "search_step": step,
            "budget_unit": budget_at_step,
            "progress_percent": 100.0 * budget_at_step / budget,
            "best_cost": float(item["best_cost"]),
            "runtime_seconds": float(result.runtime_seconds),
        })
    constraint_rows = [
        {
            "experiment_group": experiment_group,
            "dataset_size_percent": size_percent,
            "algorithm": algorithm,
            "seed": seed,
            "constraint": name,
            "constraint_kind": "hard",
            "occurred": any(_hard_constraint_name(item) == name for item in violations),
            "penalty": float(sum(_hard_constraint_name(item) == name for item in violations)),
        }
        for name in HARD_CONSTRAINT_NAMES
    ]
    constraint_rows.extend({
        "experiment_group": experiment_group,
        "dataset_size_percent": size_percent,
        "algorithm": algorithm,
        "seed": seed,
        "constraint": name.replace("_", " ").title(),
        "constraint_kind": "soft",
        "occurred": float(value) > 0,
        "penalty": float(value),
    } for name, value in penalties.items())
    return row, convergence_rows, constraint_rows


def _run_one(
    algorithm: str,
    dataset: UniversityDataset,
    config: GeneticAlgorithmConfig | SimulatedAnnealingConfig,
    *,
    experiment_group: str,
    size_percent: int,
    seed: int,
    budget: int,
    parameter_name: str,
    parameter_value: object,
    output_directory: Path,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    """Execute one real algorithm run and capture its measurements."""
    started = time.perf_counter()
    try:
        if algorithm == "Genetic Algorithm":
            result = run_genetic_algorithm(dataset, config, output_directory=output_directory)
        else:
            result = run_simulated_annealing(dataset, config, output_directory=output_directory)
        return _progress_payload(
            result.best_timetable,
            dataset,
            algorithm,
            experiment_group,
            size_percent,
            seed,
            budget,
            result,
            config,
            parameter_name,
            parameter_value,
        )
    except Exception as error:
        runtime = time.perf_counter() - started
        failed_row = {
            "experiment_group": experiment_group,
            "dataset_size_percent": size_percent,
            "algorithm": algorithm,
            "seed": seed,
            "parameter_name": parameter_name,
            "parameter_value": parameter_value,
            "search_budget_units": budget,
            "actual_budget_units": 0,
            "objective_evaluations": 0,
            "runtime_seconds": runtime,
            "soft_cost": math.nan,
            "hard_violation_count": math.nan,
            "feasible": False,
            "assignment_count": math.nan,
            "dataset_fingerprint": fingerprint_dataset(dataset),
            "run_output_directory": str(output_directory),
            "algorithm_config": json.dumps(asdict(config), sort_keys=True),
            "failure": f"{type(error).__name__}: {error}",
        }
        return failed_row, [], []


def _save_run_datasets(
    datasets: dict[int, UniversityDataset], output_directory: Path
) -> None:
    for size_percent, dataset in datasets.items():
        _save_scaled_dataset(dataset, output_directory / "datasets" / f"size_{size_percent}pct")


def _summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Calculate mean and sample standard deviation across independent seeds."""
    completed = runs.loc[runs["failure"].eq("")].copy()
    group_columns = [
        "experiment_group", "dataset_size_percent", "algorithm",
        "parameter_name", "parameter_value",
    ]
    if completed.empty:
        statistic_columns = [
            "successful_runs", "mean_runtime_seconds", "std_runtime_seconds",
            "mean_soft_cost", "std_soft_cost", "mean_hard_violations",
            "std_hard_violations", "mean_objective_evaluations",
            "std_objective_evaluations", "mean_budget_units",
        ]
        return pd.DataFrame(columns=group_columns + statistic_columns)
    summary = completed.groupby(group_columns, dropna=False).agg(
        successful_runs=("seed", "count"),
        mean_runtime_seconds=("runtime_seconds", "mean"),
        std_runtime_seconds=("runtime_seconds", "std"),
        mean_soft_cost=("soft_cost", "mean"),
        std_soft_cost=("soft_cost", "std"),
        mean_hard_violations=("hard_violation_count", "mean"),
        std_hard_violations=("hard_violation_count", "std"),
        mean_objective_evaluations=("objective_evaluations", "mean"),
        std_objective_evaluations=("objective_evaluations", "std"),
        mean_budget_units=("actual_budget_units", "mean"),
    ).reset_index()
    return summary.fillna(0)


def _constraint_frequency_table(constraints: pd.DataFrame) -> pd.DataFrame:
    """Count completed runs where each hard violation or soft penalty occurred."""
    if constraints.empty:
        return pd.DataFrame(columns=["constraint_kind", "constraint", "runs_observed", "runs_with_issue", "issue_rate", "mean_penalty"])
    return constraints.groupby(["constraint_kind", "constraint"], dropna=False).agg(
        runs_observed=("occurred", "count"),
        runs_with_issue=("occurred", "sum"),
        mean_penalty=("penalty", "mean"),
    ).reset_index().assign(
        issue_rate=lambda frame: frame["runs_with_issue"] / frame["runs_observed"]
    ).sort_values(["constraint_kind", "runs_with_issue", "mean_penalty"], ascending=[True, False, False])


def _save_graphs(
    summary: pd.DataFrame,
    convergence: pd.DataFrame,
    runs: pd.DataFrame,
    output_directory: Path,
) -> None:
    """Save the requested runtime, scalability, sensitivity, and quality charts."""
    graph_directory = output_directory / "graphs"
    graph_directory.mkdir(parents=True, exist_ok=True)
    baseline = summary.loc[summary["experiment_group"].eq("scalability")]
    successful_curves = convergence.loc[convergence["experiment_group"].eq("scalability")]

    # Convergence is shown in separate panels because GA counts generations and
    # SA counts neighbor iterations; each line is averaged over independent seeds.
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    palette = {50: "#7C8DFF", 100: "#3157D5", 150: "#172A7A"}
    for axis, algorithm in zip(axes, ("Genetic Algorithm", "Simulated Annealing")):
        data = successful_curves.loc[successful_curves.algorithm.eq(algorithm)]
        for size in DATASET_SCALES:
            group = data.loc[data.dataset_size_percent.eq(size)]
            if group.empty:
                continue
            curves = group.groupby("progress_percent")["best_cost"].agg(["mean", "std"]).reset_index()
            axis.plot(curves.progress_percent, curves["mean"], label=f"{size}% data", color=palette[size])
            axis.fill_between(
                curves.progress_percent,
                (curves["mean"] - curves["std"].fillna(0)).clip(lower=0),
                curves["mean"] + curves["std"].fillna(0),
                color=palette[size], alpha=0.13,
            )
        axis.set_title(algorithm)
        axis.set_xlabel("Comparable search-budget progress (%)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Best soft cost · lower is better")
    axes[1].legend(frameon=False)
    figure.suptitle("Mean convergence across seeds")
    figure.tight_layout()
    figure.savefig(graph_directory / "convergence_cost.png", dpi=160)
    plt.close(figure)

    if not baseline.empty:
        figure, axis = plt.subplots(figsize=(8, 5))
        x_positions = np.arange(len(DATASET_SCALES))
        width = 0.34
        for offset, algorithm, color in ((-width / 2, "Genetic Algorithm", "#3157D5"), (width / 2, "Simulated Annealing", "#129C8C")):
            part = baseline.loc[baseline.algorithm.eq(algorithm)].set_index("dataset_size_percent")
            means = [float(part.loc[size, "mean_runtime_seconds"]) if size in part.index else np.nan for size in DATASET_SCALES]
            deviations = [float(part.loc[size, "std_runtime_seconds"]) if size in part.index else 0 for size in DATASET_SCALES]
            axis.bar(x_positions + offset, means, width, yerr=deviations, capsize=4, label=algorithm, color=color)
        axis.set_xticks(x_positions, [f"{size}%" for size in DATASET_SCALES])
        axis.set_xlabel("Dataset size")
        axis.set_ylabel("Runtime (seconds)")
        axis.set_title("Runtime comparison · mean ± standard deviation")
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(graph_directory / "runtime_comparison.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8, 5))
        for algorithm, color in (("Genetic Algorithm", "#3157D5"), ("Simulated Annealing", "#129C8C")):
            part = baseline.loc[baseline.algorithm.eq(algorithm)].sort_values("dataset_size_percent")
            axis.errorbar(
                part.dataset_size_percent,
                part.mean_runtime_seconds,
                yerr=part.std_runtime_seconds,
                marker="o",
                linewidth=2.5,
                capsize=4,
                label=algorithm,
                color=color,
            )
        axis.set_xlabel("Dataset size (% of base sections)")
        axis.set_ylabel("Runtime (seconds)")
        axis.set_title("Scalability · runtime versus dataset size")
        axis.legend(frameon=False)
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(graph_directory / "scalability_comparison.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8, 5))
        x_positions = np.arange(len(DATASET_SCALES))
        width = 0.34
        for offset, algorithm, color in ((-width / 2, "Genetic Algorithm", "#3157D5"), (width / 2, "Simulated Annealing", "#129C8C")):
            part = baseline.loc[baseline.algorithm.eq(algorithm)].set_index("dataset_size_percent")
            means = [float(part.loc[size, "mean_soft_cost"]) if size in part.index else np.nan for size in DATASET_SCALES]
            deviations = [float(part.loc[size, "std_soft_cost"]) if size in part.index else 0 for size in DATASET_SCALES]
            axis.bar(x_positions + offset, means, width, yerr=deviations, capsize=4, label=algorithm, color=color)
        axis.set_xticks(x_positions, [f"{size}%" for size in DATASET_SCALES])
        axis.set_xlabel("Dataset size")
        axis.set_ylabel("Total soft penalty")
        axis.set_title("Solution quality across 10 seeds · mean ± standard deviation")
        axis.legend(frameon=False)
        axis.grid(axis="y", alpha=0.25)
        figure.tight_layout()
        figure.savefig(graph_directory / "mean_std_across_seeds.png", dpi=160)
        plt.close(figure)

    sensitivity = summary.loc[summary["experiment_group"].eq("sensitivity")]
    parameters = [
        ("GA population size", "Genetic Algorithm", "population_size"),
        ("GA mutation rate", "Genetic Algorithm", "mutation_rate"),
        ("GA selection pressure", "Genetic Algorithm", "selection_pressure"),
        ("SA initial temperature", "Simulated Annealing", "initial_temperature"),
        ("SA cooling rate", "Simulated Annealing", "cooling_rate"),
    ]
    figure, axes = plt.subplots(1, len(parameters), figsize=(19, 4.8))
    for axis, (title, algorithm, parameter) in zip(axes, parameters):
        part = sensitivity.loc[
            sensitivity.algorithm.eq(algorithm) & sensitivity.parameter_name.eq(parameter)
        ].sort_values("parameter_value")
        if not part.empty:
            axis.errorbar(
                part.parameter_value.astype(float),
                part.mean_soft_cost,
                yerr=part.std_soft_cost,
                marker="o",
                capsize=3,
                color="#3157D5" if algorithm == "Genetic Algorithm" else "#129C8C",
            )
        axis.set_title(title)
        axis.set_xlabel(parameter.replace("_", " "))
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("Mean soft cost ± standard deviation")
    figure.suptitle("Parameter sensitivity · 100% dataset")
    figure.tight_layout()
    figure.savefig(graph_directory / "parameter_sensitivity.png", dpi=160)
    plt.close(figure)


def run_comparison_experiment(
    dataset: UniversityDataset,
    *,
    config: ExperimentFrameworkConfig | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, object]:
    """Execute all requested real runs and save CSV summaries and graphs.

    Scalability: both methods run at 50%, 100%, and 150% section scale with
    every configured seed. Sensitivity: each listed parameter value is tested
    with every seed on the 100% dataset. Each GA population-generation pair
    and each SA start-plus-neighbor loop receives the same search-budget units.
    """
    settings = config or ExperimentFrameworkConfig()
    output_directory = Path(settings.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    datasets = {size: scale_dataset(dataset, size) for size in DATASET_SCALES}
    _save_run_datasets(datasets, output_directory)
    full_fingerprint = fingerprint_dataset(datasets[100])
    parameter_cases: list[tuple[str, str, object, str]] = []
    if settings.sensitivity_runs:
        parameter_cases.extend(
            ("Genetic Algorithm", "population_size", value, "ga_population")
            for value in GA_POPULATION_SIZES
        )
        parameter_cases.extend(
            ("Genetic Algorithm", "mutation_rate", value, "ga_mutation")
            for value in GA_MUTATION_RATES
        )
        parameter_cases.extend(
            ("Genetic Algorithm", "selection_pressure", value, "ga_selection")
            for value in GA_SELECTION_PRESSURES
        )
        parameter_cases.extend(
            ("Simulated Annealing", "initial_temperature", value, "sa_temperature")
            for value in SA_INITIAL_TEMPERATURES
        )
        parameter_cases.extend(
            ("Simulated Annealing", "cooling_rate", value, "sa_cooling")
            for value in SA_COOLING_RATES
        )

    total_runs = len(DATASET_SCALES) * len(settings.seeds) * 2
    total_runs += len(parameter_cases) * len(settings.seeds)
    completed_runs = 0
    run_rows: list[dict[str, object]] = []
    convergence_rows: list[dict[str, object]] = []
    constraint_rows: list[dict[str, object]] = []

    for size_percent, scaled_dataset in datasets.items():
        for seed in settings.seeds:
            for algorithm in ("Genetic Algorithm", "Simulated Annealing"):
                if algorithm == "Genetic Algorithm":
                    run_config = _ga_config(
                        settings.evaluation_budget, seed, settings.repair_attempts
                    )
                else:
                    run_config = _sa_config(
                        settings.evaluation_budget, seed, settings.repair_attempts
                    )
                run_id = f"scalability_{size_percent}pct_seed_{seed}_{algorithm[:2].lower()}"
                row, curves, constraints = _run_one(
                    algorithm,
                    scaled_dataset,
                    run_config,
                    experiment_group="scalability",
                    size_percent=size_percent,
                    seed=seed,
                    budget=settings.evaluation_budget,
                    parameter_name="",
                    parameter_value="",
                    output_directory=output_directory / "individual_runs" / run_id,
                )
                run_rows.append(row)
                convergence_rows.extend(curves)
                constraint_rows.extend(constraints)
                completed_runs += 1
                if progress_callback is not None:
                    progress_callback(completed_runs, total_runs, run_id)

    if settings.sensitivity_runs:
        full_dataset = datasets[100]
        for algorithm, parameter_name, parameter_value, case_name in parameter_cases:
            for seed in settings.seeds:
                if algorithm == "Genetic Algorithm":
                    overrides = {parameter_name: parameter_value}
                    run_config = _ga_config(
                        settings.evaluation_budget,
                        seed,
                        settings.repair_attempts,
                        **overrides,
                    )
                else:
                    overrides = {parameter_name: parameter_value}
                    run_config = _sa_config(
                        settings.evaluation_budget,
                        seed,
                        settings.repair_attempts,
                        **overrides,
                    )
                run_id = f"sensitivity_{case_name}_{parameter_value}_seed_{seed}"
                row, curves, constraints = _run_one(
                    algorithm,
                    full_dataset,
                    run_config,
                    experiment_group="sensitivity",
                    size_percent=100,
                    seed=seed,
                    budget=settings.evaluation_budget,
                    parameter_name=parameter_name,
                    parameter_value=parameter_value,
                    output_directory=output_directory / "individual_runs" / run_id,
                )
                run_rows.append(row)
                convergence_rows.extend(curves)
                constraint_rows.extend(constraints)
                completed_runs += 1
                if progress_callback is not None:
                    progress_callback(completed_runs, total_runs, run_id)

    runs_frame = pd.DataFrame(run_rows)
    convergence_frame = pd.DataFrame(convergence_rows, columns=[
        "experiment_group", "dataset_size_percent", "algorithm", "seed",
        "parameter_name", "parameter_value", "search_unit", "search_step",
        "budget_unit", "progress_percent", "best_cost", "runtime_seconds",
    ])
    constraints_frame = pd.DataFrame(constraint_rows, columns=[
        "experiment_group", "dataset_size_percent", "algorithm", "seed",
        "constraint", "constraint_kind", "occurred", "penalty",
    ])
    summary_frame = _summary_table(runs_frame)
    sensitivity_frame = summary_frame.loc[
        summary_frame["experiment_group"].eq("sensitivity")
    ].copy() if not summary_frame.empty else summary_frame.copy()
    frequency_frame = _constraint_frequency_table(constraints_frame)

    runs_frame.to_csv(output_directory / "all_experiment_results.csv", index=False)
    summary_frame.to_csv(output_directory / "summary_statistics.csv", index=False)
    sensitivity_frame.to_csv(output_directory / "parameter_sensitivity.csv", index=False)
    convergence_frame.to_csv(output_directory / "convergence_curves.csv", index=False)
    constraints_frame.to_csv(output_directory / "constraint_observations.csv", index=False)
    frequency_frame.to_csv(output_directory / "constraint_frequency.csv", index=False)
    pd.DataFrame([{
        "dataset_size_percent": size,
        "sections": len(scaled.sections),
        "courses": len(scaled.courses),
        "teachers": len(scaled.teachers),
        "rooms": len(scaled.rooms),
        "time_slots": len(scaled.time_slots),
        "dataset_fingerprint": fingerprint_dataset(scaled),
    } for size, scaled in datasets.items()]).to_csv(
        output_directory / "dataset_scale_manifest.csv", index=False
    )
    _save_graphs(summary_frame, convergence_frame, runs_frame, output_directory)

    manifest = {
        "seeds": list(settings.seeds),
        "seed_count": len(settings.seeds),
        "evaluation_budget_units_per_run": settings.evaluation_budget,
        "repair_attempts": settings.repair_attempts,
        "sensitivity_runs_enabled": settings.sensitivity_runs,
        "full_scale_dataset_fingerprint": full_fingerprint,
        "requested_runs": total_runs,
        "completed_runs": int(runs_frame.failure.eq("").sum()),
        "failed_runs": int(runs_frame.failure.ne("").sum()),
        "output_directory": str(output_directory.resolve()),
    }
    (output_directory / "experiment_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    _write_readme(output_directory, manifest, summary_frame, frequency_frame)
    return {
        "output_directory": output_directory,
        "runs": runs_frame,
        "summary": summary_frame,
        "sensitivity": sensitivity_frame,
        "convergence": convergence_frame,
        "constraint_frequency": frequency_frame,
        "manifest": manifest,
    }


def _write_readme(
    output_directory: Path,
    manifest: dict[str, object],
    summary: pd.DataFrame,
    constraint_frequency: pd.DataFrame,
) -> None:
    """Write a short audit note based only on completed experiment records."""
    successful = int(manifest["completed_runs"])
    failed = int(manifest["failed_runs"])
    top_constraints = constraint_frequency.loc[
        constraint_frequency["runs_with_issue"].astype(float).gt(0)
    ].head(8)
    lines = [
        "# GA vs SA Experimental Evaluation",
        "",
        "These files contain measurements from executed algorithm runs. No missing or failed run is replaced with an estimated value.",
        "",
        f"- Successful runs: {successful}",
        f"- Failed runs: {failed}",
        f"- Independent seeds per configured setting: {manifest['seed_count']}",
        f"- Search budget units per run: {manifest['evaluation_budget_units_per_run']}",
        "- Budget unit: initial candidate plus one GA candidate per population slot or one SA neighbor proposal.",
        "- Both methods use the same hard validator and weighted soft objective for each paired scaled dataset.",
        "- Runtime is measured inside each algorithm run; plotting and CSV writing are excluded.",
        "",
        "## Files",
        "",
        "- `all_experiment_results.csv`: one row per attempted run, including failures.",
        "- `summary_statistics.csv`: mean and sample standard deviation across successful seeds.",
        "- `parameter_sensitivity.csv`: summary rows for the one-at-a-time sensitivity runs.",
        "- `convergence_curves.csv`: per-run best-cost trajectory and normalized budget progress.",
        "- `constraint_frequency.csv`: final-solution hard violations and soft penalties by frequency.",
        "- `constraint_observations.csv`: per-run constraint observations used for the frequency table.",
        "- `dataset_scale_manifest.csv` and `datasets/`: exact input tables and fingerprints for every scale.",
        "- `graphs/`: convergence, runtime, scalability, sensitivity, and mean/std charts.",
        "- `individual_runs/`: each run's best schedule, history, config, runtime, and chart.",
        "",
        "## Most frequent observed constraints",
        "",
    ]
    if top_constraints.empty:
        lines.append("No final hard violations or positive soft penalties were observed in successful runs.")
    else:
        for _, row in top_constraints.iterrows():
            lines.append(
                f"- {row['constraint_kind']} · {row['constraint']}: "
                f"{int(row['runs_with_issue'])}/{int(row['runs_observed'])} runs "
                f"({row['issue_rate']:.1%}); mean penalty {row['mean_penalty']:.3f}."
            )
    (output_directory / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    from data.loader import load_university_dataset

    source_dataset = load_university_dataset("data")
    experiment_result = run_comparison_experiment(source_dataset)
    print(f"Experiment outputs saved to {experiment_result['output_directory']}")
