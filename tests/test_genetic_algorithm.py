"""Tests for the timetable GA chromosome, operators, repair, and saved outputs."""

from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd

from algorithms.chromosome import chromosome_to_timetable
from algorithms.genetic_algorithm import (
    GeneticAlgorithmConfig,
    NoFeasibleTimetableError,
    build_gene_template,
    crossover_chromosomes,
    initialize_population,
    mutate_chromosome,
    repair_chromosome,
    run_genetic_algorithm,
    select_parent,
)
from constraints.hard_constraints import find_all_hard_violations


def make_ga_dataset():
    """Create a small feasible dataset with a lecture and a block lab."""
    slots = []
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        for period in range(1, 7):
            prayer = day == "Friday" and period == 3
            slots.append({
                "time_slot_id": f"{day[:3].upper()}_P{period}",
                "day": day,
                "slot_number": period,
                "start_time": f"{7 + period:02d}:00",
                "end_time": f"{8 + period:02d}:00",
                "is_schedulable": not prayer,
                "break_name": "Friday prayer" if prayer else "",
                "is_csp_hour": False,
                "is_university_event": False,
            })
    available = ";".join(row["time_slot_id"] for row in slots if row["is_schedulable"])
    return SimpleNamespace(
        courses=pd.DataFrame([
            {"course_id": "LEC", "course_name": "Theory", "credit_hours": 3,
             "course_type": "lecture", "weekly_contact_hours": 2},
            {"course_id": "LAB", "course_name": "Laboratory", "credit_hours": 3,
             "course_type": "lab", "weekly_contact_hours": 2,
             "requires_consecutive_periods": True},
        ]),
        sections=pd.DataFrame([
            {"section_id": "S1", "batch": "BS-2026", "student_count": 18,
             "enrolled_courses": "LEC;LAB"},
        ]),
        teachers=pd.DataFrame([
            {"teacher_id": "T1", "teacher_name": "Theory Teacher", "assigned_courses": "LEC",
             "available_time_slots": available, "preferred_time_slots": "MON_P1;TUE_P1",
             "max_daily_teaching_hours": 5},
            {"teacher_id": "T2", "teacher_name": "Lab Teacher", "assigned_courses": "LAB",
             "available_time_slots": available, "preferred_time_slots": "MON_P1;TUE_P1",
             "max_daily_teaching_hours": 5},
        ]),
        rooms=pd.DataFrame([
            {"room_id": "R1", "room_name": "Lecture Room", "room_capacity": 30, "room_type": "lecture"},
            {"room_id": "R2", "room_name": "Computer Lab", "room_capacity": 24, "room_type": "lab"},
        ]),
        time_slots=pd.DataFrame(slots),
    )


class GeneticAlgorithmOperatorTests(unittest.TestCase):
    def setUp(self):
        self.dataset = make_ga_dataset()
        self.rng = random.Random(17)
        self.template = build_gene_template(self.dataset)

    def test_chromosome_has_one_gene_per_meeting_and_keeps_lab_block(self):
        lecture_genes = [gene for gene in self.template if gene.course_id == "LEC"]
        lab_genes = [gene for gene in self.template if gene.course_id == "LAB"]
        self.assertEqual(len(lecture_genes), 2)
        self.assertEqual(len(lab_genes), 1)
        self.assertEqual(lab_genes[0].duration, 2)
        self.assertEqual(len(chromosome_to_timetable(self.template).assignments), 3)

    def test_initial_population_contains_only_hard_valid_schedules(self):
        population = initialize_population(self.dataset, 4, self.rng, repair_attempts=20)
        self.assertEqual(len(population), 4)
        for chromosome in population:
            self.assertEqual(find_all_hard_violations(chromosome_to_timetable(chromosome), self.dataset), [])

    def test_tournament_selection_returns_a_candidate_from_population(self):
        population = initialize_population(self.dataset, 4, self.rng)
        costs = [10.0, 2.0, 8.0, 4.0]
        selected = select_parent(population, costs, self.rng, selection_pressure=4)
        self.assertIn(selected, population)
        self.assertEqual(selected, population[1])

    def test_crossover_keeps_gene_requirements_aligned(self):
        population = initialize_population(self.dataset, 2, self.rng)
        first, second = crossover_chromosomes(population[0], population[1], self.rng, 1.0)
        self.assertEqual(len(first), len(self.template))
        self.assertEqual(
            [(gene.course_id, gene.section_id, gene.meeting_number, gene.duration) for gene in first],
            [(gene.course_id, gene.section_id, gene.meeting_number, gene.duration) for gene in self.template],
        )
        self.assertEqual(len(second), len(self.template))

    def test_mutation_changes_placement_without_changing_course_or_duration(self):
        chromosome = initialize_population(self.dataset, 1, self.rng)[0]
        mutated = mutate_chromosome(chromosome, self.dataset, self.rng, mutation_rate=1.0)
        self.assertEqual(
            [(gene.course_id, gene.section_id, gene.duration) for gene in mutated],
            [(gene.course_id, gene.section_id, gene.duration) for gene in chromosome],
        )
        self.assertNotEqual(mutated, chromosome)

    def test_repair_resolves_a_clash_and_preserves_contact_hours(self):
        chromosome = initialize_population(self.dataset, 1, self.rng)[0]
        conflicted = list(chromosome)
        conflicted[1] = conflicted[1].with_placement(
            teacher_id=conflicted[0].teacher_id,
            room_id=conflicted[0].room_id,
            day=conflicted[0].day,
            start_period=conflicted[0].start_period,
        )
        repaired = repair_chromosome(conflicted, self.dataset, self.rng, max_attempts=40)
        self.assertIsNotNone(repaired)
        self.assertEqual(find_all_hard_violations(chromosome_to_timetable(repaired), self.dataset), [])
        self.assertEqual(
            [(gene.course_id, gene.section_id, gene.meeting_number, gene.duration) for gene in repaired],
            [(gene.course_id, gene.section_id, gene.meeting_number, gene.duration) for gene in self.template],
        )

    def test_initialization_fails_when_a_required_room_type_is_missing(self):
        self.dataset.rooms = self.dataset.rooms.loc[self.dataset.rooms.room_type.eq("lecture")]
        with self.assertRaises(NoFeasibleTimetableError):
            initialize_population(self.dataset, 2, self.rng)


class GeneticAlgorithmRunTests(unittest.TestCase):
    def test_run_is_feasible_tracks_elitism_and_saves_artifacts(self):
        dataset = make_ga_dataset()
        config = GeneticAlgorithmConfig(
            population_size=6,
            generations=4,
            mutation_rate=0.2,
            crossover_rate=0.8,
            selection_pressure=3,
            elitism_count=1,
            random_seed=41,
            repair_attempts=30,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = run_genetic_algorithm(dataset, config, output_directory=temporary_directory)
            costs = [float(row["best_cost"]) for row in result.convergence_history]
            self.assertEqual(find_all_hard_violations(result.best_timetable, dataset), [])
            self.assertEqual(result.best_cost, costs[-1])
            self.assertEqual(len(result.convergence_history), result.generations_completed + 1)
            self.assertEqual(costs, sorted(costs))
            for name in (
                "ga_best_timetable.csv", "ga_convergence.csv", "ga_run.json", "ga_convergence.png"
            ):
                self.assertTrue((Path(temporary_directory) / name).is_file())

    def test_zero_generation_run_stops_after_initial_population(self):
        dataset = make_ga_dataset()
        config = GeneticAlgorithmConfig(population_size=3, generations=0, random_seed=3)
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = run_genetic_algorithm(dataset, config, output_directory=temporary_directory)
        self.assertEqual(result.generations_completed, 0)
        self.assertEqual(len(result.convergence_history), 1)

    def test_patience_stops_a_run_without_new_best_cost(self):
        dataset = make_ga_dataset()
        config = GeneticAlgorithmConfig(
            population_size=4,
            generations=20,
            mutation_rate=0,
            crossover_rate=0,
            selection_pressure=1,
            early_stopping_patience=1,
            random_seed=5,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = run_genetic_algorithm(dataset, config, output_directory=temporary_directory)
        self.assertEqual(result.generations_completed, 1)

    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            GeneticAlgorithmConfig(population_size=1)
        with self.assertRaises(ValueError):
            GeneticAlgorithmConfig(mutation_rate=1.5)


if __name__ == "__main__":
    unittest.main()
