"""Tests for SA cooling, neighbors, feasibility, and saved run history."""

from pathlib import Path
import math
import random
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd

from algorithms.chromosome import chromosome_to_timetable
from algorithms.genetic_algorithm import initialize_population
from algorithms.simulated_annealing import (
    SimulatedAnnealingConfig,
    acceptance_probability,
    generate_neighbor,
    run_simulated_annealing,
)
from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalty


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


class SimulatedAnnealingFunctionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = make_ga_dataset()
        self.rng = random.Random(29)
        self.current = initialize_population(self.dataset, 1, self.rng)[0]

    def test_acceptance_probability_matches_simulated_annealing_formula(self):
        self.assertAlmostEqual(acceptance_probability(2.0, 4.0), math.exp(-0.5))
        self.assertEqual(acceptance_probability(-1.0, 4.0), 1.0)
        self.assertEqual(acceptance_probability(0.0, 4.0), 1.0)

    def test_reassignment_neighbor_is_hard_feasible_and_preserves_requirements(self):
        neighbor = generate_neighbor(
            self.current,
            self.dataset,
            self.rng,
            operation="reassignment",
            repair_attempts=20,
            neighbor_attempts=10,
        )
        self.assertIsNotNone(neighbor)
        chromosome, operation = neighbor
        self.assertEqual(operation, "reassignment")
        self.assertEqual(find_all_hard_violations(chromosome_to_timetable(chromosome), self.dataset), [])
        self.assertEqual(
            [(gene.course_id, gene.section_id, gene.meeting_number, gene.duration) for gene in chromosome],
            [(gene.course_id, gene.section_id, gene.meeting_number, gene.duration) for gene in self.current],
        )

    def test_swap_neighbor_is_hard_feasible(self):
        neighbor = generate_neighbor(
            self.current,
            self.dataset,
            self.rng,
            operation="swap",
            repair_attempts=20,
            neighbor_attempts=10,
        )
        self.assertIsNotNone(neighbor)
        chromosome, operation = neighbor
        self.assertEqual(operation, "swap")
        self.assertEqual(find_all_hard_violations(chromosome_to_timetable(chromosome), self.dataset), [])

    def test_invalid_temperature_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            SimulatedAnnealingConfig(initial_temperature=0)
        with self.assertRaises(ValueError):
            SimulatedAnnealingConfig(cooling_rate=1)
        with self.assertRaises(ValueError):
            SimulatedAnnealingConfig(minimum_temperature=10)


class SimulatedAnnealingRunTests(unittest.TestCase):
    def test_run_saves_best_schedule_histories_runtime_and_graph(self):
        dataset = make_ga_dataset()
        config = SimulatedAnnealingConfig(
            initial_temperature=1.0,
            cooling_rate=0.5,
            minimum_temperature=0.2,
            iterations_per_temperature=2,
            max_temperature_steps=10,
            repair_attempts=20,
            neighbor_attempts=5,
            random_seed=13,
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = run_simulated_annealing(dataset, config, output_directory=temporary_directory)
            self.assertEqual(find_all_hard_violations(result.best_timetable, dataset), [])
            self.assertAlmostEqual(
                calculate_soft_penalty(result.best_timetable, dataset), result.best_cost
            )
            self.assertGreaterEqual(result.runtime_seconds, 0)
            self.assertEqual(result.iterations_completed, len(result.iteration_history))
            self.assertEqual(len(result.cost_history), result.iterations_completed + 1)
            for name in (
                "sa_best_timetable.csv",
                "sa_iteration_history.csv",
                "sa_cost_history.csv",
                "sa_run.json",
                "sa_convergence.png",
            ):
                self.assertTrue((Path(temporary_directory) / name).is_file())


if __name__ == "__main__":
    unittest.main()
