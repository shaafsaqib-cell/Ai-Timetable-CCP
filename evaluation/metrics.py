"""Calculate schedule quality metrics from the shared constraint engine."""

from __future__ import annotations

from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import (
    DEFAULT_SOFT_WEIGHTS,
    calculate_soft_penalties,
)
from data.loader import UniversityDataset
from models.timetable import Timetable


def calculate_schedule_metrics(
    timetable: Timetable, dataset: UniversityDataset
) -> dict[str, float]:
    """Return verified hard and soft metrics for one timetable.

    Hard violations remain a separate count; the weighted objective contains
    only soft penalties, consistent with :mod:`evaluation.fitness`.
    """
    violations = find_all_hard_violations(timetable, dataset)
    penalties = calculate_soft_penalties(timetable, dataset)
    return {
        "hard_violations": float(len(violations)),
        "soft_cost": float(sum(penalties.values())),
        "student_idle_gaps": float(penalties["student_gaps"] / DEFAULT_SOFT_WEIGHTS["student_gaps"]),
        "teacher_preference_penalty": float(
            penalties["teacher_preferences"] / DEFAULT_SOFT_WEIGHTS["teacher_preferences"]
        ),
        "teacher_workload_imbalance": float(
            penalties["teacher_workload_imbalance"]
            / DEFAULT_SOFT_WEIGHTS["teacher_workload_imbalance"]
        ),
    }
