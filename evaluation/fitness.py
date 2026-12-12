"""Combine timetable feasibility and soft quality without mixing their scores."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf

from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalties
from data.loader import UniversityDataset
from models.timetable import Timetable


@dataclass
class TimetableEvaluation:
    """Separate hard feasibility findings from weighted soft-goal costs."""

    hard_violations: list[str]
    soft_penalties: dict[str, float]
    soft_cost: float
    total_cost: float

    @property
    def is_feasible(self) -> bool:
        """Whether all non-negotiable scheduling rules pass."""
        return not self.hard_violations


class InfeasibleTimetableError(ValueError):
    """Raised when a caller attempts to accept an invalid final schedule."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = violations
        super().__init__("Timetable has hard-constraint violations:\n- " + "\n- ".join(violations))


def evaluate_timetable(
    timetable: Timetable,
    dataset: UniversityDataset,
    soft_weights: dict[str, float] | None = None,
) -> TimetableEvaluation:
    """Return all hard violations and soft penalties as separate values.

    An infeasible timetable receives infinite total cost; hard violations are
    never converted into, or added to, the soft-penalty dictionary.
    """
    hard_violations = find_all_hard_violations(timetable, dataset)
    soft_penalties = calculate_soft_penalties(timetable, dataset, soft_weights)
    soft_cost = sum(soft_penalties.values())
    total_cost = inf if hard_violations else soft_cost
    return TimetableEvaluation(
        hard_violations=hard_violations,
        soft_penalties=soft_penalties,
        soft_cost=soft_cost,
        total_cost=total_cost,
    )


def calculate_total_cost(
    timetable: Timetable,
    dataset: UniversityDataset,
    soft_weights: dict[str, float] | None = None,
) -> float:
    """Return soft cost for a feasible schedule, otherwise infinity."""
    return evaluate_timetable(timetable, dataset, soft_weights).total_cost


def assert_timetable_is_feasible(timetable: Timetable, dataset: UniversityDataset) -> None:
    """Raise an error with all explanations unless the schedule is valid."""
    violations = find_all_hard_violations(timetable, dataset)
    if violations:
        raise InfeasibleTimetableError(violations)
