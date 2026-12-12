"""Weighted preference scores for schedules that are being optimized."""

from __future__ import annotations

from collections import defaultdict

import pandas as pd

from data.loader import UniversityDataset
from models.timetable import Assignment, Timetable


DEFAULT_SOFT_WEIGHTS = {
    "student_gaps": 5.0,
    "long_lecture_streaks": 3.0,
    "teacher_preferences": 2.0,
    "repeated_course_same_day": 3.0,
    "room_changes": 1.0,
    "teacher_workload_imbalance": 1.0,
    "last_slot_lectures": 2.0,
    "csp_and_events": 4.0,
}


def _periods(assignment: Assignment) -> range:
    """Return occupied period numbers for one assignment."""
    if not isinstance(assignment.start_period, int) or not isinstance(assignment.duration, int):
        return range(0)
    if assignment.duration < 1:
        return range(0)
    return range(assignment.start_period, assignment.start_period + assignment.duration)


def _id_list(value: object) -> set[str]:
    """Parse semicolon-separated IDs from CSV cells."""
    if pd.isna(value) or not str(value).strip():
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def _row_by_id(frame: pd.DataFrame, column: str, value: str) -> pd.Series | None:
    matches = frame.loc[frame[column].astype(str).str.strip().eq(str(value).strip())]
    return None if matches.empty else matches.iloc[0]


def calculate_student_gap_penalty(timetable: Timetable, dataset: UniversityDataset) -> float:
    """Count empty periods between the first and last class for each section-day."""
    occupied: dict[tuple[str, str], set[int]] = defaultdict(set)
    for assignment in timetable.assignments:
        occupied[(assignment.section_id, assignment.day)].update(_periods(assignment))
    return float(sum(max(periods) - min(periods) + 1 - len(periods) for periods in occupied.values() if periods))


def calculate_long_lecture_streak_penalty(timetable: Timetable, dataset: UniversityDataset) -> float:
    """Count lecture periods beyond three consecutive periods per section-day."""
    lecture_periods: dict[tuple[str, str], set[int]] = defaultdict(set)
    for assignment in timetable.assignments:
        course = _row_by_id(dataset.courses, "course_id", assignment.course_id)
        if course is not None and str(course["course_type"]).strip().lower() == "lecture":
            lecture_periods[(assignment.section_id, assignment.day)].update(_periods(assignment))

    excess = 0
    for periods in lecture_periods.values():
        streak = 0
        previous = None
        for period in sorted(periods):
            streak = streak + 1 if previous is not None and period == previous + 1 else 1
            excess += int(streak > 3)
            previous = period
    return float(excess)


def calculate_teacher_preference_penalty(timetable: Timetable, dataset: UniversityDataset) -> float:
    """Count occupied periods outside a teacher's declared preferences."""
    slot_lookup = {
        (str(row.day), int(float(row.slot_number))): str(row.time_slot_id)
        for row in dataset.time_slots.itertuples()
        if pd.notna(row.slot_number)
    }
    penalty = 0
    for assignment in timetable.assignments:
        teacher = _row_by_id(dataset.teachers, "teacher_id", assignment.teacher_id)
        if teacher is None:
            continue
        preferred = _id_list(teacher["preferred_time_slots"])
        if not preferred:
            continue  # No declared preferences means no preference penalty.
        for period in _periods(assignment):
            slot_id = slot_lookup.get((assignment.day, period))
            if slot_id is not None and slot_id not in preferred:
                penalty += 1
    return float(penalty)


def calculate_repeated_course_same_day_penalty(
    timetable: Timetable, dataset: UniversityDataset
) -> float:
    """Penalize multiple weekly meetings of one course on the same day."""
    meetings: dict[tuple[str, str, str], int] = defaultdict(int)
    for assignment in timetable.assignments:
        meetings[(assignment.section_id, assignment.course_id, assignment.day)] += 1
    return float(sum(max(0, count - 1) for count in meetings.values()))


def calculate_room_change_penalty(timetable: Timetable, dataset: UniversityDataset) -> float:
    """Count room changes between neighboring daily classes for each section."""
    by_section_day: dict[tuple[str, str], list[Assignment]] = defaultdict(list)
    for assignment in timetable.assignments:
        by_section_day[(assignment.section_id, assignment.day)].append(assignment)

    changes = 0
    for assignments in by_section_day.values():
        ordered = sorted(
            (item for item in assignments if isinstance(item.start_period, int) and isinstance(item.duration, int)),
            key=lambda item: item.start_period,
        )
        for first, second in zip(ordered, ordered[1:]):
            if first.room_id != second.room_id:
                changes += 1
    return float(changes)


def calculate_teacher_workload_imbalance_penalty(
    timetable: Timetable, dataset: UniversityDataset
) -> float:
    """Sum each teacher's variance in occupied periods across weekdays."""
    days = list(dict.fromkeys(dataset.time_slots["day"].astype(str).tolist()))
    teacher_ids = dataset.teachers["teacher_id"].astype(str).tolist()
    workloads: dict[str, dict[str, int]] = {
        teacher_id: {day: 0 for day in days} for teacher_id in teacher_ids
    }
    for assignment in timetable.assignments:
        if not isinstance(assignment.duration, int):
            continue
        workloads.setdefault(assignment.teacher_id, {day: 0 for day in days})
        workloads[assignment.teacher_id][assignment.day] = (
            workloads[assignment.teacher_id].get(assignment.day, 0) + assignment.duration
        )

    total_variance = 0.0
    for daily_counts in workloads.values():
        values = list(daily_counts.values())
        if values:
            average = sum(values) / len(values)
            total_variance += sum((value - average) ** 2 for value in values) / len(values)
    return total_variance


def calculate_last_slot_lecture_penalty(timetable: Timetable, dataset: UniversityDataset) -> float:
    """Count theory periods that occupy the final configured period of a day."""
    last_period_by_day: dict[str, int] = {}
    for day, values in dataset.time_slots.groupby("day")["slot_number"]:
        numeric = pd.to_numeric(values, errors="coerce").dropna()
        if not numeric.empty:
            last_period_by_day[str(day)] = int(numeric.max())
    penalty = 0
    for assignment in timetable.assignments:
        course = _row_by_id(dataset.courses, "course_id", assignment.course_id)
        last_period = last_period_by_day.get(assignment.day)
        if course is None or last_period is None:
            continue
        if str(course["course_type"]).strip().lower() == "lecture":
            penalty += sum(period == last_period for period in _periods(assignment))
    return float(penalty)


def calculate_csp_event_penalty(timetable: Timetable, dataset: UniversityDataset) -> float:
    """Count periods scheduled during slots marked for CSP hours or events."""
    flag_columns = [
        column for column in ("is_csp_hour", "is_university_event")
        if column in dataset.time_slots.columns
    ]
    if not flag_columns:
        return 0.0
    flagged: set[tuple[str, int]] = set()
    for _, slot in dataset.time_slots.iterrows():
        is_flagged = any(str(slot[column]).strip().lower() in {"true", "1", "yes"} for column in flag_columns)
        if is_flagged:
            try:
                flagged.add((str(slot["day"]), int(float(slot["slot_number"]))))
            except (TypeError, ValueError):
                continue
    return float(
        sum(
            (assignment.day, period) in flagged
            for assignment in timetable.assignments
            for period in _periods(assignment)
        )
    )


SOFT_CONSTRAINTS = {
    "student_gaps": calculate_student_gap_penalty,
    "long_lecture_streaks": calculate_long_lecture_streak_penalty,
    "teacher_preferences": calculate_teacher_preference_penalty,
    "repeated_course_same_day": calculate_repeated_course_same_day_penalty,
    "room_changes": calculate_room_change_penalty,
    "teacher_workload_imbalance": calculate_teacher_workload_imbalance_penalty,
    "last_slot_lectures": calculate_last_slot_lecture_penalty,
    "csp_and_events": calculate_csp_event_penalty,
}


def calculate_soft_penalties(
    timetable: Timetable,
    dataset: UniversityDataset,
    weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Return each soft rule's weighted penalty without hard-rule values."""
    chosen_weights = {**DEFAULT_SOFT_WEIGHTS, **(weights or {})}
    return {
        name: check(timetable, dataset) * float(chosen_weights[name])
        for name, check in SOFT_CONSTRAINTS.items()
    }


def calculate_soft_penalty(
    timetable: Timetable,
    dataset: UniversityDataset,
    weights: dict[str, float] | None = None,
) -> float:
    """Return the sum of weighted soft penalties only."""
    return sum(calculate_soft_penalties(timetable, dataset, weights).values())
