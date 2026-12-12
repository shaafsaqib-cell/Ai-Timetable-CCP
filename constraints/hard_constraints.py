"""Independent checks for timetable rules that may never be violated."""

from __future__ import annotations

from collections import defaultdict
from datetime import time as clock_time
from math import isclose, isfinite

import pandas as pd

from data.loader import UniversityDataset
from models.timetable import Assignment, Timetable


def _id_list(value: object) -> set[str]:
    """Parse a semicolon-separated list from a CSV cell."""
    if pd.isna(value) or not str(value).strip():
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def _row_by_id(frame: pd.DataFrame, column: str, value: str) -> pd.Series | None:
    """Find one row by its identifier, returning None when it is absent."""
    matches = frame.loc[frame[column].astype(str).str.strip().eq(str(value).strip())]
    return None if matches.empty else matches.iloc[0]


def _periods(assignment: Assignment) -> range:
    """Return each occupied period number for one assignment."""
    if not isinstance(assignment.start_period, int) or not isinstance(assignment.duration, int):
        return range(0)
    if assignment.duration < 1:
        return range(0)
    return range(assignment.start_period, assignment.start_period + assignment.duration)


def calculate_assignment_hours(assignment: Assignment, dataset: UniversityDataset) -> float:
    """Sum actual clock hours occupied by a meeting's timetable periods."""
    total = 0.0
    for period in _periods(assignment):
        rows = dataset.time_slots.loc[
            dataset.time_slots["day"].astype(str).eq(assignment.day)
            & pd.to_numeric(dataset.time_slots["slot_number"], errors="coerce").eq(period)
        ]
        if rows.empty:
            continue
        try:
            start = clock_time.fromisoformat(str(rows.iloc[0]["start_time"]))
            end = clock_time.fromisoformat(str(rows.iloc[0]["end_time"]))
        except (TypeError, ValueError):
            continue  # Invalid slot times are reported by dataset validation.
        duration_minutes = (end.hour * 60 + end.minute) - (start.hour * 60 + start.minute)
        if duration_minutes > 0:
            total += duration_minutes / 60.0
    return total


def _overlap(first: Assignment, second: Assignment) -> bool:
    """Return whether two assignments overlap on the same weekday."""
    if not all(
        isinstance(value, int)
        for value in (first.start_period, first.duration, second.start_period, second.duration)
    ):
        return False
    return (
        first.day == second.day
        and first.start_period < second.start_period + second.duration
        and second.start_period < first.start_period + first.duration
    )


def find_invalid_assignment_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Find unknown references and assignments outside the configured grid."""
    issues: list[str] = []
    valid_days = set(dataset.time_slots["day"].astype(str))
    periods_by_day = {
        str(day): set(pd.to_numeric(group["slot_number"], errors="coerce").dropna().astype(int))
        for day, group in dataset.time_slots.groupby("day")
    }

    for number, assignment in enumerate(timetable.assignments, start=1):
        label = f"Assignment {number} ({assignment.course_id}/{assignment.section_id})"
        course = _row_by_id(dataset.courses, "course_id", assignment.course_id)
        section = _row_by_id(dataset.sections, "section_id", assignment.section_id)
        teacher = _row_by_id(dataset.teachers, "teacher_id", assignment.teacher_id)
        room = _row_by_id(dataset.rooms, "room_id", assignment.room_id)
        if course is None:
            issues.append(f"{label}: course ID '{assignment.course_id}' does not exist.")
        if section is None:
            issues.append(f"{label}: section ID '{assignment.section_id}' does not exist.")
        elif course is not None and assignment.course_id not in _id_list(section["enrolled_courses"]):
            issues.append(f"{label}: section is not enrolled in this course.")
        if teacher is None:
            issues.append(f"{label}: teacher ID '{assignment.teacher_id}' does not exist.")
        elif course is not None and assignment.course_id not in _id_list(teacher["assigned_courses"]):
            issues.append(f"{label}: teacher is not assigned to this course.")
        if room is None:
            issues.append(f"{label}: room ID '{assignment.room_id}' does not exist.")

        if assignment.day not in valid_days:
            issues.append(f"{label}: day '{assignment.day}' is not in the configured week.")
        elif not isinstance(assignment.start_period, int) or not isinstance(assignment.duration, int):
            issues.append(f"{label}: start period and duration must be whole numbers.")
        elif assignment.start_period < 1 or assignment.duration < 1:
            issues.append(f"{label}: start period and duration must be positive.")
        elif not set(_periods(assignment)).issubset(periods_by_day.get(assignment.day, set())):
            issues.append(f"{label}: occupied periods fall outside the configured day.")
    return issues


def find_duplicate_assignment_violations(
    timetable: Timetable, dataset: UniversityDataset | None = None
) -> list[str]:
    """Report exact duplicate rows even when clash checks also catch them."""
    seen: set[tuple[object, ...]] = set()
    duplicates: list[str] = []
    for assignment in timetable.assignments:
        signature = (
            assignment.course_id,
            assignment.section_id,
            assignment.teacher_id,
            assignment.room_id,
            assignment.day,
            assignment.start_period,
            assignment.duration,
        )
        if signature in seen:
            duplicates.append(
                f"Course '{assignment.course_id}' for section '{assignment.section_id}' "
                f"has an exact duplicate assignment on {assignment.day}, period {assignment.start_period}."
            )
        else:
            seen.add(signature)
    return duplicates


def _find_clashes(timetable: Timetable, resource_attribute: str, resource_name: str) -> list[str]:
    """Shared overlap check used by the teacher, room, and section rules."""
    issues: list[str] = []
    for index, first in enumerate(timetable.assignments):
        resource_id = getattr(first, resource_attribute)
        for second in timetable.assignments[index + 1 :]:
            if (
                resource_id == getattr(second, resource_attribute)
                and _overlap(first, second)
            ):
                issues.append(
                    f"{resource_name} '{resource_id}' has overlapping classes on {first.day}, "
                    f"period(s) {max(first.start_period, second.start_period)}."
                )
    return issues


def find_teacher_clashes(timetable: Timetable, dataset: UniversityDataset | None = None) -> list[str]:
    """Find cases where a teacher is assigned to overlapping classes."""
    return _find_clashes(timetable, "teacher_id", "Teacher")


def find_room_clashes(timetable: Timetable, dataset: UniversityDataset | None = None) -> list[str]:
    """Find cases where a room is assigned to overlapping classes."""
    return _find_clashes(timetable, "room_id", "Room")


def find_section_clashes(timetable: Timetable, dataset: UniversityDataset | None = None) -> list[str]:
    """Find cases where a section is assigned to overlapping classes."""
    return _find_clashes(timetable, "section_id", "Section")


def find_room_capacity_violations(timetable: Timetable, dataset: UniversityDataset) -> list[str]:
    """Find rooms that cannot hold the enrolled section."""
    issues: list[str] = []
    for assignment in timetable.assignments:
        room = _row_by_id(dataset.rooms, "room_id", assignment.room_id)
        section = _row_by_id(dataset.sections, "section_id", assignment.section_id)
        if room is None or section is None:
            continue  # Missing references are reported by find_invalid_assignment_violations.
        try:
            capacity = float(room["room_capacity"])
            enrollment = float(section["student_count"])
        except (TypeError, ValueError):
            issues.append(f"Room '{assignment.room_id}' or section '{assignment.section_id}' has invalid capacity data.")
            continue
        if not isfinite(capacity) or not isfinite(enrollment) or capacity < enrollment:
            issues.append(
                f"Room '{assignment.room_id}' capacity {capacity:g} is below section "
                f"'{assignment.section_id}' enrollment {enrollment:g}."
            )
    return issues


def find_room_type_violations(timetable: Timetable, dataset: UniversityDataset) -> list[str]:
    """Require lab courses in labs and lecture courses in lecture rooms."""
    issues: list[str] = []
    for assignment in timetable.assignments:
        course = _row_by_id(dataset.courses, "course_id", assignment.course_id)
        room = _row_by_id(dataset.rooms, "room_id", assignment.room_id)
        if course is None or room is None:
            continue
        required = str(course["course_type"]).strip().lower()
        actual = str(room["room_type"]).strip().lower()
        if required != actual:
            issues.append(
                f"Course '{assignment.course_id}' requires a {required} room, "
                f"but room '{assignment.room_id}' is {actual}."
            )
    return issues


def find_teacher_availability_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Require each teacher to be available for every occupied period."""
    issues: list[str] = []
    slots = dataset.time_slots.copy()
    slots["slot_number"] = pd.to_numeric(slots["slot_number"], errors="coerce")
    for assignment in timetable.assignments:
        teacher = _row_by_id(dataset.teachers, "teacher_id", assignment.teacher_id)
        if teacher is None:
            continue
        available = _id_list(teacher["available_time_slots"])
        for period in _periods(assignment):
            rows = slots.loc[
                slots["day"].astype(str).eq(assignment.day)
                & slots["slot_number"].eq(period)
            ]
            if rows.empty:
                continue
            slot = rows.iloc[0]
            slot_id = str(slot["time_slot_id"])
            can_schedule = str(slot.get("is_schedulable", "true")).strip().lower() == "true"
            if not can_schedule or slot_id not in available:
                issues.append(
                    f"Teacher '{assignment.teacher_id}' is unavailable on {assignment.day}, "
                    f"period {period} ({slot_id})."
                )
    return issues


def find_teacher_daily_limit_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Keep each teacher's daily clock-hour load within their stated maximum."""
    loads: dict[tuple[str, str], float] = defaultdict(float)
    for assignment in timetable.assignments:
        loads[(assignment.teacher_id, assignment.day)] += calculate_assignment_hours(assignment, dataset)
    issues = []
    for (teacher_id, day), hours in loads.items():
        teacher = _row_by_id(dataset.teachers, "teacher_id", teacher_id)
        if teacher is None:
            continue
        try:
            maximum = float(teacher["max_daily_teaching_hours"])
        except (KeyError, TypeError, ValueError):
            continue  # Dataset validation reports malformed limits.
        if hours > maximum + 1e-9:
            issues.append(
                f"Teacher '{teacher_id}' is assigned {hours:g} teaching hours on {day}; "
                f"the daily maximum is {maximum:g}."
            )
    return issues


def find_weekly_contact_hour_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Require every enrolled course offering to receive its weekly periods.

    For this project, one occupied timetable period counts as one weekly
    contact-hour unit. Multi-period assignments contribute their full duration.
    """
    issues: list[str] = []
    scheduled: dict[tuple[str, str], int] = defaultdict(int)
    for assignment in timetable.assignments:
        if isinstance(assignment.duration, int) and assignment.duration > 0:
            scheduled[(assignment.section_id, assignment.course_id)] += assignment.duration

    for _, section in dataset.sections.iterrows():
        for course_id in _id_list(section["enrolled_courses"]):
            course = _row_by_id(dataset.courses, "course_id", course_id)
            if course is None:
                continue
            try:
                required = float(course["weekly_contact_hours"])
            except (TypeError, ValueError):
                issues.append(f"Course '{course_id}' has invalid weekly_contact_hours.")
                continue
            actual = scheduled.get((str(section["section_id"]), course_id), 0)
            if not isclose(actual, required):
                issues.append(
                    f"Course '{course_id}' for section '{section['section_id']}' receives "
                    f"{actual:g} contact periods; {required:g} are required."
                )
    return issues


def find_consecutive_lab_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Require each consecutive lab offering to be one full contiguous block."""
    issues: list[str] = []
    assignments_by_offering: dict[tuple[str, str], list[Assignment]] = defaultdict(list)
    for assignment in timetable.assignments:
        assignments_by_offering[(assignment.section_id, assignment.course_id)].append(assignment)

    for _, section in dataset.sections.iterrows():
        for course_id in _id_list(section["enrolled_courses"]):
            course = _row_by_id(dataset.courses, "course_id", course_id)
            if course is None or str(course["course_type"]).strip().lower() != "lab":
                continue
            try:
                three_credit_lab = float(course["credit_hours"]) == 3
            except (TypeError, ValueError):
                three_credit_lab = False
            explicitly_requires_block = (
                "requires_consecutive_periods" in course.index
                and str(course["requires_consecutive_periods"]).strip().lower() in {"true", "1", "yes"}
            )
            if not (three_credit_lab or explicitly_requires_block):
                continue
            required_assignments = assignments_by_offering.get((str(section["section_id"]), course_id), [])
            try:
                required_duration = float(course["weekly_contact_hours"])
            except (TypeError, ValueError):
                continue  # Dataset validation reports malformed course data.
            if (
                len(required_assignments) != 1
                or not isinstance(required_assignments[0].duration, int)
                or required_assignments[0].duration != required_duration
            ):
                issues.append(
                    f"Lab course '{course_id}' for section '{section['section_id']}' must be "
                    f"scheduled as one consecutive block of {required_duration:g} periods."
                )
    return issues


def find_friday_prayer_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Keep every period marked as the Friday prayer break unassigned."""
    prayer = dataset.time_slots.loc[
        dataset.time_slots["break_name"].astype(str).str.strip().str.lower().eq("friday prayer")
    ]
    if prayer.empty:
        prayer = dataset.time_slots.loc[
            dataset.time_slots["day"].astype(str).eq("Friday")
            & dataset.time_slots["is_schedulable"].astype(str).str.lower().eq("false")
        ]
    blocked: set[tuple[str, int]] = set()
    for row in prayer.itertuples():
        try:
            blocked.add((str(row.day), int(float(row.slot_number))))
        except (TypeError, ValueError):
            continue
    issues: list[str] = []
    for assignment in timetable.assignments:
        for period in _periods(assignment):
            if (assignment.day, period) in blocked:
                issues.append(
                    f"Course '{assignment.course_id}' is scheduled during the Friday prayer break "
                    f"(period {period})."
                )
    return issues


HARD_CONSTRAINTS = (
    find_invalid_assignment_violations,
    find_duplicate_assignment_violations,
    find_teacher_clashes,
    find_room_clashes,
    find_section_clashes,
    find_room_capacity_violations,
    find_room_type_violations,
    find_teacher_availability_violations,
    find_teacher_daily_limit_violations,
    find_weekly_contact_hour_violations,
    find_consecutive_lab_violations,
    find_friday_prayer_violations,
)


def find_all_hard_violations(timetable: Timetable, dataset: UniversityDataset) -> list[str]:
    """Return explanations for all hard-constraint violations."""
    violations: list[str] = []
    for check in HARD_CONSTRAINTS:
        if check in {
            find_duplicate_assignment_violations,
            find_teacher_clashes,
            find_room_clashes,
            find_section_clashes,
        }:
            violations.extend(check(timetable))
        else:
            violations.extend(check(timetable, dataset))
    return violations


def find_hard_constraint_violations(
    timetable: Timetable, dataset: UniversityDataset
) -> list[str]:
    """Backward-friendly public name for the complete hard-rule report."""
    return find_all_hard_violations(timetable, dataset)
