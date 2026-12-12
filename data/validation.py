"""Input and cross-file consistency checks for university CSV datasets."""

from __future__ import annotations

from datetime import time as clock_time

import pandas as pd


REQUIRED_COLUMNS = {
    "courses": ["course_id", "course_name", "credit_hours", "course_type", "weekly_contact_hours"],
    "sections": ["section_id", "batch", "student_count", "enrolled_courses"],
    "teachers": ["teacher_id", "teacher_name", "assigned_courses", "available_time_slots", "preferred_time_slots", "max_daily_teaching_hours"],
    "rooms": ["room_id", "room_name", "room_capacity", "room_type"],
    "time_slots": ["time_slot_id", "day", "slot_number", "start_time", "end_time", "is_schedulable", "break_name", "is_csp_hour", "is_university_event"],
}

ID_COLUMNS = {
    "courses": "course_id",
    "sections": "section_id",
    "teachers": "teacher_id",
    "rooms": "room_id",
    "time_slots": "time_slot_id",
}


def check_required_columns(data: pd.DataFrame, required_columns: list[str]) -> list[str]:
    """Return required column names missing from a DataFrame."""
    return [column for column in required_columns if column not in data.columns]


def _split_ids(value: object) -> list[str]:
    """Read a semicolon-separated CSV cell as a list of non-empty IDs."""
    if pd.isna(value) or not str(value).strip():
        return []
    return [item.strip() for item in str(value).split(";") if item.strip()]


def _numeric_issues(
    frame: pd.DataFrame, column: str, label: str, *, minimum: float
) -> list[str]:
    issues: list[str] = []
    values = pd.to_numeric(frame[column], errors="coerce")
    for index, value in values.items():
        if pd.isna(value) or value < minimum:
            issues.append(f"{label} row {index + 2}: {column} must be a number >= {minimum}.")
    return issues


def validate_university_dataset(dataset: object) -> list[str]:
    """Return all discoverable missing-value, ID, and consistency issues.

    The object is expected to expose DataFrames named after each dataset file,
    as provided by :class:`data.loader.UniversityDataset`.
    """
    issues: list[str] = []
    frames: dict[str, pd.DataFrame] = {}
    schema_is_complete = True

    for entity, required in REQUIRED_COLUMNS.items():
        frame = getattr(dataset, entity, None)
        if not isinstance(frame, pd.DataFrame):
            issues.append(f"{entity}: dataset is missing a DataFrame.")
            continue
        frames[entity] = frame
        missing_columns = check_required_columns(frame, required)
        if missing_columns:
            issues.append(f"{entity}: missing required columns: {', '.join(missing_columns)}.")
            schema_is_complete = False
            continue

        # The availability and preference lists are allowed to be empty.
        allowed_empty = set()
        if entity == "teachers":
            allowed_empty.add("preferred_time_slots")
        if entity == "time_slots":
            allowed_empty.add("break_name")
        for column in required:
            if column in allowed_empty:
                continue
            empty_rows = frame.index[frame[column].astype(str).str.strip().eq("")].tolist()
            for index in empty_rows:
                issues.append(f"{entity} row {index + 2}: {column} is missing.")

        id_column = ID_COLUMNS[entity]
        ids = frame[id_column].astype(str).str.strip()
        duplicate_ids = ids[ids.duplicated(keep=False)].unique().tolist()
        if duplicate_ids:
            issues.append(f"{entity}: duplicate {id_column} values: {', '.join(duplicate_ids)}.")

    if len(frames) != len(REQUIRED_COLUMNS) or not schema_is_complete:
        return issues

    courses = frames["courses"]
    sections = frames["sections"]
    teachers = frames["teachers"]
    rooms = frames["rooms"]
    slots = frames["time_slots"]

    for column, label in (("credit_hours", "courses"), ("weekly_contact_hours", "courses")):
        issues.extend(_numeric_issues(courses, column, label, minimum=1))
    issues.extend(_numeric_issues(sections, "student_count", "sections", minimum=1))
    issues.extend(_numeric_issues(teachers, "max_daily_teaching_hours", "teachers", minimum=1))
    issues.extend(_numeric_issues(rooms, "room_capacity", "rooms", minimum=1))
    issues.extend(_numeric_issues(slots, "slot_number", "time_slots", minimum=1))

    for row_index, row in slots.iterrows():
        try:
            start_time = clock_time.fromisoformat(str(row["start_time"]))
            end_time = clock_time.fromisoformat(str(row["end_time"]))
        except (TypeError, ValueError):
            issues.append(f"time_slots row {row_index + 2}: start_time and end_time must use HH:MM values.")
            continue
        if end_time <= start_time:
            issues.append(f"time_slots row {row_index + 2}: end_time must be later than start_time.")

    valid_room_types = {"lecture", "lab"}
    for row_index, value in courses["course_type"].items():
        if str(value).strip().lower() not in valid_room_types:
            issues.append(f"courses row {row_index + 2}: course_type must be 'lecture' or 'lab'.")
    for row_index, value in rooms["room_type"].items():
        if str(value).strip().lower() not in valid_room_types:
            issues.append(f"rooms row {row_index + 2}: room_type must be 'lecture' or 'lab'.")
    for row_index, value in slots["is_schedulable"].items():
        if str(value).strip().lower() not in {"true", "false"}:
            issues.append(f"time_slots row {row_index + 2}: is_schedulable must be true or false.")
    for flag_column in ("is_csp_hour", "is_university_event"):
        for row_index, value in slots[flag_column].items():
            if str(value).strip().lower() not in {"true", "false"}:
                issues.append(
                    f"time_slots row {row_index + 2}: {flag_column} must be true or false."
                )

    course_ids = set(courses["course_id"].astype(str).str.strip())
    section_ids = set(sections["section_id"].astype(str).str.strip())
    teacher_ids = set(teachers["teacher_id"].astype(str).str.strip())
    room_ids = set(rooms["room_id"].astype(str).str.strip())
    slot_ids = set(slots["time_slot_id"].astype(str).str.strip())
    schedulable_ids = set(
        slots.loc[slots["is_schedulable"].astype(str).str.lower().eq("true"), "time_slot_id"]
        .astype(str).str.strip()
    )

    for row_index, row in sections.iterrows():
        unknown = sorted(set(_split_ids(row["enrolled_courses"])) - course_ids)
        if unknown:
            issues.append(f"sections row {row_index + 2}: unknown enrolled course IDs: {', '.join(unknown)}.")

    assigned_course_ids: set[str] = set()
    for row_index, row in teachers.iterrows():
        assigned = set(_split_ids(row["assigned_courses"]))
        assigned_course_ids.update(assigned)
        unknown_courses = sorted(assigned - course_ids)
        if unknown_courses:
            issues.append(f"teachers row {row_index + 2}: unknown assigned course IDs: {', '.join(unknown_courses)}.")

        available = set(_split_ids(row["available_time_slots"]))
        preferred = set(_split_ids(row["preferred_time_slots"]))
        unknown_slots = sorted((available | preferred) - slot_ids)
        if unknown_slots:
            issues.append(f"teachers row {row_index + 2}: unknown time slot IDs: {', '.join(unknown_slots)}.")
        blocked_slots = sorted(available - schedulable_ids)
        if blocked_slots:
            issues.append(f"teachers row {row_index + 2}: availability includes blocked or invalid slots: {', '.join(blocked_slots)}.")
        unavailable_preferences = sorted(preferred - available)
        if unavailable_preferences:
            issues.append(f"teachers row {row_index + 2}: preferred slots must also be available: {', '.join(unavailable_preferences)}.")

    unassigned = sorted(course_ids - assigned_course_ids)
    if unassigned:
        issues.append(f"courses without an assigned teacher: {', '.join(unassigned)}.")

    # Every teacher course assignment should be relevant to at least one section.
    enrolled_course_ids: set[str] = set()
    for value in sections["enrolled_courses"]:
        enrolled_course_ids.update(_split_ids(value))
    no_enrollment = sorted(course_ids - enrolled_course_ids)
    if no_enrollment:
        issues.append(f"courses not enrolled by any section: {', '.join(no_enrollment)}.")

    # Check that each enrolled course has at least one room with the right type
    # and enough capacity for the section.
    numeric_capacities = pd.to_numeric(rooms["room_capacity"], errors="coerce")
    for _, section in sections.iterrows():
        try:
            size = float(section["student_count"])
        except (TypeError, ValueError):
            continue
        for course_id in _split_ids(section["enrolled_courses"]):
            matching_course = courses.loc[courses["course_id"].astype(str).str.strip().eq(course_id)]
            if matching_course.empty:
                continue
            room_type = str(matching_course.iloc[0]["course_type"]).strip().lower()
            has_room = ((rooms["room_type"].astype(str).str.lower() == room_type) & (numeric_capacities >= size)).any()
            if not has_room:
                issues.append(
                    f"section {section['section_id']} course {course_id}: no {room_type} room can hold {int(size)} students."
                )

    # Time slots must describe five days, six unique periods per day, and no
    # schedulable Friday prayer period.
    day_names = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday"}
    found_days = set(slots["day"].astype(str))
    if found_days != day_names:
        issues.append("time_slots: expected Monday through Friday exactly.")
    for day, day_frame in slots.groupby("day"):
        numbers = pd.to_numeric(day_frame["slot_number"], errors="coerce").dropna().astype(int)
        if len(day_frame) != 6 or set(numbers) != {1, 2, 3, 4, 5, 6}:
            issues.append(f"time_slots: {day} must contain exactly slots 1 through 6.")
    prayer_rows = slots[slots["break_name"].astype(str).str.strip().str.lower().eq("friday prayer")]
    prayer_is_schedulable = (
        not prayer_rows.empty
        and str(prayer_rows.iloc[0]["is_schedulable"]).strip().lower() == "true"
    )
    if (
        len(prayer_rows) != 1
        or prayer_is_schedulable
        or (not prayer_rows.empty and str(prayer_rows.iloc[0]["day"]) != "Friday")
    ):
        issues.append("time_slots: require exactly one non-schedulable Friday prayer break.")

    return issues


def validate_csv_frames(frames: dict[str, pd.DataFrame]) -> list[str]:
    """Convenience wrapper for callers holding a mapping of CSV DataFrames."""

    class DatasetView:
        pass

    view = DatasetView()
    for name in REQUIRED_COLUMNS:
        setattr(view, name, frames.get(name))
    return validate_university_dataset(view)
