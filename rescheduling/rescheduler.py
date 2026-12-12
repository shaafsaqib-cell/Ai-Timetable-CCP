"""Minimally move assignments affected by teacher or room disruptions."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Literal

import pandas as pd

from algorithms.chromosome import ScheduledClassGene, chromosome_to_timetable
from algorithms.genetic_algorithm import get_valid_placements_for_gene
from constraints.hard_constraints import calculate_assignment_hours, find_all_hard_violations
from data.loader import UniversityDataset
from models.timetable import Assignment, Timetable


class ReschedulingError(RuntimeError):
    """Raised when a disruption cannot be repaired without breaking rules."""


def _split_ids(value: object) -> set[str]:
    if pd.isna(value) or not str(value).strip():
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def _assignment_slots(assignment: Assignment, slots: pd.DataFrame) -> set[str]:
    """Find the slot IDs occupied by an assignment."""
    numbers = range(assignment.start_period, assignment.start_period + assignment.duration)
    return set(
        slots.loc[
            slots["day"].astype(str).eq(assignment.day)
            & pd.to_numeric(slots["slot_number"], errors="coerce").isin(numbers),
            "time_slot_id",
        ].astype(str)
    )


def _to_gene(assignment: Assignment, meeting_number: int) -> ScheduledClassGene:
    """Adapt an existing assignment to the shared gene model."""
    return ScheduledClassGene(
        course_id=assignment.course_id,
        section_id=assignment.section_id,
        meeting_number=meeting_number,
        teacher_id=assignment.teacher_id,
        room_id=assignment.room_id,
        day=assignment.day,
        start_period=assignment.start_period,
        duration=assignment.duration,
    )


def _overlaps_any(
    candidate: ScheduledClassGene,
    already_placed: list[ScheduledClassGene],
    dataset: UniversityDataset,
) -> bool:
    """Check the candidate against fixed and already repaired assignments."""
    start = candidate.start_period
    end = start + candidate.duration
    teacher_matches = [
        other for other in already_placed
        if other.teacher_id == candidate.teacher_id and other.day == candidate.day
    ]
    teacher = dataset.teachers.loc[
        dataset.teachers["teacher_id"].astype(str).eq(candidate.teacher_id)
    ]
    if not teacher.empty:
        try:
            maximum = float(teacher.iloc[0]["max_daily_teaching_hours"])
        except (KeyError, TypeError, ValueError):
            maximum = float("inf")
        total_hours = calculate_assignment_hours(candidate.to_assignment(), dataset)
        total_hours += sum(
            calculate_assignment_hours(item.to_assignment(), dataset)
            for item in teacher_matches
        )
        if total_hours > maximum + 1e-9:
            return True
    for other in already_placed:
        if other.day != candidate.day:
            continue
        other_end = other.start_period + other.duration
        overlap = start < other_end and other.start_period < end
        if overlap and (
            candidate.teacher_id == other.teacher_id
            or candidate.room_id == other.room_id
            or candidate.section_id == other.section_id
        ):
            return True
    return False


def reschedule_after_disruption(
    timetable: Timetable,
    dataset: UniversityDataset,
    resource_type: Literal["teacher", "room"],
    unavailable_resource_id: str,
    *,
    unavailable_slots: set[str] | None = None,
    max_attempts: int = 40,
    random_seed: int | None = None,
) -> Timetable:
    """Repair only assignments that use an unavailable teacher or closed room.

    For a teacher, pass ``unavailable_slots`` to limit the disruption to those
    periods. If it is omitted, that teacher is treated as unavailable all week.
    A closed room is removed from the candidate room set for the repair. All
    unaffected assignments remain fixed.
    """
    if resource_type not in {"teacher", "room"}:
        raise ValueError("resource_type must be 'teacher' or 'room'.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    original_issues = find_all_hard_violations(timetable, dataset)
    if original_issues:
        raise ReschedulingError(
            "The timetable must be valid before repair:\n- " + "\n- ".join(original_issues)
        )

    adjusted = UniversityDataset(
        courses=dataset.courses.copy(),
        sections=dataset.sections.copy(),
        teachers=dataset.teachers.copy(),
        rooms=dataset.rooms.copy(),
        time_slots=dataset.time_slots.copy(),
    )
    if resource_type == "teacher":
        teacher_mask = adjusted.teachers["teacher_id"].astype(str).eq(unavailable_resource_id)
        if not teacher_mask.any():
            raise ValueError(f"Teacher '{unavailable_resource_id}' was not found.")
        old_availability = _split_ids(
            adjusted.teachers.loc[teacher_mask, "available_time_slots"].iloc[0]
        )
        blocked_slots = set(unavailable_slots) if unavailable_slots is not None else old_availability
        unknown_slots = blocked_slots - set(adjusted.time_slots["time_slot_id"].astype(str))
        if unknown_slots:
            raise ValueError(f"Unknown time slot IDs: {', '.join(sorted(unknown_slots))}.")
        adjusted.teachers.loc[teacher_mask, "available_time_slots"] = ";".join(
            sorted(old_availability - blocked_slots)
        )
    else:
        room_mask = adjusted.rooms["room_id"].astype(str).eq(unavailable_resource_id)
        if not room_mask.any():
            raise ValueError(f"Room '{unavailable_resource_id}' was not found.")
        adjusted.rooms = adjusted.rooms.loc[~room_mask].reset_index(drop=True)
        blocked_slots = set()

    affected_indices: list[int] = []
    for index, assignment in enumerate(timetable.assignments):
        if resource_type == "room" and assignment.room_id == unavailable_resource_id:
            affected_indices.append(index)
        elif resource_type == "teacher" and assignment.teacher_id == unavailable_resource_id:
            if unavailable_slots is None or _assignment_slots(assignment, dataset.time_slots) & blocked_slots:
                affected_indices.append(index)

    if not affected_indices:
        return Timetable(list(timetable.assignments))

    meeting_counts: dict[tuple[str, str], int] = defaultdict(int)
    genes_by_index: dict[int, ScheduledClassGene] = {}
    for index, assignment in enumerate(timetable.assignments):
        key = (assignment.course_id, assignment.section_id)
        meeting_counts[key] += 1
        genes_by_index[index] = _to_gene(assignment, meeting_counts[key])

    fixed_indices = [index for index in range(len(timetable.assignments)) if index not in affected_indices]
    fixed_genes = [genes_by_index[index] for index in fixed_indices]
    options_by_index = {
        index: get_valid_placements_for_gene(genes_by_index[index], adjusted)
        for index in affected_indices
    }
    no_options = [index for index, options in options_by_index.items() if not options]
    if no_options:
        affected = timetable.assignments[no_options[0]]
        raise ReschedulingError(
            f"No eligible teacher, room, and time remain for course '{affected.course_id}' "
            f"in section '{affected.section_id}'."
        )

    repair_order = sorted(
        affected_indices,
        key=lambda index: (len(options_by_index[index]), -genes_by_index[index].duration),
    )
    rng = random.Random(random_seed)
    repaired: dict[int, ScheduledClassGene] | None = None

    for _ in range(max_attempts):
        placed = list(fixed_genes)
        new_assignments: dict[int, ScheduledClassGene] = {}
        order = list(repair_order)
        rng.shuffle(order)
        order.sort(key=lambda index: (len(options_by_index[index]), -genes_by_index[index].duration))
        success = True
        for index in order:
            gene = genes_by_index[index]
            options = list(options_by_index[index])
            rng.shuffle(options)
            original = (gene.teacher_id, gene.room_id, gene.day, gene.start_period)
            options.sort(key=lambda option: (
                option.teacher_id != original[0]
                or option.room_id != original[1]
                or option.day != original[2]
                or option.start_period != original[3]
            ))
            choice = next((
                option for option in options
                if not _overlaps_any(
                    gene.with_placement(
                        teacher_id=option.teacher_id,
                        room_id=option.room_id,
                        day=option.day,
                        start_period=option.start_period,
                    ),
                    placed,
                    adjusted,
                )
            ), None)
            if choice is None:
                success = False
                break
            placed_gene = gene.with_placement(
                teacher_id=choice.teacher_id,
                room_id=choice.room_id,
                day=choice.day,
                start_period=choice.start_period,
            )
            placed.append(placed_gene)
            new_assignments[index] = placed_gene

        if success:
            repaired = new_assignments
            break

    if repaired is None:
        raise ReschedulingError(
            "Could not find a feasible repair while keeping unaffected assignments fixed."
        )

    combined = [
        (repaired[index] if index in repaired else genes_by_index[index]).to_assignment()
        for index in range(len(timetable.assignments))
    ]
    result = Timetable(combined)
    final_issues = find_all_hard_violations(result, dataset)
    if final_issues:
        raise ReschedulingError(
            "Repair result failed hard validation:\n- " + "\n- ".join(final_issues)
        )
    return result
