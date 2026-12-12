"""Unit tests for hard constraint checks and independent soft penalties."""

from types import SimpleNamespace
import unittest

import pandas as pd

from constraints.hard_constraints import (
    find_consecutive_lab_violations,
    find_duplicate_assignment_violations,
    find_friday_prayer_violations,
    find_invalid_assignment_violations,
    find_room_capacity_violations,
    find_room_clashes,
    find_room_type_violations,
    find_section_clashes,
    find_teacher_availability_violations,
    find_teacher_daily_limit_violations,
    find_teacher_clashes,
    find_weekly_contact_hour_violations,
)
from constraints.soft_constraints import (
    calculate_csp_event_penalty,
    calculate_last_slot_lecture_penalty,
    calculate_long_lecture_streak_penalty,
    calculate_repeated_course_same_day_penalty,
    calculate_room_change_penalty,
    calculate_student_gap_penalty,
    calculate_teacher_preference_penalty,
    calculate_teacher_workload_imbalance_penalty,
)
from evaluation.fitness import calculate_total_cost, evaluate_timetable
from evaluation.metrics import calculate_schedule_metrics
from models.timetable import Assignment, Timetable


def make_dataset():
    """Create a small valid campus dataset used by the unit tests."""
    slots = []
    times = [
        ("08:00", "09:00"), ("09:15", "10:15"), ("10:30", "11:30"),
        ("11:45", "12:45"), ("13:00", "14:00"), ("14:15", "15:15"),
    ]
    for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"):
        for number, (start, end) in enumerate(times, start=1):
            prayer = day == "Friday" and number == 3
            slots.append({
                "time_slot_id": f"{day[:3].upper()}_P{number}",
                "day": day,
                "slot_number": number,
                "start_time": start,
                "end_time": end,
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
            {"section_id": "S1", "batch": "BS-2026", "student_count": 20,
             "enrolled_courses": "LEC;LAB"},
        ]),
        teachers=pd.DataFrame([
            {"teacher_id": "T1", "teacher_name": "Teacher One", "assigned_courses": "LEC;LAB",
             "available_time_slots": available, "preferred_time_slots": "MON_P1", "max_daily_teaching_hours": 5},
            {"teacher_id": "T2", "teacher_name": "Teacher Two", "assigned_courses": "LEC;LAB",
             "available_time_slots": available, "preferred_time_slots": "MON_P1", "max_daily_teaching_hours": 5},
        ]),
        rooms=pd.DataFrame([
            {"room_id": "R1", "room_name": "Lecture Room", "room_capacity": 30, "room_type": "lecture"},
            {"room_id": "R2", "room_name": "Lab Room", "room_capacity": 24, "room_type": "lab"},
        ]),
        time_slots=pd.DataFrame(slots),
    )


def make_valid_timetable():
    return Timetable([
        Assignment("LEC", "S1", "T1", "R1", "Monday", 1, 2),
        Assignment("LAB", "S1", "T1", "R2", "Tuesday", 1, 2),
    ])


class HardConstraintTests(unittest.TestCase):
    def setUp(self):
        self.dataset = make_dataset()
        self.timetable = make_valid_timetable()

    def test_no_teacher_can_teach_two_classes_at_once(self):
        self.timetable.assignments.append(Assignment("LAB", "S1", "T1", "R2", "Monday", 2, 1))
        self.assertTrue(find_teacher_clashes(self.timetable, self.dataset))

    def test_no_room_can_host_two_classes_at_once(self):
        self.timetable.assignments.append(Assignment("LEC", "S1", "T2", "R1", "Monday", 2, 1))
        self.assertTrue(find_room_clashes(self.timetable, self.dataset))

    def test_section_cannot_attend_two_classes_at_once(self):
        self.timetable.assignments.append(Assignment("LEC", "S1", "T2", "R1", "Monday", 2, 1))
        self.assertTrue(find_section_clashes(self.timetable, self.dataset))

    def test_unknown_assignment_references_are_reported(self):
        self.timetable.assignments.append(Assignment("UNKNOWN", "S1", "T1", "R1", "Monday", 1, 1))
        self.assertTrue(find_invalid_assignment_violations(self.timetable, self.dataset))

    def test_exact_duplicate_assignment_is_reported(self):
        self.timetable.assignments.append(self.timetable.assignments[0])
        self.assertTrue(find_duplicate_assignment_violations(self.timetable, self.dataset))

    def test_room_capacity_must_fit_section(self):
        self.dataset.rooms.loc[self.dataset.rooms.room_id.eq("R1"), "room_capacity"] = 10
        self.assertTrue(find_room_capacity_violations(self.timetable, self.dataset))

    def test_lab_course_requires_lab_room(self):
        self.timetable.assignments[1].room_id = "R1"
        self.assertTrue(find_room_type_violations(self.timetable, self.dataset))

    def test_lecture_course_requires_lecture_room(self):
        self.timetable.assignments[0].room_id = "R2"
        self.assertTrue(find_room_type_violations(self.timetable, self.dataset))

    def test_teacher_must_be_available_for_each_period(self):
        self.dataset.teachers.loc[self.dataset.teachers.teacher_id.eq("T1"), "available_time_slots"] = "MON_P1"
        self.assertTrue(find_teacher_availability_violations(self.timetable, self.dataset))

    def test_teacher_daily_clock_hour_limit_is_enforced(self):
        self.dataset.teachers.loc[
            self.dataset.teachers.teacher_id.eq("T1"), "max_daily_teaching_hours"
        ] = 1
        self.assertTrue(find_teacher_daily_limit_violations(self.timetable, self.dataset))

    def test_every_offering_receives_required_weekly_contact_hours(self):
        self.timetable.assignments[0].duration = 1
        self.assertTrue(find_weekly_contact_hour_violations(self.timetable, self.dataset))

    def test_three_credit_lab_must_be_a_consecutive_block(self):
        self.timetable.assignments[1].duration = 1
        self.assertTrue(find_consecutive_lab_violations(self.timetable, self.dataset))

    def test_consecutive_lab_cannot_be_split_into_multiple_short_assignments(self):
        self.timetable.assignments[1:2] = [
            Assignment("LAB", "S1", "T1", "R2", "Tuesday", 1, 1),
            Assignment("LAB", "S1", "T1", "R2", "Tuesday", 4, 1),
        ]
        self.assertTrue(find_consecutive_lab_violations(self.timetable, self.dataset))

    def test_friday_prayer_period_must_remain_free(self):
        self.timetable.assignments.append(Assignment("LEC", "S1", "T2", "R1", "Friday", 3, 1))
        self.assertTrue(find_friday_prayer_violations(self.timetable, self.dataset))


class SoftConstraintTests(unittest.TestCase):
    def setUp(self):
        self.dataset = make_dataset()
        self.timetable = make_valid_timetable()

    def test_student_gaps_are_counted(self):
        self.timetable.assignments[0] = Assignment("LEC", "S1", "T1", "R1", "Monday", 1, 1)
        self.timetable.assignments.append(Assignment("LEC", "S1", "T2", "R1", "Monday", 3, 1))
        self.assertEqual(calculate_student_gap_penalty(self.timetable, self.dataset), 1)

    def test_more_than_three_consecutive_lectures_costs_penalty(self):
        self.timetable.assignments = [Assignment("LEC", "S1", "T1", "R1", "Monday", 1, 4)]
        self.assertEqual(calculate_long_lecture_streak_penalty(self.timetable, self.dataset), 1)

    def test_teacher_preferences_are_scored(self):
        self.timetable.assignments = [Assignment("LEC", "S1", "T1", "R1", "Monday", 2, 1)]
        self.assertEqual(calculate_teacher_preference_penalty(self.timetable, self.dataset), 1)

    def test_repeated_course_sessions_on_one_day_are_scored(self):
        self.timetable.assignments = [
            Assignment("LEC", "S1", "T1", "R1", "Monday", 1, 1),
            Assignment("LEC", "S1", "T2", "R1", "Monday", 3, 1),
        ]
        self.assertEqual(calculate_repeated_course_same_day_penalty(self.timetable, self.dataset), 1)

    def test_adjacent_room_change_is_scored(self):
        self.timetable.assignments = [
            Assignment("LEC", "S1", "T1", "R1", "Monday", 1, 1),
            Assignment("LAB", "S1", "T2", "R2", "Monday", 2, 1),
        ]
        self.assertEqual(calculate_room_change_penalty(self.timetable, self.dataset), 1)

    def test_teacher_daily_workload_imbalance_is_scored(self):
        self.assertGreater(calculate_teacher_workload_imbalance_penalty(self.timetable, self.dataset), 0)

    def test_last_slot_theory_is_scored(self):
        self.timetable.assignments = [Assignment("LEC", "S1", "T1", "R1", "Monday", 6, 1)]
        self.assertEqual(calculate_last_slot_lecture_penalty(self.timetable, self.dataset), 1)

    def test_csp_and_event_slots_are_scored(self):
        self.dataset.time_slots.loc[
            self.dataset.time_slots.time_slot_id.eq("MON_P1"), "is_csp_hour"
        ] = True
        self.timetable.assignments = [Assignment("LEC", "S1", "T1", "R1", "Monday", 1, 1)]
        self.assertEqual(calculate_csp_event_penalty(self.timetable, self.dataset), 1)


class FitnessSeparationTests(unittest.TestCase):
    def test_hard_violations_do_not_appear_as_soft_penalties(self):
        dataset = make_dataset()
        timetable = make_valid_timetable()
        timetable.assignments.append(Assignment("LEC", "S1", "T2", "R1", "Monday", 1, 1))
        result = evaluate_timetable(timetable, dataset)
        self.assertTrue(result.hard_violations)
        self.assertEqual(set(result.soft_penalties), {
            "student_gaps", "long_lecture_streaks", "teacher_preferences",
            "repeated_course_same_day", "room_changes", "teacher_workload_imbalance",
            "last_slot_lectures", "csp_and_events",
        })
        self.assertEqual(result.total_cost, float("inf"))

    def test_feasible_total_cost_is_only_weighted_soft_cost(self):
        dataset = make_dataset()
        timetable = make_valid_timetable()
        result = evaluate_timetable(timetable, dataset)
        self.assertFalse(result.hard_violations)
        self.assertEqual(result.total_cost, result.soft_cost)
        self.assertEqual(calculate_total_cost(timetable, dataset), result.soft_cost)

    def test_schedule_metrics_report_real_hard_and_soft_values(self):
        dataset = make_dataset()
        timetable = make_valid_timetable()
        metrics = calculate_schedule_metrics(timetable, dataset)
        self.assertEqual(metrics["hard_violations"], 0)
        self.assertEqual(metrics["soft_cost"], evaluate_timetable(timetable, dataset).soft_cost)
        self.assertEqual(metrics["student_idle_gaps"], 0)


if __name__ == "__main__":
    unittest.main()
