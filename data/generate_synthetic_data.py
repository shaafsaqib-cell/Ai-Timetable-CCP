"""Generate a representative, fictional university dataset as CSV files.

The defaults are example sizes, not assignment minimums. Use the command-line
options to scale the dataset to the counts specified by your assignment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


COURSE_CATALOG = [
    ("CS101", "Programming Fundamentals", 3, "lecture", 3),
    ("CS101L", "Programming Fundamentals Lab", 1, "lab", 2),
    ("CS204", "Data Structures", 3, "lecture", 3),
    ("CS204L", "Data Structures Lab", 1, "lab", 2),
    ("IT210", "Database Systems", 3, "lecture", 3),
    ("IT210L", "Database Systems Lab", 1, "lab", 2),
    ("MTH120", "Discrete Mathematics", 3, "lecture", 3),
    ("ENG105", "Academic English", 2, "lecture", 2),
    ("BUS110", "Introduction to Management", 3, "lecture", 3),
    ("PHY115", "Applied Physics", 3, "lecture", 3),
    ("PHY115L", "Applied Physics Lab", 1, "lab", 2),
    ("AI220", "Introduction to Artificial Intelligence", 3, "lecture", 3),
]

FACULTY_NAMES = [
    "Ayesha Rahman", "Hamza Malik", "Sana Iqbal", "Bilal Farooq",
    "Hira Siddiqui", "Usman Qureshi", "Mariam Shah", "Ali Hassan",
    "Noor Ahmed", "Zainab Khalid", "Omar Tariq", "Fatima Raza",
]

SLOT_TIMES = [
    ("08:30", "10:00"),
    ("10:15", "11:45"),
    ("12:00", "13:30"),
    ("13:45", "15:15"),
    ("15:30", "17:00"),
    ("17:15", "18:45"),
]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def _make_time_slots() -> pd.DataFrame:
    rows = []
    for day in DAYS:
        for number, (start, end) in enumerate(SLOT_TIMES, start=1):
            is_prayer_break = day == "Friday" and number == 3
            rows.append({
                "time_slot_id": f"{day[:3].upper()}_P{number}",
                "day": day,
                "slot_number": number,
                "start_time": start,
                "end_time": end,
                "is_schedulable": not is_prayer_break,
                "break_name": "Friday prayer" if is_prayer_break else "",
                "is_csp_hour": False,
                "is_university_event": False,
            })
    return pd.DataFrame(rows)


def generate_synthetic_dataset(
    output_directory: str | Path = "data",
    *,
    number_of_courses: int = 12,
    number_of_sections: int = 4,
    number_of_teachers: int = 8,
    number_of_lecture_rooms: int = 5,
    number_of_labs: int = 3,
) -> dict[str, pd.DataFrame]:
    """Build and save a deterministic synthetic dataset with configurable sizes."""
    if number_of_courses < 1 or number_of_courses > len(COURSE_CATALOG):
        raise ValueError(f"number_of_courses must be between 1 and {len(COURSE_CATALOG)}.")
    if number_of_sections < 1 or number_of_teachers < 1:
        raise ValueError("At least one section and one teacher are required.")
    if number_of_teachers > len(FACULTY_NAMES):
        raise ValueError(f"number_of_teachers must not exceed {len(FACULTY_NAMES)}.")
    if number_of_lecture_rooms < 1 or number_of_labs < 1:
        raise ValueError("At least one lecture room and one lab are required.")

    selected_courses = COURSE_CATALOG[:number_of_courses]
    course_rows = [
        {
            "course_id": course_id,
            "course_name": name,
            "credit_hours": credits,
            "course_type": course_type,
            "weekly_contact_hours": contact_hours,
        }
        for course_id, name, credits, course_type, contact_hours in selected_courses
    ]
    courses = pd.DataFrame(course_rows)
    course_ids = courses["course_id"].tolist()

    section_rows = []
    course_window_size = min(
        len(course_ids), max(6, (len(course_ids) + number_of_sections - 1) // number_of_sections)
    )
    for index in range(number_of_sections):
        # Cohorts take overlapping subsets, like different stages of a degree.
        # The rolling windows collectively cover the selected course catalog.
        start = (index * len(course_ids)) // number_of_sections
        enrolled = [course_ids[(start + offset) % len(course_ids)] for offset in range(course_window_size)]
        section_rows.append({
            "section_id": f"BU-LHR-{2024 + index}-A",
            "batch": f"BS-{2024 + index}",
            "student_count": [32, 38, 28, 35, 30, 36][index % 6],
            "enrolled_courses": ";".join(enrolled),
        })
    sections = pd.DataFrame(section_rows)

    time_slots = _make_time_slots()
    usable_slots = time_slots.loc[time_slots["is_schedulable"], "time_slot_id"].tolist()
    teacher_rows = []
    for index in range(number_of_teachers):
        assigned_courses = course_ids[index::number_of_teachers]
        if not assigned_courses:
            assigned_courses = [course_ids[index % len(course_ids)]]
        # Keep Friday prayer out of availability; each person has some days off.
        available = [slot for slot in usable_slots if not slot.startswith(("MON_", "TUE_")) or index % 3 != 0]
        preferred = [slot for slot in available if slot.endswith(("P1", "P2", "P4"))][:8]
        teacher_rows.append({
            "teacher_id": f"T{index + 1:03d}",
            "teacher_name": FACULTY_NAMES[index],
            "assigned_courses": ";".join(assigned_courses),
            "available_time_slots": ";".join(available),
            "preferred_time_slots": ";".join(preferred),
            "max_daily_teaching_hours": 5,
        })
    teachers = pd.DataFrame(teacher_rows)

    room_rows = []
    for index in range(number_of_lecture_rooms):
        room_rows.append({
            "room_id": f"L{index + 1:02d}",
            "room_name": f"Academic Block Lecture Room {index + 1}",
            "room_capacity": [40, 45, 35, 50, 42][index % 5],
            "room_type": "lecture",
        })
    for index in range(number_of_labs):
        room_rows.append({
            "room_id": f"LAB{index + 1:02d}",
            "room_name": ["Computing Lab", "Networks Lab", "Electronics Lab"][index % 3] + f" {index + 1}",
            "room_capacity": [40, 42, 40][index % 3],
            "room_type": "lab",
        })
    rooms = pd.DataFrame(room_rows)

    frames = {
        "courses": courses,
        "sections": sections,
        "teachers": teachers,
        "rooms": rooms,
        "time_slots": time_slots,
    }
    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        frame.to_csv(output_path / f"{name}.csv", index=False)
    return frames


def main() -> None:
    """Parse optional size settings and generate the CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data", help="Directory for the CSV files.")
    parser.add_argument("--courses", type=int, default=12)
    parser.add_argument("--sections", type=int, default=4)
    parser.add_argument("--teachers", type=int, default=8)
    parser.add_argument("--lecture-rooms", type=int, default=5)
    parser.add_argument("--labs", type=int, default=3)
    args = parser.parse_args()
    generate_synthetic_dataset(
        args.output,
        number_of_courses=args.courses,
        number_of_sections=args.sections,
        number_of_teachers=args.teachers,
        number_of_lecture_rooms=args.lecture_rooms,
        number_of_labs=args.labs,
    )
    print(f"Synthetic CSV files written to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
