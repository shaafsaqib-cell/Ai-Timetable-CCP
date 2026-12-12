"""Reusable display helpers for the Streamlit pages."""

from __future__ import annotations

import pandas as pd

from data.loader import UniversityDataset
from models.timetable import Timetable


def page_header(title: str, subtitle: str) -> None:
    """Render a consistent title and short page description."""
    import streamlit as st

    st.markdown(f"<div class='page-kicker'>BAHRIA UNIVERSITY · LAHORE CAMPUS</div>", unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)


def timetable_rows(timetable: Timetable, dataset: UniversityDataset) -> pd.DataFrame:
    """Make a readable table by joining schedule assignments to entity names."""
    courses = dataset.courses.set_index(dataset.courses.course_id.astype(str))
    teachers = dataset.teachers.set_index(dataset.teachers.teacher_id.astype(str))
    rooms = dataset.rooms.set_index(dataset.rooms.room_id.astype(str))
    sections = dataset.sections.set_index(dataset.sections.section_id.astype(str))
    slot_lookup = {
        (str(row.day), int(float(row.slot_number))): row
        for row in dataset.time_slots.itertuples()
    }
    rows = []
    for assignment in timetable.assignments:
        course = courses.loc[assignment.course_id] if assignment.course_id in courses.index else None
        teacher = teachers.loc[assignment.teacher_id] if assignment.teacher_id in teachers.index else None
        room = rooms.loc[assignment.room_id] if assignment.room_id in rooms.index else None
        section = sections.loc[assignment.section_id] if assignment.section_id in sections.index else None
        first_slot = slot_lookup.get((assignment.day, assignment.start_period))
        last_slot = slot_lookup.get((assignment.day, assignment.start_period + assignment.duration - 1))
        rows.append({
            "Course": assignment.course_id,
            "Course name": "" if course is None else str(course["course_name"]),
            "Section": assignment.section_id,
            "Batch": "" if section is None else str(section["batch"]),
            "Teacher": assignment.teacher_id,
            "Teacher name": "" if teacher is None else str(teacher["teacher_name"]),
            "Room": assignment.room_id,
            "Room name": "" if room is None else str(room["room_name"]),
            "Day": assignment.day,
            "Start period": assignment.start_period,
            "End period": assignment.start_period + assignment.duration - 1,
            "Start time": "" if first_slot is None else first_slot.start_time,
            "End time": "" if last_slot is None else last_slot.end_time,
            "Duration": assignment.duration,
        })
    columns = [
        "Course", "Course name", "Section", "Batch", "Teacher", "Teacher name",
        "Room", "Room name", "Day", "Start period", "End period", "Start time",
        "End time", "Duration",
    ]
    return pd.DataFrame(rows, columns=columns)
