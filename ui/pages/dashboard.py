"""Overview dashboard for data and latest timetable status."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.components import page_header, timetable_rows
from constraints.hard_constraints import find_all_hard_violations
from ui.state import get_active_dataset, get_active_frames, get_latest_timetable


def render() -> None:
    """Show university data totals, schedule health, and a recent preview."""
    page_header("University overview", "A live summary of your scheduling data and latest timetable.")
    frames = get_active_frames()
    dataset_issues = []
    try:
        dataset = get_active_dataset()
    except ValueError as error:
        dataset = None
        lines = str(error).splitlines()
        dataset_issues = lines[1:] or lines

    counts = [
        ("Courses", "courses"),
        ("Teachers", "teachers"),
        ("Sections", "sections"),
        ("Rooms", "rooms"),
    ]
    columns = st.columns(4)
    for column, (label, key) in zip(columns, counts):
        frame = frames.get(key, pd.DataFrame())
        column.metric(label, len(frame))

    timetable = get_latest_timetable()
    if timetable is None:
        st.info("No timetable has been generated yet. Open **Generate Timetable** to create one.")
        status = "Not generated"
        assignment_count = 0
        hard_count = 0
    else:
        status = st.session_state.get("latest_timetable_label", "Generated")
        assignment_count = len(timetable.assignments)
        hard_count = len(find_all_hard_violations(timetable, dataset)) if dataset is not None else -1

    lower = st.columns([1.4, 1, 1])
    lower[0].metric("Latest timetable", status)
    lower[1].metric("Scheduled meetings", assignment_count)
    lower[2].metric("Hard violations", "—" if hard_count < 0 else hard_count)

    if dataset_issues:
        with st.expander("Dataset needs attention", expanded=True):
            for issue in dataset_issues:
                st.warning(issue)

    if dataset is not None:
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.subheader("Course mix")
            type_counts = dataset.courses["course_type"].str.title().value_counts().rename_axis("Type").reset_index(name="Courses")
            chart = px.pie(
                type_counts,
                values="Courses",
                names="Type",
                hole=0.63,
                color_discrete_sequence=["#3157D5", "#38A89D"],
            )
            chart.update_layout(margin=dict(l=8, r=8, t=8, b=8), legend_title=None, height=300)
            st.plotly_chart(chart, use_container_width=True)
        with right:
            st.subheader("Latest assignments")
            if timetable is None:
                st.caption("Your latest schedule will appear here after generation.")
            else:
                rows = timetable_rows(timetable, dataset)
                st.dataframe(
                    rows[["Course", "Section", "Teacher", "Room", "Day", "Start time"]].head(8),
                    hide_index=True,
                    use_container_width=True,
                )
