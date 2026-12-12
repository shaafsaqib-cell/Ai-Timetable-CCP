"""Filtered timetable table and visual weekly grid."""

from collections import defaultdict

import pandas as pd
import streamlit as st

from constraints.hard_constraints import find_all_hard_violations
from ui.components import page_header, timetable_rows
from ui.state import get_active_dataset, get_latest_timetable


def _overlap(first: object, second: object) -> bool:
    return (
        first.day == second.day
        and first.start_period < second.start_period + second.duration
        and second.start_period < first.start_period + first.duration
    )


def _style_grid(grid: pd.DataFrame):
    """Color clash, occupied, and blocked cells in the weekly grid."""
    def style_cell(value: object) -> str:
        text = str(value)
        if "⚠" in text:
            return "background-color: #FDE2E1; color: #9B2520; font-weight: 700"
        if "Friday prayer" in text:
            return "background-color: #EEF1F6; color: #667085"
        if text.strip():
            return "background-color: #EAF0FF; color: #1E3A8A"
        return ""

    return grid.style.map(style_cell)


def render() -> None:
    """Display a searchable assignment table and period-by-day grid."""
    page_header("Timetable viewer", "Browse the active schedule and inspect every weekly period.")
    timetable = get_latest_timetable()
    if timetable is None:
        st.info("Generate a timetable before opening the weekly viewer.")
        return
    try:
        dataset = get_active_dataset()
    except ValueError as error:
        st.error(str(error))
        return

    violations = find_all_hard_violations(timetable, dataset)
    if violations:
        st.error(f"This timetable has {len(violations)} hard violation(s). Review the affected schedule before exporting.")
        with st.expander("Hard-constraint details", expanded=True):
            for violation in violations:
                st.write(f"• {violation}")
    else:
        st.success("All hard constraints pass.")

    assignments = timetable_rows(timetable, dataset)
    options = {
        "Section": sorted(assignments["Section"].unique().tolist()),
        "Teacher": sorted(assignments["Teacher"].unique().tolist()),
        "Room": sorted(assignments["Room"].unique().tolist()),
    }
    filter_columns = st.columns(3)
    selected = {
        field: column.selectbox(
            f"Filter by {field.lower()}",
            ["All"] + values,
            key=f"viewer_filter_{field.lower()}",
        )
        for column, (field, values) in zip(filter_columns, options.items())
    }
    filtered = assignments.copy()
    for field, value in selected.items():
        if value != "All":
            filtered = filtered.loc[filtered[field].eq(value)]

    st.subheader("Scheduled meetings")
    st.dataframe(filtered, hide_index=True, use_container_width=True)

    st.subheader("Weekly grid")
    slots = dataset.time_slots.copy()
    slots["slot_number"] = pd.to_numeric(slots["slot_number"], errors="coerce")
    days = [day for day in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday") if day in set(slots.day)]
    periods = sorted(slots.slot_number.dropna().astype(int).unique())
    values: dict[tuple[str, int], list[str]] = defaultdict(list)
    clash_cells: set[tuple[str, int]] = set()

    for assignment in timetable.assignments:
        if selected["Section"] != "All" and assignment.section_id != selected["Section"]:
            continue
        if selected["Teacher"] != "All" and assignment.teacher_id != selected["Teacher"]:
            continue
        if selected["Room"] != "All" and assignment.room_id != selected["Room"]:
            continue
        for period in range(assignment.start_period, assignment.start_period + assignment.duration):
            values[(assignment.day, period)].append(
                f"{assignment.course_id} · {assignment.section_id}\n{assignment.teacher_id} · {assignment.room_id}"
            )

    # Mark only resource clashes. Multiple classes in the same cell can be
    # legitimate when they belong to different cohorts and use distinct rooms.
    for index, first in enumerate(timetable.assignments):
        for second in timetable.assignments[index + 1 :]:
            if _overlap(first, second) and (
                first.teacher_id == second.teacher_id
                or first.room_id == second.room_id
                or first.section_id == second.section_id
            ):
                for period in range(
                    max(first.start_period, second.start_period),
                    min(first.start_period + first.duration, second.start_period + second.duration),
                ):
                    clash_cells.add((first.day, period))

    grid_rows = []
    for period in periods:
        entry = {"Period": f"P{period}"}
        for day in days:
            slot = slots.loc[slots.day.eq(day) & slots.slot_number.eq(period)]
            if slot.empty:
                entry[day] = ""
                continue
            slot = slot.iloc[0]
            cell = values.get((day, period), [])
            if (day, period) in clash_cells and cell:
                entry[day] = "⚠ CLASH\n" + "\n\n".join(cell)
            elif cell:
                entry[day] = "\n\n".join(cell)
            elif day == "Friday" and str(slot.break_name).strip().lower() == "friday prayer":
                entry[day] = "Friday prayer\nBlocked"
            else:
                entry[day] = ""
        grid_rows.append(entry)
    grid = pd.DataFrame(grid_rows).set_index("Period")
    st.dataframe(_style_grid(grid), use_container_width=True, height=440)
