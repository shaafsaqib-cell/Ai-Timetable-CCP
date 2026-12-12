"""Repair a saved schedule after a teacher absence or room closure."""

import streamlit as st

from constraints.hard_constraints import find_all_hard_violations
from rescheduling.rescheduler import ReschedulingError, reschedule_after_disruption
from ui.components import page_header
from ui.state import get_active_dataset, get_latest_timetable, set_latest_timetable


def _assignment_signature(item: object) -> tuple[object, ...]:
    return (
        item.course_id, item.section_id, item.teacher_id, item.room_id,
        item.day, item.start_period, item.duration,
    )


def render() -> None:
    """Select a disruption, repair affected meetings, and report schedule changes."""
    page_header("Rescheduling", "Repair affected meetings while keeping every unrelated assignment fixed.")
    timetable = get_latest_timetable()
    if timetable is None:
        st.info("Generate or load a timetable before requesting a repair.")
        return
    try:
        dataset = get_active_dataset()
    except ValueError as error:
        st.error(str(error))
        return

    kind = st.radio("Disruption type", ["Teacher unavailable", "Room closed"], horizontal=True)
    if kind == "Teacher unavailable":
        resource_type = "teacher"
        teacher_ids = dataset.teachers.teacher_id.astype(str).tolist()
        if not teacher_ids:
            st.warning("No teachers are available in the active dataset.")
            return
        teacher_names = dataset.teachers.set_index(dataset.teachers.teacher_id.astype(str))["teacher_name"].to_dict()
        resource_id = st.selectbox(
            "Unavailable teacher",
            teacher_ids,
            format_func=lambda value: f"{teacher_names.get(value, value)} · {value}",
        )
        scope = st.radio("Unavailable period", ["Selected time slots", "Entire week"], horizontal=True)
        unavailable_slots: set[str] | None
        if scope == "Selected time slots":
            slot_labels = {
                str(row.time_slot_id): f"{row.day} · Period {int(float(row.slot_number))} · {row.start_time}–{row.end_time}"
                for row in dataset.time_slots.itertuples()
                if str(row.is_schedulable).strip().lower() == "true"
            }
            labels = st.multiselect("Select the teacher's unavailable slots", list(slot_labels.values()))
            label_to_id = {label: slot_id for slot_id, label in slot_labels.items()}
            unavailable_slots = {label_to_id[label] for label in labels}
            if not unavailable_slots:
                st.caption("Choose at least one time slot to reschedule the teacher's affected classes.")
        else:
            unavailable_slots = None
            st.warning("An entire-week absence requires another teacher assigned to each affected course.")
    else:
        resource_type = "room"
        room_ids = dataset.rooms.room_id.astype(str).tolist()
        if not room_ids:
            st.warning("No rooms are available in the active dataset.")
            return
        room_names = dataset.rooms.set_index(dataset.rooms.room_id.astype(str))["room_name"].to_dict()
        resource_id = st.selectbox(
            "Closed room",
            room_ids,
            format_func=lambda value: f"{room_names.get(value, value)} · {value}",
        )
        unavailable_slots = None
        st.caption("Every meeting in the closed room will be moved to a compatible available room.")

    st.info(f"Current timetable: {st.session_state.get('latest_timetable_label', 'Loaded timetable')}")
    if st.button("Repair timetable", type="primary", use_container_width=True):
        if resource_type == "teacher" and unavailable_slots == set():
            st.error("Select at least one unavailable period or choose entire week.")
            return
        with st.spinner("Finding a repair while preserving unaffected meetings…"):
            try:
                repaired = reschedule_after_disruption(
                    timetable,
                    dataset,
                    resource_type,  # type: ignore[arg-type]
                    resource_id,
                    unavailable_slots=unavailable_slots,
                )
                changed = sum(
                    _assignment_signature(old) != _assignment_signature(new)
                    for old, new in zip(timetable.assignments, repaired.assignments)
                )
                violations = find_all_hard_violations(repaired, dataset)
                if violations:
                    raise ReschedulingError("Hard validation failed:\n- " + "\n- ".join(violations))
                set_latest_timetable(repaired, f"Rescheduled · {resource_id}")
                st.success("Repair completed and passed every hard constraint.")
                results = st.columns(3)
                results[0].metric("Assignments changed", changed)
                results[1].metric("Assignments preserved", len(repaired.assignments) - changed)
                results[2].metric("Hard violations", len(violations))
            except (ReschedulingError, ValueError) as error:
                st.error(str(error))

