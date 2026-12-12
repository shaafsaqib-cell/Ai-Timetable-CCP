"""Download validated timetables and algorithm experiment results."""

import pandas as pd
import streamlit as st

from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalties
from ui.components import page_header
from ui.state import get_active_dataset, get_algorithm_runs, get_latest_timetable


def _timetable_csv(timetable: object) -> bytes:
    return pd.DataFrame([
        {
            "course_id": item.course_id,
            "section_id": item.section_id,
            "teacher_id": item.teacher_id,
            "room_id": item.room_id,
            "day": item.day,
            "start_period": item.start_period,
            "duration": item.duration,
        }
        for item in timetable.assignments
    ]).to_csv(index=False).encode("utf-8")


def render() -> None:
    """Provide real CSV downloads for schedule and experiment artifacts."""
    page_header("Export", "Download schedules and algorithm results for reports or further analysis.")
    timetable = get_latest_timetable()
    try:
        dataset = get_active_dataset()
    except ValueError as error:
        st.error(str(error))
        dataset = None

    if timetable is None:
        st.info("There is no saved timetable to export yet.")
    elif dataset is not None:
        violations = find_all_hard_violations(timetable, dataset)
        if violations:
            st.error(f"Export is disabled because the active timetable has {len(violations)} hard violation(s). Fix the data or regenerate first.")
        else:
            st.success("The active timetable passes all hard constraints.")
            st.download_button(
                "Download timetable CSV",
                data=_timetable_csv(timetable),
                file_name="university_timetable.csv",
                mime="text/csv",
                type="primary",
            )

    st.divider()
    st.subheader("Experiment results")
    runs = get_algorithm_runs()
    if not runs:
        st.caption("Run GA or SA to create downloadable experiment results.")
        return

    summary = []
    for name, result in runs.items():
        current_violations = (
            find_all_hard_violations(result.best_timetable, dataset)
            if dataset is not None else ["Active data is invalid"]
        )
        penalties = calculate_soft_penalties(result.best_timetable, dataset) if dataset is not None else {}
        summary.append({
            "algorithm": name,
            "runtime_seconds": result.runtime_seconds,
            "soft_cost": result.best_cost,
            "hard_violations": len(current_violations),
            **penalties,
        })
    summary_frame = pd.DataFrame(summary)
    st.dataframe(summary_frame, hide_index=True, use_container_width=True)
    st.download_button(
        "Download experiment summary CSV",
        data=summary_frame.to_csv(index=False).encode("utf-8"),
        file_name="timetable_experiment_summary.csv",
        mime="text/csv",
    )

    history_options = [name for name in ("Genetic Algorithm", "Simulated Annealing") if name in runs]
    selected = st.selectbox("Convergence history", history_options)
    result = runs[selected]
    history = (
        result.convergence_history
        if selected == "Genetic Algorithm"
        else result.cost_history
    )
    history_frame = pd.DataFrame(history)
    st.download_button(
        f"Download {selected} cost history CSV",
        data=history_frame.to_csv(index=False).encode("utf-8"),
        file_name=f"{selected.lower().replace(' ', '_')}_cost_history.csv",
        mime="text/csv",
    )
