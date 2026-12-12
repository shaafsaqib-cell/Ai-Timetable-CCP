"""Side-by-side performance view for saved GA and SA runs."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from constraints.hard_constraints import find_all_hard_violations
from constraints.soft_constraints import calculate_soft_penalties
from data.loader import fingerprint_dataset
from ui.components import page_header
from ui.state import get_active_dataset, get_algorithm_runs


def _normalized_progress(values: list[float]) -> list[float]:
    if len(values) <= 1:
        return [0.0] * len(values)
    return [index * 100.0 / (len(values) - 1) for index in range(len(values))]


def render() -> None:
    """Compare runtime, validity, weighted penalties, and convergence."""
    page_header("Algorithm comparison", "Compare GA and SA results scored with the same constraints and soft objective.")
    runs = get_algorithm_runs()
    if not runs:
        st.info("Run Genetic Algorithm or Simulated Annealing first. Saved runs in `outputs/` are loaded automatically.")
        return
    try:
        dataset = get_active_dataset()
    except ValueError as error:
        st.error(str(error))
        return

    summary_rows = []
    violations_by_name = {}
    penalties_by_name = {}
    fingerprints = {}
    for name in ("Genetic Algorithm", "Simulated Annealing"):
        result = runs.get(name)
        if result is None:
            continue
        violations = find_all_hard_violations(result.best_timetable, dataset)
        penalties = calculate_soft_penalties(result.best_timetable, dataset)
        violations_by_name[name] = violations
        penalties_by_name[name] = penalties
        fingerprints[name] = getattr(result, "dataset_fingerprint", None)
        summary_rows.append({
            "Algorithm": name,
            "Runtime (seconds)": round(float(result.runtime_seconds), 3),
            "Soft penalty": round(float(result.best_cost), 3),
            "Hard violations": len(violations),
            "Feasible": "Yes" if not violations else "No",
            "Meetings": len(result.best_timetable.assignments),
        })

    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
    cards = st.columns(max(1, len(summary_rows)))
    for column, row in zip(cards, summary_rows):
        column.metric(row["Algorithm"], f"{row['Soft penalty']:,.2f} soft cost", f"{row['Runtime (seconds)']:.2f} sec")

    if len(summary_rows) == 2:
        ga_fingerprint = fingerprints.get("Genetic Algorithm")
        sa_fingerprint = fingerprints.get("Simulated Annealing")
        if not ga_fingerprint or not sa_fingerprint:
            st.warning("At least one saved run lacks a dataset fingerprint, so identical inputs cannot be confirmed.")
        elif ga_fingerprint != sa_fingerprint:
            st.error("These runs used different datasets. Their costs are not a fair direct comparison; rerun both on the active dataset.")
        elif ga_fingerprint != fingerprint_dataset(dataset):
            st.warning("Both runs match each other, but not the current dataset. Their schedules are being revalidated against the active data.")
        left, right = st.columns(2)
        for column, name in zip((left, right), ("Genetic Algorithm", "Simulated Annealing")):
            with column:
                st.subheader(name)
                penalties = penalties_by_name[name]
                st.dataframe(
                    pd.DataFrame([{"Soft goal": key.replace("_", " ").title(), "Weighted penalty": value}
                                  for key, value in penalties.items()]),
                    hide_index=True,
                    use_container_width=True,
                )
                issues = violations_by_name[name]
                if issues:
                    st.error(f"{len(issues)} hard violation(s)")
                    with st.expander("Violation details"):
                        for issue in issues:
                            st.write(f"• {issue}")

    figure = go.Figure()
    ga = runs.get("Genetic Algorithm")
    if ga is not None:
        history = getattr(ga, "convergence_history", [])
        costs = [float(row["best_cost"]) for row in history if "best_cost" in row]
        if costs:
            figure.add_trace(go.Scatter(
                x=_normalized_progress(costs), y=costs, mode="lines", name="Genetic Algorithm",
                line=dict(color="#3157D5", width=3),
            ))
    sa = runs.get("Simulated Annealing")
    if sa is not None:
        history = getattr(sa, "cost_history", [])
        costs = [float(row["best_cost"]) for row in history if "best_cost" in row]
        if costs:
            figure.add_trace(go.Scatter(
                x=_normalized_progress(costs), y=costs, mode="lines", name="Simulated Annealing",
                line=dict(color="#129C8C", width=3),
            ))
    if figure.data:
        figure.update_layout(
            title="Convergence comparison",
            xaxis_title="Search progress (%)",
            yaxis_title="Best soft cost · lower is better",
            legend_title=None,
            height=420,
            margin=dict(l=12, r=12, t=55, b=12),
            template="plotly_white",
        )
        st.plotly_chart(figure, use_container_width=True)
    st.caption("Both curves use the same weighted soft objective. Progress is normalized because GA counts generations and SA counts iterations.")
