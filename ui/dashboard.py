"""Application shell, sidebar navigation, and shared visual styling."""

import streamlit as st

from ui.pages import (
    algorithm_comparison,
    dashboard,
    dataset_management,
    export,
    generate_timetable,
    rescheduling,
    timetable_viewer,
)
from ui.state import initialize_app_state


PAGES = {
    "Dashboard": dashboard.render,
    "Dataset Management": dataset_management.render,
    "Generate Timetable": generate_timetable.render,
    "Timetable Viewer": timetable_viewer.render,
    "Algorithm Comparison": algorithm_comparison.render,
    "Rescheduling": rescheduling.render,
    "Export": export.render,
}

APP_STYLES = """
<style>
:root { --ink: #18233A; --muted: #68758B; --blue: #3157D5; --teal: #129C8C; }
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; color: var(--ink); }
h1, h2, h3 { font-family: 'Segoe UI Semibold', 'Segoe UI', sans-serif; letter-spacing: -0.035em; }
.page-kicker { color: #3157D5; font-size: .72rem; font-weight: 700; letter-spacing: .14em; margin-bottom: .3rem; }
[data-testid="stSidebar"] {
    background: #F4F6FB;
    border-right: 1px solid #E4E9F2;
    color: #18233A;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #34425B !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: #34425B !important;
    font-weight: 600;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #2447B8 !important;
    font-weight: 700;
}
[data-testid="stMetric"] { background: white; border: 1px solid #E6EAF2; border-radius: 14px; padding: 14px 16px; box-shadow: 0 3px 12px rgba(27, 43, 75, .035); }
[data-testid="stMetricLabel"] { color: #68758B; font-weight: 600; }
[data-testid="stMetricValue"] { color: #18233A; font-family: 'Segoe UI Semibold', 'Segoe UI', sans-serif; }
[data-testid="stMainBlockContainer"] { max-width: 1480px; padding-top: 2.2rem; }
div.stButton > button[kind="primary"] { background: #3157D5; border-color: #3157D5; border-radius: 10px; font-weight: 700; }
div.stButton > button { border-radius: 10px; }
[data-testid="stDataFrame"] { border: 1px solid #E6EAF2; border-radius: 12px; overflow: hidden; }
</style>
"""


def run_dashboard() -> None:
    """Start the Streamlit single-shell, seven-page application."""
    st.set_page_config(
        page_title="University Timetable Scheduler",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_STYLES, unsafe_allow_html=True)
    initialize_app_state()

    with st.sidebar:
        st.markdown(
            "<div style='display:flex;align-items:center;gap:12px;padding:8px 2px 20px'>"
            "<div style='width:42px;height:42px;border-radius:13px;background:#3157D5;color:white;"
            "display:flex;align-items:center;justify-content:center;font-weight:800;font-family:Segoe UI'>BU</div>"
            "<div><div style='font-weight:800;color:#18233A;font-family:Segoe UI'>CampusFlow</div>"
            "<div style='font-size:12px;color:#68758B'>Timetable intelligence</div></div></div>",
            unsafe_allow_html=True,
        )
        st.markdown("#### Workspace")
        selected_page = st.radio(
            "Navigate",
            list(PAGES),
            label_visibility="collapsed",
            key="active_page",
        )
        st.divider()
        st.caption("BAHRIA UNIVERSITY")
        st.caption("Lahore Campus · Academic Scheduling")

    PAGES[selected_page]()
