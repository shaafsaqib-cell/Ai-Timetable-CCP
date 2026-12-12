"""CSV upload, preview, editing, validation, and template downloads."""

import hashlib
from io import BytesIO

import pandas as pd
import streamlit as st

from data.loader import DATASET_FILES
from data.validation import REQUIRED_COLUMNS
from ui.components import page_header
from ui.state import DATA_DIRECTORY, get_active_frames, set_active_frames, validate_active_frames


def _restore_sample_data() -> None:
    """Reload the bundled example CSVs into this browser session."""
    frames = {
        name: pd.read_csv(DATA_DIRECTORY / filename, dtype=str, keep_default_na=False)
        for name, filename in DATASET_FILES.items()
    }
    set_active_frames(frames)


def render() -> None:
    """Render practical tools for working with the five input CSV files."""
    page_header("Dataset management", "Upload, inspect, edit, and validate the active CSV tables.")
    st.caption("Uploaded and edited tables are active for this Streamlit session. Download edited files to keep a local copy.")

    frames = get_active_frames()
    upload_hashes = st.session_state.setdefault("upload_hashes", {})
    upload_version = st.session_state.setdefault("upload_version", 0)
    notice = st.session_state.pop("dataset_edit_notice", None)
    if notice is not None:
        if notice["issues"]:
            st.error(f"Edits applied to the session; {len(notice['issues'])} issue(s) remain.")
            for issue in notice["issues"]:
                st.write(f"• {issue}")
        else:
            st.success(notice.get("message", "Edits applied. The complete dataset is valid."))
    changed = False
    upload_columns = st.columns(5)
    for column, (name, filename) in zip(upload_columns, DATASET_FILES.items()):
        with column:
            uploaded = st.file_uploader(
                name.replace("_", " ").title(),
                type=["csv"],
                key=f"upload_{name}_{upload_version}",
                help=f"Upload a replacement for {filename}.",
            )
            if uploaded is not None:
                content = uploaded.getvalue()
                digest = hashlib.sha256(content).hexdigest()
                if upload_hashes.get(name) != digest:
                    try:
                        frames[name] = pd.read_csv(
                            BytesIO(content), dtype=str, keep_default_na=False
                        )
                        upload_hashes[name] = digest
                        changed = True
                        st.success("Loaded")
                    except (UnicodeDecodeError, pd.errors.ParserError) as error:
                        st.error(f"Could not read CSV: {error}")
    if changed:
        set_active_frames(frames)

    action_columns = st.columns([1, 3])
    with action_columns[0]:
        if st.button("Restore sample data", use_container_width=True):
            _restore_sample_data()
            st.session_state.upload_hashes = {}
            st.session_state.upload_version = upload_version + 1
            st.session_state.dataset_edit_notice = {
                "issues": [],
                "message": "Bundled sample files restored for this session.",
            }
            st.rerun()
    with action_columns[1]:
        if st.button("Validate all datasets", type="primary", use_container_width=True):
            issues = validate_active_frames()
            if issues:
                st.error(f"Found {len(issues)} validation issue(s). Fix them before running a scheduler.")
                for issue in issues:
                    st.write(f"• {issue}")
            else:
                st.success("All five datasets passed validation.")

    st.divider()
    frames = get_active_frames()
    entity = st.selectbox("Dataset to preview and edit", list(DATASET_FILES), format_func=lambda value: value.replace("_", " ").title())
    frame = frames.get(entity)
    if frame is None:
        st.warning(f"Upload or restore {DATASET_FILES[entity]} to preview this dataset.")
        frame = pd.DataFrame(columns=REQUIRED_COLUMNS[entity])
    st.caption(f"{len(frame):,} records · {len(frame.columns)} columns")

    with st.form(f"edit_form_{entity}_{st.session_state.dataset_version}"):
        edited_frame = st.data_editor(
            frame,
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            key=f"editor_{entity}_{st.session_state.dataset_version}",
        )
        submitted = st.form_submit_button("Apply edits to active dataset", type="primary")
    if submitted:
        updated_frames = get_active_frames()
        updated_frames[entity] = edited_frame.fillna("").astype(str)
        set_active_frames(updated_frames)
        st.session_state.dataset_edit_notice = {"issues": validate_active_frames()}
        st.rerun()

    current_frame = get_active_frames().get(entity, frame)
    st.download_button(
        f"Download {DATASET_FILES[entity]}",
        data=current_frame.to_csv(index=False).encode("utf-8"),
        file_name=DATASET_FILES[entity],
        mime="text/csv",
    )

    with st.expander("Download blank sample templates"):
        template_columns = st.columns(5)
        for column, name in zip(template_columns, DATASET_FILES):
            template = pd.DataFrame(columns=REQUIRED_COLUMNS[name])
            column.download_button(
                f"{name.replace('_', ' ').title()} template",
                data=template.to_csv(index=False).encode("utf-8"),
                file_name=f"{name}_template.csv",
                mime="text/csv",
                key=f"template_download_{name}",
            )
