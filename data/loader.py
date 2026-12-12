"""Load the five CSV files that make up a university dataset."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data.validation import validate_university_dataset


@dataclass
class UniversityDataset:
    """DataFrames for courses, sections, teachers, rooms, and time slots."""

    courses: pd.DataFrame
    sections: pd.DataFrame
    teachers: pd.DataFrame
    rooms: pd.DataFrame
    time_slots: pd.DataFrame


class DatasetValidationError(ValueError):
    """Raised when one or more CSV files fail dataset validation."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("Dataset validation failed:\n- " + "\n- ".join(issues))


DATASET_FILES = {
    "courses": "courses.csv",
    "sections": "sections.csv",
    "teachers": "teachers.csv",
    "rooms": "rooms.csv",
    "time_slots": "time_slots.csv",
}


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load one CSV file, preserving identifiers and list fields as strings."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV was not found: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def load_course_offerings(file_path: str | Path = "data/course_offerings.csv") -> pd.DataFrame:
    """Load the supplied course/section/instructor roster (no exam times)."""
    frame = load_csv(file_path)
    required_columns = ["serial_number", "section_id", "course_name", "instructor_name"]
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise ValueError("Course offerings CSV is missing columns: " + ", ".join(missing))
    if frame[required_columns].eq("").any().any():
        raise ValueError("Course offerings CSV contains a blank required value.")
    if frame["serial_number"].duplicated().any():
        raise ValueError("Course offerings CSV contains duplicate serial numbers.")
    return frame


def load_university_dataset(
    data_directory: str | Path = "data", *, validate: bool = True
) -> UniversityDataset:
    """Load all entity CSVs and, by default, validate them together."""
    directory = Path(data_directory)
    frames = {
        name: load_csv(directory / filename)
        for name, filename in DATASET_FILES.items()
    }
    dataset = UniversityDataset(**frames)

    if validate:
        issues = validate_university_dataset(dataset)
        if issues:
            raise DatasetValidationError(issues)
    return dataset


def fingerprint_dataset(dataset: UniversityDataset) -> str:
    """Return a stable hash of all five tables for fair run comparisons."""
    digest = hashlib.sha256()
    for name in DATASET_FILES:
        frame = getattr(dataset, name)
        digest.update(name.encode("utf-8"))
        digest.update(frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return digest.hexdigest()
