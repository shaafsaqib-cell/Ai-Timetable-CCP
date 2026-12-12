"""Small data classes describing university scheduling entities."""

from dataclasses import dataclass, field


@dataclass
class Course:
    """A course and the weekly teaching it requires."""

    course_id: str
    name: str
    weekly_periods: int
    room_type: str = "lecture"
    requires_consecutive_periods: bool = False
    enrollment: int = 0


@dataclass
class Teacher:
    """A teacher with availability and preferred time-slot identifiers."""

    teacher_id: str
    name: str
    available_slots: set[str] = field(default_factory=set)
    preferred_slots: set[str] = field(default_factory=set)
    weekly_period_limit: int | None = None


@dataclass
class Section:
    """A student cohort that attends a set of course offerings."""

    section_id: str
    name: str
    student_count: int = 0


@dataclass
class Room:
    """A teaching room with a type, capacity, and optional availability."""

    room_id: str
    name: str
    room_type: str
    capacity: int
    available_slots: set[str] = field(default_factory=set)
