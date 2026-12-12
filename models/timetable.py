"""Timetable assignment model."""

from dataclasses import dataclass, field


@dataclass
class Assignment:
    """One course meeting assigned to a teacher, room, and time.

    ``duration`` is a count of consecutive timetable periods. For weekly
    contact-hour validation, each period counts as one contact-hour unit.
    """

    course_id: str
    section_id: str
    teacher_id: str
    room_id: str
    day: str
    start_period: int
    duration: int = 1


@dataclass
class Timetable:
    """A collection of weekly course-meeting assignments."""

    assignments: list[Assignment] = field(default_factory=list)

    def add_assignment(self, assignment: Assignment) -> None:
        """Add an assignment to this timetable."""
        self.assignments.append(assignment)
