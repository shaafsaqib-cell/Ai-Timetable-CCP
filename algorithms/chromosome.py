"""Chromosome and gene helpers for the timetable Genetic Algorithm."""

from __future__ import annotations

from dataclasses import dataclass, replace

from models.timetable import Assignment, Timetable


@dataclass(frozen=True)
class ScheduledClassGene:
    """One scheduled class meeting in a chromosome.

    Course, section, meeting number, and duration describe the required
    teaching. The teacher, room, weekday, and starting period are the values
    that GA operators are allowed to change.
    """

    course_id: str
    section_id: str
    meeting_number: int
    teacher_id: str
    room_id: str
    day: str
    start_period: int
    duration: int = 1

    def to_assignment(self) -> Assignment:
        """Convert this gene into the shared constraint-engine model."""
        return Assignment(
            course_id=self.course_id,
            section_id=self.section_id,
            teacher_id=self.teacher_id,
            room_id=self.room_id,
            day=self.day,
            start_period=self.start_period,
            duration=self.duration,
        )

    def with_placement(
        self, *, teacher_id: str, room_id: str, day: str, start_period: int
    ) -> "ScheduledClassGene":
        """Return a copy with a new resource and time placement."""
        return replace(
            self,
            teacher_id=teacher_id,
            room_id=room_id,
            day=day,
            start_period=start_period,
        )


Chromosome = list[ScheduledClassGene]


def chromosome_to_timetable(chromosome: Chromosome) -> Timetable:
    """Convert every gene in a chromosome to a timetable assignment."""
    return Timetable([gene.to_assignment() for gene in chromosome])


def clone_chromosome(chromosome: Chromosome) -> Chromosome:
    """Copy a chromosome's ordered genes."""
    return list(chromosome)
