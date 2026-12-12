[README.md](https://github.com/user-attachments/files/36263255/README.md)
# Intelligent University Timetable Scheduling System

An academic prototype for building, validating, comparing, viewing, exporting,
and repairing weekly university course timetables. It uses two from-scratch
metaheuristics, a Genetic Algorithm (GA) and Simulated Annealing (SA), with one
shared dataset model, hard-constraint validator, and weighted soft-cost
function.

> **Dataset notice:** The bundled Bahria University Lahore Campus scenario is
> synthetic. Faculty, sections, courses, and room labels are illustrative and
> are not an official Bahria University roster. The assignment did not specify
> minimum dataset sizes; the current sample sizes are representative defaults,
> not a claim that those minimums are met.

## Problem statement

Manual course scheduling must coordinate course offerings, sections, faculty,
rooms, capacities, teaching availability, required contact periods, laboratory
blocks, and a fixed weekly calendar. A locally attractive assignment can make
the rest of the timetable infeasible. This project constructs schedules while
keeping non-negotiable rules separate from weighted preferences. It also
supports disruption repair when a teacher becomes unavailable or a room closes.

## Features

- Generate weekly schedules with a from-scratch GA or SA implementation.
- Schedule course, section, teacher, room, day, start period, and duration.
- Use a five-day, six-period-per-day grid and preserve the Friday prayer break.
- Check teacher, room, and section clashes, capacity, room type, teacher
  availability and daily teaching-hour limits, contact periods, continuous
  laboratory blocks, duplicate assignments, and prayer-period use.
- Score student gaps, lecture streaks, teacher preferences, repeated same-day
  meetings, room changes, teacher workload balance, last-period lectures, and
  CSP or event periods as separate weighted soft penalties.
- View schedules with section, teacher, and room filters; highlight clashes.
- Reschedule an affected schedule after a teacher absence or room closure while
  keeping unrelated assignments fixed where possible.
- Export feasible schedules and algorithm histories as CSV.
- Run a paired GA/SA scalability and parameter-sensitivity experiment matrix.

Hard-invalid final schedules are rejected by the algorithm runners. A schedule
is checked again before export and after rescheduling.

## Technologies

- Python 3.12 (recommended)
- Streamlit for the dashboard and interaction
- Pandas for CSV loading, validation, and data tables
- Matplotlib and Plotly for convergence and dashboard charts
- CSV for entity tables, schedules, experiment records, and histories
- JSON for algorithm run metadata
- Python's standard `random`, `math`, and `time` modules for the optimizer
  implementations and runtime measurement

## Architecture

```text
main.py                     Streamlit application entry point
data/
  loader.py                 CSV reading, dataset model, fingerprinting
  validation.py             Schema, values, and cross-file checks
  generate_synthetic_data.py Sample CSV generator
algorithms/
  chromosome.py             GA/SA meeting gene and timetable conversion
  genetic_algorithm.py      GA initialization, operators, repair, and run
  simulated_annealing.py    SA neighborhoods, acceptance, cooling, and run
models/                     Timetable assignment and entity data classes
constraints/
  hard_constraints.py       Feasibility rules and explanations
  soft_constraints.py       Weighted preference penalties
evaluation/
  fitness.py                Hard/soft separation and final-feasibility gate
  metrics.py                Schedule quality summary metrics
  comparison.py             GA/SA metric grouping
rescheduling/
  rescheduler.py            Teacher-absence and room-closure repair
ui/
  dashboard.py              Sidebar shell and shared styling
  state.py                  Active datasets, schedules, and saved runs
  pages/                    Seven Streamlit pages
experiments/
  run_comparison.py         Reproducible scalability and sensitivity runner
tests/                      Unit tests for constraints, GA, and SA
data/*.csv                  Bundled synthetic example inputs
outputs/                    Generated schedules, graphs, and experiment data
docs/                       Academic report draft and figures to replace
```

Each algorithm creates assignments through the shared chromosome representation
and calls the same hard validator and soft objective. The UI calls those same
backend APIs rather than implementing a second scheduling or scoring path.

## Dataset description

The default CSV files contain 12 courses, 4 sections, 8 teachers, 5 lecture
rooms, 3 laboratories, and 30 weekly slot records. These are verified file
counts from the bundled sample; they do not establish feasibility or minimum
size compliance for a particular course assignment.

| File | Important columns |
| --- | --- |
| `courses.csv` | `course_id`, name, credit hours, lecture/lab type, weekly contact hours |
| `sections.csv` | `section_id`, batch, student count, semicolon-separated enrolled courses |
| `teachers.csv` | ID/name, assigned courses, available/preferred slot IDs, daily hour limit |
| `rooms.csv` | ID/name, capacity, lecture/lab room type |
| `time_slots.csv` | ID, weekday, period, start/end time, schedulability, prayer/CSP/event flags |

The sample has one non-schedulable Friday prayer period. List-valued CSV cells
use semicolons. Identifiers must be unique and references must point to
existing IDs. Teacher preferences must be among that teacher's available slots.

Load and validate the sample:

```python
from data.loader import load_university_dataset

dataset = load_university_dataset("data")
print(dataset.courses.head())
```

To regenerate defaults:

```powershell
python -m data.generate_synthetic_data
```

To change sizes, for example:

```powershell
python -m data.generate_synthetic_data --courses 10 --sections 5 --teachers 8 --lecture-rooms 6 --labs 3 --output data
```

The generator currently contains a 12-course catalog and 12 illustrative
faculty names. Extend those catalogs for larger examples. Back up local CSV
edits before regenerating because the command overwrites the selected output
files.

## Constraint handling and objective

Hard constraints are feasibility conditions. They are never added as weighted
soft costs. `find_all_hard_violations()` returns text explanations; the fitness
layer gives an infeasible timetable infinite total cost and raises an error if
an invalid result is accepted. The hard checks cover unknown or duplicated
assignments, teacher/room/section overlaps, room capacity and type, teacher
availability and daily clock-hour limits, weekly contact periods, continuous
lab blocks, and the Friday prayer break.

Soft rules are independently calculated and multiplied by configurable default
weights. The defaults are: student gaps 5, long lecture streaks 3, teacher
preferences 2, repeated same-day course sessions 3, room changes 1, teacher
workload imbalance 1, last-slot lectures 2, and CSP/events 4. The total soft
cost is the sum of these weighted terms; lower is better. A timetable period
counts as one weekly contact-period unit. Teacher daily-hour limits instead use
the clock-time duration recorded for each slot.

## Genetic Algorithm

The chromosome is a list of fixed course-meeting genes. Each gene stores the
course, section, meeting number, teacher, room, weekday, start period, and
duration. Its required course/section identity and duration do not change.
Initialization uses randomized greedy placement. Parent selection uses a
tournament, crossover uses a one-point cut, mutation changes a gene placement,
and repair greedily reassigns placements to remove clashes. Elitism copies the
best candidates to the next population. A bounded run ends after the configured
generation limit or optional no-improvement patience. It saves the best
feasible timetable, convergence CSV, JSON metadata, and PNG graph.

Example configuration:

```python
from algorithms.genetic_algorithm import GeneticAlgorithmConfig, run_genetic_algorithm

settings = GeneticAlgorithmConfig(
    population_size=30,
    generations=100,
    mutation_rate=0.08,
    crossover_rate=0.85,
    selection_pressure=3,
    random_seed=7,
)
result = run_genetic_algorithm(dataset, settings)
```

## Simulated Annealing

SA starts from a hard-feasible schedule built with the shared initializer. A
neighbor either swaps two meetings' time positions or reassigns a meeting's
teacher, room, and time. The shared repair and hard validator screen candidate
neighbors. A better or equal-cost neighbor is accepted; a worse neighbor is
accepted with probability `exp(-delta / temperature)`. The temperature is
multiplied by the configured cooling rate until the minimum temperature, step
limit, or iteration limit is reached. SA writes its best feasible schedule,
iteration and cost histories, JSON metadata, runtime, and convergence graph.

## Installation and Windows 11 setup

Install 64-bit Python 3.12 and ensure the Python Launcher (`py`) is available.
In PowerShell, change to the project directory and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The `.venv` executable paths avoid needing to change PowerShell's script
execution policy. Dependencies are declared in `requirements.txt`.

## Run the application

```powershell
.\.venv\Scripts\streamlit.exe run main.py
```

The browser dashboard contains Overview, Dataset Management, Generate
Timetable, Timetable Viewer, Algorithm Comparison, Rescheduling, and Export.
Uploaded or edited data is session-scoped. Download edited CSVs from Dataset
Management if you need to retain them outside the current session.

Run automated tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Reproduce the experiments

The full runner is `experiments/run_comparison.py`:

```powershell
.\.venv\Scripts\python.exe -m experiments.run_comparison
```

Its configured study uses seeds 101–110, 50%, 100%, and 150% section scales,
and a nominal budget of 120 search units per run. The baseline comprises 60
runs (3 scales × 10 seeds × 2 algorithms). Sensitivity adds 150 runs on the
100% dataset across three values for each of five parameters. Exact scaled
input tables and fingerprints are saved for paired comparisons. Outputs are
written under `outputs/experiments/`: raw runs, summary means and standard
deviations, convergence records, parameter summaries, constraint observations,
dataset files, individual runs, and graphs.

The budget equalizes GA population evaluations and SA candidate iterations as
configured, but it is not a guarantee of equal CPU work: repair and neighbor
search costs differ. Actual objective evaluations and runtime are recorded
separately. Do not interpret the experiment graph or report as empirical until
the run completes and its manifest shows successful runs. Failed runs remain
recorded and must not be replaced with estimates.

## Team contributions

Replace this template with the actual work split before submission.

| Team member | Student ID | Contribution |
| --- | --- | --- |
| [Name] | [ID] | [e.g., dataset design and validation] |
| [Name] | [ID] | [e.g., GA implementation and tests] |
| [Name] | [ID] | [e.g., SA implementation and experiments] |
| [Name] | [ID] | [e.g., Streamlit interface and report] |

## Project status and limitations

This is a teaching prototype using synthetic data, not a campus production
scheduler. Experiment outputs are generated at run time and are not committed
as sample measurements. Runtime, solution quality, scalability, and the
preferred algorithm must be reported only after a successful experiment run.
See `docs/academic_report_draft.md` for the assignment report template and
clearly marked result and screenshot placeholders.
