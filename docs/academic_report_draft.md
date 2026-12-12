# Intelligent University Timetable Scheduling System

## Academic Project Report Draft

**Institution:** Bahria University, Lahore Campus (synthetic project scenario)  
**Course:** [Course title and code]  
**Instructor:** [Instructor name]  
**Team:** [Team name or number]  
**Submission date:** [Date]  
**Report status:** Draft. Experimental measurements and screenshots are pending.

> **Evidence note.** The bundled input CSVs are synthetic. At the time this
> draft was prepared, no experiment manifest or experiment-result files were
> present in `outputs/experiments/`. The local test run also stopped before
> executing assertions because Windows Application Control blocked Pandas'
> compiled extension. Consequently, this report does not state measured GA/SA
> results, make a performance-based algorithm recommendation, or present
> illustrative graphs as observations. Replace the result placeholders only
> after running the experiment matrix successfully.

## Abstract

University course timetabling assigns each required course meeting to a
qualified teacher, compatible room, section, weekday, and period while meeting
contact-hour requirements and avoiding resource conflicts. This project
implements a modular Python prototype for a five-day, six-period weekly
calendar. It includes CSV-based sample data, a validation layer, a hard and
soft constraint engine, a from-scratch Genetic Algorithm (GA), a from-scratch
Simulated Annealing (SA) search, a Streamlit dashboard, CSV export, and a
rescheduling service. Both optimizers share a chromosome model, feasibility
checks, and weighted soft-cost function. The experiment runner is configured
for paired dataset scales, ten independent random seeds, parameter sensitivity
cases, convergence records, and summary plots. This draft documents the
implemented design and the planned evaluation protocol. Quantitative results
remain unreported because the project environment blocked Pandas before the
dataset loader and optimizers could run. The conclusions therefore describe
the system design and identify the evidence required for a defensible
algorithm comparison rather than asserting an unmeasured winner.

**Keywords:** university timetabling, genetic algorithm, simulated annealing,
hard constraints, soft penalties, rescheduling, Streamlit.

## 1. Introduction

A university timetable coordinates people, rooms, student cohorts, and
instructional time. A course meeting can be individually valid but still
make the full weekly schedule impossible if it consumes the only available
room, overlaps a teacher's other class, or conflicts with a section's required
course. Laboratories add duration and room-type requirements. Campus policy
adds blocked time, while teachers and students benefit from schedules with
fewer undesirable gaps and balanced workloads.

The project, titled *Intelligent University Timetable Scheduling System*,
models this task as a constrained combinatorial search. The intended users are
academic schedulers and faculty members who need to construct or repair a
weekly schedule and inspect why assignments pass or fail. A Streamlit user
interface exposes data management, algorithm setup, schedule viewing,
comparison, rescheduling, and export. CSV is used for inspectable input and
output, which makes the prototype easy to modify without a database service.

The project compares two metaheuristics. A GA searches with a population of
candidate schedules and variation operators. SA searches from one candidate
at a time and sometimes accepts a worse move to escape a local minimum. Both
are implemented in project code rather than delegated to an optimization
solver or algorithm library. These approaches build on established evolutionary
search and annealing ideas.[1][2] The primary methodological requirement is that
they use the same schedule representation, hard rules, soft objective, and
paired inputs. A fair empirical comparison still requires successful runs,
recorded parameters, independent seeds, and clear treatment of failed cases.

## 2. Problem analysis and mathematical model

Let `C` be courses, `S` sections, `T` teachers, `R` rooms, `D` weekdays, and
`P` periods within each day. The bundled grid has five weekdays and six period
indices per day, so it contains 30 records. The Friday prayer period is one
record in the grid but is marked non-schedulable. For a section `s`, let
`C_s` denote its enrolled course set. An offering is a pair `(c, s)` for which
`c` belongs to `C_s`.

The schedule consists of assignments

`a_i = (c_i, s_i, t_i, r_i, d_i, p_i, l_i)`,

where `c_i` is the course, `s_i` the section, `t_i` the teacher, `r_i` the
room, `d_i` the day, `p_i` the first period, and `l_i` the number of occupied
consecutive periods. GA/SA genes additionally retain a meeting number so the
required meetings remain aligned through genetic operators. Course and
section identity, meeting identity, and duration are fixed by the chromosome
template; search changes placement resources and time.

For each course offering `(c, s)`, the sum of durations must equal its weekly
contact-period requirement `h_c`:

`sum(l_i for assignments with c_i = c and s_i = s) = h_c`.

For every pair of assignments with overlapping occupied periods, the teacher,
room, and section resource identifiers must differ. Each chosen room must
have capacity at least the section enrollment and its room type must match the
course type. Every occupied time-slot identifier must be in the teacher's
availability list and must be schedulable. For continuous labs, the offering
is represented as one assignment whose duration equals its required weekly
contact periods. Teacher daily clock-hour load is checked against that
teacher's maximum using the start/end times from the slot table.

This feasibility-first formulation follows the standard distinction between
hard feasibility conditions and soft quality preferences in course
timetabling.[3][4] Satisfying all hard rules is a precondition for accepting a
final schedule. Among feasible schedules, the search minimizes a weighted sum
of soft penalties; a preference score cannot compensate for a real clash.

## 3. Stakeholder requirements

The main stakeholder groups and their needs are summarized below.

| Stakeholder | Need | System response |
| --- | --- | --- |
| Academic scheduler | Build a complete weekly schedule without clashes | GA/SA generation and final hard validation |
| Students and section coordinators | Avoid concurrent classes and excessive idle gaps | Section-clash rule and student-gap penalty |
| Teachers | Respect availability, preferences, and daily workload limits | Availability and daily-hour hard checks; preference and workload penalties |
| Department staff | Match courses to suitable rooms and capacities | Room-type and capacity checks |
| Lab coordinators | Reserve laboratories for required continuous blocks | Lab-room matching and consecutive-duration validation |
| Campus administration | Preserve prayer time and event/CSP periods | Blocked Friday prayer rule; CSP/event soft penalty flags |
| Project evaluators | Understand, compare, and reproduce algorithm behavior | Run metadata, seeds, cost histories, CSV summaries, and graphs |

The current synthetic dataset is for demonstration. A production deployment
would require an authorized roster, enrollment data, room inventories,
teacher/course qualifications, institutional calendar, and explicit policy
approval for priority weights and schedule overrides.

## 4. Hard and soft constraints

### 4.1 Hard constraints

The validator in `constraints/hard_constraints.py` checks each rule and
returns a human-readable explanation for every detected violation.

1. A teacher cannot teach overlapping classes.
2. A room cannot host overlapping classes.
3. A section cannot attend overlapping classes.
4. Room capacity must meet section enrollment.
5. Labs use laboratory rooms; lecture courses use lecture rooms.
6. Teachers are only scheduled in available slots.
7. Each enrolled course offering receives its required weekly contact periods.
8. A lab marked as consecutive, including the supported three-credit lab
   condition, must be represented as one block spanning the required duration.
9. The Friday prayer period remains free.
10. Invalid references, exact duplicate assignments, out-of-grid periods, and
    teacher daily clock-hour limits are rejected.

The last item extends the initial assignment rule list by using the provided
teacher daily limit field and by adding explicit duplicate checks. Hard rules
are not converted into soft penalties. `evaluation/fitness.py` reports
infeasible schedules with infinite total cost and provides an assertion used
before a final solution is returned.

### 4.2 Soft constraints

Soft rules express preferences rather than feasibility. The current default
weights in `constraints/soft_constraints.py` are listed below. The raw count or
imbalance is multiplied by the corresponding weight before the terms are
summed.

| Soft rule | Default weight | Meaning |
| --- | ---: | --- |
| Student gaps | 5 | Empty periods between a section's first and last class in a day |
| Long lecture streaks | 3 | Lecture periods beyond three consecutive periods |
| Teacher preferences | 2 | Scheduled periods outside a teacher's declared preferred slots |
| Repeated course same day | 3 | Additional meetings of the same course for a section on one day |
| Room changes | 1 | Room changes between neighboring daily meetings of a section |
| Teacher workload imbalance | 1 | Sum of each teacher's variance in occupied periods across weekdays |
| Last-slot lectures | 2 | Theory periods placed in the final period of a day |
| CSP and events | 4 | Occupied periods flagged for CSP hours or university events |

The cost is the sum of the weighted soft penalties. The weights are project
defaults, not values approved by Bahria University. A sensitivity study of
these weights would be useful future work; the current experiment matrix
studies selected GA/SA search parameters instead.

## 5. Search-space complexity

Timetabling combines discrete assignment choices and coupled resource
constraints. For `m` required meeting genes, let `q_i` be the number of
teacher-room-time placements available to gene `i` before considering
interactions with other genes. A loose upper bound on placement combinations
is `product(q_i)` over all genes. Constraints prune most combinations, but
choices are coupled: selecting one slot affects teacher, room, and section
availability for other meetings. Research treats university timetabling as a
computationally difficult combinatorial optimization problem.[4] The search space grows
combinatorially rather than linearly with the number of class meetings. This
project uses constructive repair and local/evolutionary search instead of
enumerating all schedules.

The default data has 62 weekly contact-period units across its 24 enrolled
course offerings, based on the bundled CSV contents. This is not the same as
62 GA genes in every configuration: a consecutive lab compresses several
contact periods into one duration-bearing gene. For a one-period meeting,
there are at most 29 schedulable weekly start positions before teacher, room,
section, capacity, and clash restrictions. The raw time-only combination
bound is therefore already large for dozens of meetings; adding teacher and
room choices increases it further. This bound is illustrative and is not an
estimate of the number of feasible schedules.

The GA population has `N` chromosomes. Each chromosome has `m` genes, and the
implementation repeatedly enumerates placements, repairs conflicts, and
calculates soft costs. Per generation, the direct cost is at least linear in
the population and number of genes, while placement enumeration and repair
can add further work. SA evaluates one current schedule and attempts neighbors
in sequence; its total work depends on the number of iterations, failed
neighbor attempts, and repair effort. Runtime must consequently be measured,
not inferred only from iteration counts.

## 6. Genetic Algorithm design and implementation

The GA implementation is in `algorithms/genetic_algorithm.py`; the gene data
class and conversion helpers are in `algorithms/chromosome.py`.

**Initialization.** The template creates one unit-duration gene per required
contact period for ordinary courses. A continuous lab is one multi-period
gene. The initializer orders constrained/longer genes early, randomizes
equally difficult choices, and greedily places them. It retries repair a
bounded number of times and raises `NoFeasibleTimetableError` if no feasible
initial schedule is found.

**Selection.** Tournament selection samples a configurable number of
population members and returns the lowest-soft-cost candidate. Hard-invalid
chromosomes are not included in a population.

**Crossover.** One-point crossover exchanges aligned gene placements after a
random cut. The template fields remain in the same positions, so the courses,
sections, meeting numbers, and durations stay fixed.

**Mutation.** Each gene is independently considered for mutation. A selected
gene receives an alternative eligible teacher, room, day, and start period
from the placement enumerator. The operation may introduce interactions with
other genes, so it is followed by repair.

**Repair and elitism.** Repair greedily reassigns candidate placements while
checking resource overlaps, availability, room compatibility, daily teaching
hours, and then running the complete hard validator. If repair fails during a
generation, an already-feasible parent is retained. Elitism copies the
configured number of lowest-cost candidates unchanged into the next
generation.

**Termination and outputs.** The generation limit is configurable; an
optional no-improvement patience value can end the run early. The best
schedule is validated again before saving. The result includes runtime,
objective evaluation count, dataset fingerprint, convergence history, and
paths to the timetable CSV, metadata JSON, and convergence image.

## 7. Simulated Annealing design and implementation

The SA implementation is in `algorithms/simulated_annealing.py`. It uses the
same feasible initializer, chromosome, repair function, hard validator, and
soft objective as the GA.

SA's current state is a feasible chromosome. A neighbor operation either
swaps the weekday/start-time positions of two meetings or reassigns one meeting
to a different eligible teacher, room, or time. The proposed chromosome is
repaired and checked before its soft cost is calculated. For a candidate cost
change `delta = candidate_cost - current_cost` and temperature `T`, the
acceptance probability for a worse move is

`P = exp(-delta / T)` for `delta > 0`.

Improving and equal-cost moves are accepted with probability one. The best
feasible schedule is stored separately from the current state, so accepting a
worse move does not erase the best result. Temperature is reduced by the
cooling-rate multiplier. The run stops at the minimum temperature, temperature
step cap, or optional iteration cap. The saved artifacts include the best
timetable, iteration history, cost history, runtime, run settings, dataset
fingerprint, objective evaluation count, and convergence plot.

The SA search is stochastic. A fixed random seed makes an individual run
repeatable under the same Python/runtime and input conditions, but a single
seed is not sufficient for an algorithm-level conclusion. Independent seeds
are therefore planned for the experiment matrix.

## 8. Fitness and cost function

Let `H(x)` be the set of hard violations for timetable `x`, and let
`p_j(x)` be the raw value for soft rule `j` with weight `w_j`. The implementation
reports the hard and soft values separately:

`soft_cost(x) = sum_j w_j p_j(x)`.

The total feasibility-aware comparison value is

`total_cost(x) = soft_cost(x)` if `H(x)` is empty, and infinity otherwise.

This gives the optimizer a clear rule: only hard-valid candidates are eligible
for final acceptance, and among such candidates, lower weighted soft cost is
preferred. The GA and SA both call the same penalty functions. A final schedule
is revalidated independently rather than trusting only the optimizer's
internal state. `evaluation/metrics.py` also derives summary values from these
same functions; it does not return fixed placeholder scores.

## 9. Experimental setup

The runner `experiments/run_comparison.py` defines the experiment protocol.
The configured baseline has ten seeds, 101 through 110, and three section
scales. At each scale, both algorithms use the same scaled dataset, random
seed, repair-attempt setting, hard rules, and soft weights. The runner saves a
fingerprint and the scaled CSVs used for pairing.

The baseline budget is 120 nominal search units. The baseline GA uses
population size 20 and five generations after the initial population, giving
six evaluated populations of 20. SA starts with one candidate and is capped at
119 neighbor iterations. Repair attempts are set to 10 in this experiment
configuration. This makes nominal candidate budgets comparable; it does not
ensure equal CPU operations because GA repair and SA neighbor retries can do
different amounts of work. Actual objective evaluations and runtime are
recorded separately to make this limitation visible.

The scalability matrix uses 50%, 100%, and 150% of the four bundled sections,
rounded to 2, 4, and 6 sections. At 150%, the runner clones synthetic
sections and adds expansion faculty to preserve a possible course-teacher
assignment. Those generated rows are not real university records. The baseline
requires 3 scales × 10 seeds × 2 algorithms = 60 algorithm runs.

Sensitivity is one parameter at a time on the 100% dataset, with the remaining
settings held at their baseline values. The runner defines three values for
each of five parameters: GA population size 10/20/30, mutation rate
0.02/0.08/0.20, selection pressure 1/3/5, SA initial temperature 1/10/100,
and SA cooling rate 0.80/0.90/0.98. Each value is run with ten seeds, adding
150 attempts. The complete configured matrix therefore requests 210 runs.

## 10. Results and graphs

### 10.1 Execution status

**No empirical result is available in this draft.** The project run attempt
could not import Pandas because Windows Application Control blocked a compiled
Pandas extension in the available Python 3.15 environment. The experiment
runner did not reach dataset loading or call either optimizer, and
`outputs/experiments/` contained no manifest, run rows, or graphs when audited.
This is an environment blocker, not an algorithm result. No failed schedule or
zero-penalty score is inferred from it.

The following tables are deliberately blank until a successful execution.

**Table 1. Baseline results by scale and algorithm**

| Scale | Algorithm | Successful runs / 10 | Hard violations (mean) | Soft cost (mean ± SD) | Runtime seconds (mean ± SD) | Evaluations (mean) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 50% | GA | [pending] | [pending] | [pending] | [pending] | [pending] |
| 50% | SA | [pending] | [pending] | [pending] | [pending] | [pending] |
| 100% | GA | [pending] | [pending] | [pending] | [pending] | [pending] |
| 100% | SA | [pending] | [pending] | [pending] | [pending] | [pending] |
| 150% | GA | [pending] | [pending] | [pending] | [pending] | [pending] |
| 150% | SA | [pending] | [pending] | [pending] | [pending] | [pending] |

Report successful and failed run counts together. Hard violations should be
zero for every returned final timetable because both runners validate before
returning; a run that raises an error is a failed run, not a feasible result.
Use sample standard deviation across the successful independent seeds and
state the denominator for each row.

**Figure 1. GA and SA convergence by dataset scale**  
`[GRAPH PLACEHOLDER: Insert outputs/experiments/graphs/convergence_cost.png after a successful run. Preserve the axes and legend. Do not draw a mock curve.]`

**Figure 2. Mean runtime with standard deviation**  
`[GRAPH PLACEHOLDER: Insert outputs/experiments/graphs/runtime_comparison.png after a successful run.]`

**Figure 3. Scalability, runtime versus section scale**  
`[GRAPH PLACEHOLDER: Insert outputs/experiments/graphs/scalability_comparison.png after a successful run.]`

**Figure 4. Mean soft cost and standard deviation across seeds**  
`[GRAPH PLACEHOLDER: Insert outputs/experiments/graphs/mean_std_across_seeds.png after a successful run.]`

## 11. Scalability and sensitivity analysis

Scalability should be evaluated using both runtime and schedule quality as the
number of sections grows. The runner's 150% case increases sections from four
to six and adds synthetic expansion faculty, while retaining the same course
catalog, room set, and weekly grid. This isolates one workload dimension but
does not represent every form of university growth. It may increase section
competition for rooms and teachers differently from adding new courses or
facilities. Report dataset sizes and fingerprints with the results so the
reader can distinguish paired input differences from algorithm differences.

The sensitivity analysis should show mean soft cost, standard deviation, and
runtime for each tested parameter value. For population size, the configured
generation count is adjusted to keep the nominal GA candidate budget constant.
This means population size changes both population breadth and number of
generations; interpret the result as a population-size trade-off at fixed
budget, not as an isolated parameter effect independent of search depth. The
SA temperature and cooling settings change the move-acceptance trajectory and
may also affect the number of iterations before termination. Verify actual
objective evaluations in the raw data before comparing cost curves.

The project has no measured scalability or sensitivity trend yet. Fill this
section from `summary_statistics.csv`, `parameter_sensitivity.csv`, and
`convergence_curves.csv`. Explain outliers and report failures rather than
discarding them without a reason.

**Figure 5. Parameter sensitivity with seed variation**  
`[GRAPH PLACEHOLDER: Insert outputs/experiments/graphs/parameter_sensitivity.png after a successful run.]`

## 12. Comparison and recommended algorithm

GA offers population-level exploration and can preserve several good schedules
through elitism. Its repair step works on complete candidate schedules; this
can be effective when variation retains useful partial placements, but repair
can be costly. SA has a simpler single-state search and can accept worse moves
at higher temperatures, which may help it leave a local minimum. Its outcome
depends on the neighborhood, cooling schedule, and temperature settings.
These are design properties, not evidence that one algorithm wins on this
dataset.

**Recommendation: pending experimental evidence.** No GA-versus-SA winner is
recommended in this draft because no successful comparison runs were produced.
After the experiment matrix runs, select an algorithm only after comparing
feasibility, soft-cost distribution, runtime, convergence, and sensitivity
across seeds. If quality and runtime trade off, state the operational priority
and show the supporting values rather than collapsing them into an unsupported
single ranking.

## 13. Ethical and social considerations

Timetables affect access to education, faculty workload, commuting, caregiving,
and the use of shared campus facilities. A penalty function encodes choices
about whose preferences matter and how conflicts are prioritized. The default
weights are engineering defaults, not neutral facts. They should be reviewed
with students, instructors, disability services, campus operations, and
academic leadership before real use.

The synthetic dataset contains fictional names and should not be mistaken for
personnel data. A production system would process identifiable schedules and
possibly accommodation information. It should minimize personal data, enforce
role-based access, define retention periods, protect exported files, and avoid
placing sensitive notes in CSVs or experiment logs. Availability and
preference data should be collected with transparent purposes and a process to
correct errors.

Automated scheduling should remain reviewable. The system explains hard-rule
violations, preserves input CSVs as inspectable records, and allows a human
scheduler to examine the proposed schedule. Rescheduling can redistribute
burden; therefore a repair should disclose what changed and support human
approval before institutional publication. Equal treatment also requires
checking whether repeated late periods, fragmented days, or long commutes fall
disproportionately on particular groups. The current prototype does not include
protected attributes and must not infer them.

## 14. Limitations and future improvements

The current data is a small synthetic example, and the assignment's minimum
data counts were not specified. Room availability is not modeled as a separate
input table. The timetable uses period indices for clashes and weekly contact
requirements; clock duration is read for the teacher's daily-hour cap. The
default soft weights have not been calibrated with campus stakeholders.

The algorithms use randomized greedy repair. A bounded repair failure can
occur even when a feasible schedule exists, so “no feasible schedule found” is
not necessarily a proof of mathematical infeasibility. Neighbor generation
and repair may also restrict which parts of the feasible search space are easy
to reach. The current experiment's budget is a candidate/iteration budget,
not a strict equal-CPU or equal-constraint-check budget. The experiment suite
must be run and reviewed before its graph and summary outputs can support a
claim about performance.

Recommended next steps are: run and archive the full experiment matrix in a
permitted Python environment; add end-to-end tests for data validation,
rescheduling, export, and Streamlit filters; add explicit room availability;
make soft weights editable and versioned; assess schedules for fairness and
accessibility; consider benchmark datasets; record hardware and software
versions; and evaluate hybrid local-search or larger-neighborhood repair
methods. Any change to the constraints or objective should be accompanied by a
new dataset fingerprint and a fresh experiment run.

## 15. Conclusion

This project provides a modular design for a timetable scheduling prototype
that separates data loading, scheduling, constraints, evaluation, rescheduling,
and UI code. GA and SA share a representation and feasibility/objective
functions, which is a sound basis for a controlled comparison. The hard
validator checks resource clashes, room suitability, availability, weekly
contact periods, continuous labs, prayer time, duplicates, and teacher daily
limits; soft rules measure preferences without weakening feasibility.

The report cannot conclude that either algorithm is faster or produces a
better schedule because the requested experiments have not yet run. The next
academic step is to execute the documented 210-run matrix in the Windows
Python 3.12 environment, confirm that each final timetable passes hard
validation, inspect the saved manifest and raw CSVs, and replace the marked
tables and graph placeholders with those actual outputs. Until then, the
system's design is documented, but its comparative performance remains an
open empirical question.

## 16. References

[1] J. H. Holland, *Adaptation in Natural and Artificial Systems: An
Introductory Analysis with Applications to Biology, Control, and Artificial
Intelligence*. Ann Arbor, MI: University of Michigan Press, 1975.
[Bibliographic record](https://books.google.com/books?id=Qk5RAAAAMAAJ).

[2] S. Kirkpatrick, C. D. Gelatt Jr., and M. P. Vecchi, “Optimization by
Simulated Annealing,” *Science*, vol. 220, no. 4598, pp. 671–680, 1983.
[https://doi.org/10.1126/science.220.4598.671](https://doi.org/10.1126/science.220.4598.671).

[3] E. K. Burke and S. Petrovic, “Recent research directions in automated
timetabling,” *European Journal of Operational Research*, vol. 140, no. 2,
pp. 266–280, 2002. [https://doi.org/10.1016/S0377-2217(02)00069-3](https://doi.org/10.1016/S0377-2217(02)00069-3).

[4] A. Bettinelli, V. Cacchiani, R. Roberti, and P. Toth, “An overview of
curriculum-based course timetabling,” *TOP*, vol. 23, no. 2, pp. 313–349,
2015. [https://doi.org/10.1007/s11750-015-0366-z](https://doi.org/10.1007/s11750-015-0366-z).

## Appendix A. Figures to capture

Replace each bracketed box with a screenshot captured from the running
application. Include enough browser content to show the page heading and the
relevant result; remove personal or sensitive data before submission.

1. **[SCREENSHOT PLACEHOLDER: Dashboard]** Show entity counts and latest
   timetable status using the synthetic sample data.
2. **[SCREENSHOT PLACEHOLDER: Dataset Management]** Show a table preview and a
   successful validation result.
3. **[SCREENSHOT PLACEHOLDER: Generate Timetable]** Show the chosen algorithm,
   settings, and a completed run summary.
4. **[SCREENSHOT PLACEHOLDER: Timetable Viewer]** Show the weekly grid and a
   section or teacher filter selection.
5. **[SCREENSHOT PLACEHOLDER: Algorithm Comparison]** Show both algorithm
   results only after both have been run against the same dataset fingerprint.
6. **[SCREENSHOT PLACEHOLDER: Rescheduling]** Show the disruption selection,
   successful repair message, and number of changed assignments.
7. **[SCREENSHOT PLACEHOLDER: Export]** Show the timetable CSV download
   control for a hard-valid schedule.

## Appendix B. Experiment artifact checklist

Before submission, confirm that `outputs/experiments/` contains
`experiment_manifest.json`, `all_experiment_results.csv`,
`summary_statistics.csv`, `parameter_sensitivity.csv`,
`convergence_curves.csv`, `constraint_frequency.csv`, and the `graphs/`
images. Check the manifest's requested, completed, and failed run counts. Use
only successful recorded measurements in the report, retain failure details,
and include the exact run configuration and software environment in the final
submission.
