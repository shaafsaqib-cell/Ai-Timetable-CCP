# Tests

Run the project unit tests from the repository root with:

```bash
python -m unittest discover -s tests
```

`test_constraints.py` covers each hard check and each soft penalty.
`test_genetic_algorithm.py` covers chromosome structure, initialization,
selection, crossover, mutation, repair, feasibility, stopping, and saved
artifacts. `test_simulated_annealing.py` covers the acceptance formula,
neighbor operations, feasibility, runtime, histories, and saved artifacts.
