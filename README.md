# CMP3005 Term Project – CVRP (MediDrone)

This project solves the Capacitated Vehicle Routing Problem (CVRP): a fleet of
at most K vehicles with capacity Q leaves a single depot, every customer is
visited exactly once, and the goal is to minimise the total travel distance.
We compare three methods — the Clarke–Wright savings heuristic, a Genetic
Algorithm and Tabu Search — on four CVRPLIB Set A benchmarks and on
MediDrone, our own Istanbul instance in which crossing the Bosphorus costs
an extra penalty.

**Team:** 

Arda Değer    2366055  -  6055 |
Mehmet Emre İlter    2483949  -  3949 |
Tolga Uslu    2366386  -  6386 |
Oğuz Yavuz  2202562 - 2562 

 **Team seed:** 18952


## Requirements

- Python 3.14 
- Packages in `requirements.txt`

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from the project root.


## Project structure

```
src/
  instance.py        # (Person 1) Problem data: coordinates, demands, Q, K and the rounded distance matrix (+150 Bosphorus penalty)
  parser.py          # (Person 1) Reads and validates CVRPLIB .vrp files; depot -> 0, K from file name, BKS from bks.txt, Bosphorus penalty from header
  solution.py        # (Person 1) Route cost/load, evaluate, independent feasibility checker, gap to BKS
  generator.py       # (Person 1) MediDrone instance generator (seed 18952) + tiny instances (n = 7, 8, 9)
  clarke_wright.py   # (Person 1) Clarke–Wright savings heuristic (baseline, TS starting solution)
  tiny_exact.py      # (Person 1) Exact optimum by brute force for tiny instances (n <= 9)
  ga/ -> GA_kod/src/ga   # (Person 2) Genetic Algorithm; src/__init__.py adds GA_kod/src to the package path so it is importable as src.ga
  ts/                    # (Person 3) Tabu Search
  instances/            # CVRPLIB Set A + MediDrone-n100 + tiny/ (n = 7, 8, 9); bks.txt
  experiments/          # run_experiments.py, plots.py
  results/              # CSV outputs, convergence/, figures
  tests/                # test_*.py
  GA_kod/               # Person 2: GA, Split, param study, complexity
```


## Instances

`n` = number of customers (depot excluded).

| Instance | n | K | BKS / optimum | Source |
|---|---|---|---|---|
| A-n32-k5 | 31 | 5 | 784 | CVRPLIB |
| A-n45-k6 | 44 | 6 | 944 | CVRPLIB |
| A-n60-k9 | 59 | 9 | 1354 | CVRPLIB |
| A-n80-k10 | 79 | 10 | 1763 | CVRPLIB |
| MediDrone-n100 | 100 | 18 | – | our generator (seed 18952) |
| MediDrone-tiny-n7 / n8 / n9 | 7 / 8 / 9 | 3 | 1506 / 2958 / 2802 (exact) | our generator + brute force |


## MediDrone generator 

```bash
python3 -m src.generator
```

`src/generator.py` (Person 1) creates our team-specific problem instance
(locations, demands, capacity, fleet size) - not the routes; the routes are
found by CW, GA and TS.

- **Seed:** 18952 = 6055 + 3949 + 6386 + 2562 (sum of the last four digits of
  all members' student IDs). All randomness comes from this seed, so the same
  instance is produced on every machine.
- **Map:** a 1000 x 1000 square with the depot (central lab) at its centre
  (500, 500); the Bosphorus is the line x = 500 (European side x < 500,
  Asian side x >= 500).
- **Customers:** n = 100 clinics; 80 % in 5 Gaussian clusters (2 European,
  3 Asian) and 20 % uniformly random.
- **Demands and fleet:** demands are integers in [1, 30], capacity Q = 100,
  K = ceil(sum of demands / Q) + 1 = 18.
- **Bosphorus penalty:** an edge between two points on different sides costs
  its Euclidean length + 150; distances are then rounded as in CVRPLIB.
- **Tiny instances:** the same rules with n = 7, 8, 9 (2 clusters, seed
  18952 + n) are used as ground truth for the exact solver.

Run: `python3 -m src.generator` -> `instances/MediDrone-n100.vrp`, `instances/tiny/*.vrp`


### Exact optima for tiny instances

`src/tiny_exact.py` (Person 1) finds the true optimum by brute force
(exhaustive search):

- **Method:** a CVRP solution = a partition of the customers into groups (one
  group per drone) + an order inside every group. We enumerate **every
  partition** of {1..n}, skip those with more than K groups or a group whose
  load exceeds Q, and for each group find its **shortest order** (round trip
  0 -> group -> 0) by trying all permutations. The cheapest partition is the
  optimum.
- **Cache:** the best order of a group is computed once and reused (at most
  2^n = 512 distinct groups for n = 9), which keeps n = 9 under a second.
- **Complexity (recurrences):**
  - orders of m customers: T(m) = m * T(m-1), T(1) = 1  ->  m!
  - partitions (Bell numbers): B(n+1) = sum_{k=0..n} C(n,k) B(k), B(0) = 1
    -> B(7) = 877, B(8) = 4140, B(9) = 21147
  - without the cache the work is O(B(n) * n!), which grows faster than
    exponentially -> only usable for n <= 9; this is why large instances
    need metaheuristics.
- **Validation:** the n = 7 optimum is confirmed by a second, independent
  method (all 7! giant tours + the optimal Split DP of the GA), see
  `tests/test_tiny_exact.py`.

| Instance | n | K | Optimum | Partitions checked |
|---|---|---|---|---|
| MediDrone-tiny-n7 | 7 | 3 | 1506 | 877 |
| MediDrone-tiny-n8 | 8 | 3 | 2958 | 4140 |
| MediDrone-tiny-n9 | 9 | 3 | 2802 | 21147 |

These optima are used by `run_experiments.py --tiny` to count how often GA
and TS reach the optimum in 10 runs.

## Running the algorithms

### Clarke–Wright (Task 3)

```bash
python3 -m src.clarke_wright instances/A-n32-k5.vrp      # or instances/*.vrp
```

`src/clarke_wright.py` (Person 1) is the deterministic baseline and the
starting solution of TS.

- **Start:** one route per customer, 0 -> i -> 0.
- **Savings:** s(i, j) = d(0, i) + d(0, j) − d(i, j): the length saved by
  serving i and j in one route instead of two.
- **Merge rules:** process savings from largest to smallest; merge the routes
  of i and j only if (1) they are different routes, (2) the merged load is at
  most Q, and (3) i and j are both endpoints of their routes (next to the
  depot). Stop when savings become non-positive.
- **Complexity:** n(n−1)/2 savings computed in O(n²), sorted in
  O(n² log n), merges in O(n²) -> **O(n² log n)** overall.
- **Limitation:** greedy, so not optimal, and it does not limit the number of
  routes: on A-n45-k6 it returns 7 routes while K = 6 (flagged as infeasible
  by the checker).

### GA and TS

```bash
# Genetic Algorithm (Person 2) – single run
python3 -m src.ga.run_ga instances/A-n32-k5.vrp --time 30 --seed 1

# Tabu Search (Person 3) – single run through the experiment runner
python3 -m experiments.run_experiments --algos ts --instances instances/A-n32-k5.vrp --seeds 1

# Complexity (log–log) and parameter studies
python3 -m GA_kod.experiments.ga_complexity
python3 -m GA_kod.experiments.ga_param_study
python3 -m experiments.ts_complexity --sizes 25 50 100 200 400 800
python3 -m experiments.ts_param_study instances/A-n80-k10.vrp
```

## Experiments (Task 7)

```bash
python3 -m experiments.run_experiments --seeds 10   # CW, GA, TS on the 4 benchmarks + MediDrone
python3 -m experiments.run_experiments --tiny       # tiny instances vs. exact optimum (5 s per run)
python3 -m experiments.plots                        # figures from results/
```

Protocol:
- 10 seeds per (instance, algorithm): seeds 1–10 (`--seed-base`)
- Equal wall-clock budget for GA and TS: 30 s for n ≤ 50, 60 s otherwise
- CW is deterministic and is run once per instance
- Every reported solution is re-checked by `src/solution.check` (independent referee)
- Gap (%) = 100 · (cost − BKS) / BKS
- Hardware: written to `results/hardware.txt`

Outputs: `results/raw_runs.csv`, `results/summary.csv`, `results/best_solutions.json`,
`results/convergence/*.csv`, `results/crossings.csv`, `results/figures/*.png`.

Run time: the full benchmark run took about 80 minutes on a MacBook Air
(see `results/hardware.txt`); the tiny run takes about 5 minutes.
The raw CSV is saved after every run, so an interrupted run keeps its results.

## Tests

Run from the repository root:

```bash
python3 -m tests.test_basic
python3 -m tests.test_parser
python3 -m tests.test_cw
python3 -m tests.test_generator
python3 -m tests.test_tiny_exact
python3 -m tests.test_ts                 # Person 3
python3 -m GA_kod.tests.test_split       # Person 2
python3 -m GA_kod.tests.test_ga          # Person 2 (~1 min)
```
## Results (10 seeds, equal time budget)

| Instance | CW | GA best / mean | TS best / mean | BKS |
|---|---|---|---|---|
| A-n32-k5 | 842 | 784 / 784.0 | 784 / 784.0 | 784 |
| A-n45-k6 | 997 (7 routes > K, infeasible) | 944 / 952.1 | 944 / 944.0 | 944 |
| A-n60-k9 | 1408 | 1358 / 1361.0 | 1354 / 1355.0 | 1354 |
| A-n80-k10 | 1840 | 1763 / 1773.7 | 1763 / 1763.9 | 1763 |
| MediDrone-n100 | 21849 | 20441 / 20625.0 | 20398 / 20425.8 | – |

Full numbers: `results/summary.csv`. Figures: `results/figures/`.
Bosphorus crossings (`results/crossings.csv`): 9 of 18 CW routes, 8 of 17 GA
and TS routes cross the strait, each crossing route exactly twice.
Tiny instances: GA and TS reach the exact optimum in 10/10 runs (CW too)

## Contributions

| Person | Name | Contribution |
|---|---|---|
| Person 1 | Arda Değer | Parser, instance & distance matrix, feasibility checker, Clarke–Wright, MediDrone generator, tiny exact solver, experiment runner, figures, README |
| Person 2 | Tolga Uslu | Genetic Algorithm (giant tour + Split DP, operators, memetic 2-opt), GA complexity & parameter study |
| Person 3 | Oğuz Yavuz | Tabu Search (moves, delta evaluation, tabu list, aspiration, capacity penalty), TS complexity & parameter study |
| Person 4  | Mehmet Emre İlter | Theory (NP-hardness, reductions, Bin Packing, metric proof), Wilcoxon test, report & slides |

The same table, with percentages, is Appendix A of the report. AI tool usage
is documented in Appendix B.
