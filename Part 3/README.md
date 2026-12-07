# Part 3 — LP gaps, branch and cut, search strategies, scaling

Team 4: seeds 401, 402, 403; capacity ratios 2, 4, 8; families S (20 × 80) and L (100 × 500).

The handout doesn't say whether Part 3 is about the base model or our extension,
so **every experiment runs all four formulations**:

| Track | Weak | Strong ("+") |
|---|---|---|
| base | (CFL) | (CFL+): adds x_ij ≤ d_j y_i |
| C (modular capacity) | (CFL-C) | (CFL-C+): adds x_ij ≤ d_j (y_is + y_il) |

The formulations are built by the Part 1 builders (`Part 1/cfl_model.py`) and
are not redefined here.

## Files

| File | What it does |
|---|---|
| `config.py` | Everything that decides which numbers are produced: seeds, formulations, the nine runs, time limits, thread count, folders |
| `models.py` | Pyomo model → LP file in `instances/` → gurobipy model; reads solutions back; **independent feasibility check** from the instance data |
| `runner.py` | One Gurobi run: settings, log file, callback (first incumbent, search trace), root bound and cut classes read from the log |
| `heuristic.py` | Our MIP-start heuristic for 3(c): greedy capacity cover + local search over transportation LPs |
| `part3a_lp_relaxations.py` | 3(a): LP relaxations of all formulations → `results/part3a_lp.csv` |
| `part3a_toy_example.py` | 3(a): one-site example of why the (CFL) gap grows with the ratio |
| `part3_mip_runs.py` | 3(b)–(e): the nine Gurobi runs per instance and formulation → `results/runs/<family>_<form>.csv` |
| `summarize.py` | Tables for 3(a)–(e) → `results/tables/`, figure for 3(d) → `figures/` |
| `part3f_scaling.py` | 3(f): runs with \|I\| = 20…100 and the plot → `results/part3f_scaling.csv`, `figures/part3f_scaling.png` |
| `tests/test_consistency.py` | Consistency checks for the report (handout rule 2) |

## The nine runs (parts b–e)

Every run uses the project's solver settings (`Presolve=0, Cuts=0, Heuristics=0`,
`GUROBI_SETTINGS` in Part 1) and changes **one** thing. Defined in `config.RUNS`:

| Run | Part | Change |
|---|---|---|
| `baseline` | b–e | none |
| `heuristics` | b | `Heuristics=0.05` |
| `varbranch2` | c | `VarBranch=2` (most fractional) |
| `varbranch3` | c | `VarBranch=3` (strong branching) |
| `mipstart` | c | MIP start from `heuristic.py` |
| `mipfocus1` | d | `MIPFocus=1` |
| `mipfocus3` | d | `MIPFocus=3` |
| `cuts2` | e | `Cuts=2` |
| `impliedcuts2` | e | `ImpliedCuts=2` (with `Cuts=0`) |

## Reproduce

Python 3.13 and a Gurobi license (family L needs the academic license, not the pip one).

```bash
python -m venv .venv && source .venv/bin/activate      # or: uv venv --python 3.13
python -m pip install -r "Part 3/requirements.txt"
cd "Part 3"
```

Then, in order:

```bash
python part3a_lp_relaxations.py          # 3(a) LP bounds, S and L  (~1 min)
python part3a_toy_example.py             # 3(a) small example        (seconds)
python part3_mip_runs.py --family S      # 3(b)-(e) on family S      (a few minutes)
python part3_mip_runs.py --family L      # 3(b)-(e) on family L      (hours, see below)
python part3f_scaling.py                 # 3(f)                      (up to ~1-2 h)
python summarize.py                      # all tables and the 3(d) figure
python -m pytest tests -v                # consistency checks
```

`summarize.py --trace L CFL 8 401` draws the 3(d) figure for a different instance
(its traces are saved for the `baseline`, `mipfocus1` and `mipfocus3` runs of every instance).

### Family L: time and splitting the work

Each run has a time limit (`config.TIME_LIMIT`: 600 s for S, 300 s for L). The strong
formulations solve L in seconds to a minute; the weak ones often hit the limit
(Part 2's IP for (CFL) on L needed up to 600+ s). Worst case for all of family L is
9 instances × 4 formulations × 9 runs × 300 s ≈ 27 h, mostly from the weak formulations.

`part3_mip_runs.py` writes each run as soon as it finishes and **skips runs that are
already saved**, so it can be stopped and restarted. Each formulation has its own
results file, so team members can split the work by formulation and commit their
files without conflicts:

```bash
python part3_mip_runs.py --family L --forms CFL       # member 1
python part3_mip_runs.py --family L --forms CFL-C     # member 2
python part3_mip_runs.py --family L --forms CFL+ CFL-C+   # member 3
```

Other options: `--runs baseline cuts2`, `--ratios 2 4`, `--seeds 401`, `--time-limit 120`,
`--force` (redo saved runs).

## Reproducibility notes

- Gurobi is deterministic for a fixed version, parameter set, thread count and machine
  type. The thread count is fixed (`config.THREADS = 4`), and every row records the
  Gurobi version and threads. **Work units** (`work` column, Gurobi's deterministic effort
  measure) are saved next to wall time; compare runs from different machines by work,
  not seconds.
- The heuristic is limited by a count of LPs (`heuristic.MAX_EVALUATIONS`), not by time,
  so it returns the same MIP start on every machine. It uses only the instance data, so
  both formulations of a track get the same start.
- Every Gurobi log is kept in `logs/<instance>_<run>.log` (not committed; regenerated by
  the runs), and every model in `instances/<instance>.lp`.

## What is measured, and how

| Column | Meaning |
|---|---|
| `obj`, `bound`, `status` | best value found, best bound, `optimal` or `time_limit` |
| `nodes`, `time_s`, `work` | Gurobi's node count, wall time, work units |
| `root_bound` | z_root: BestBd on the last log line of the root node (0 nodes explored) |
| `root_incumbent` | incumbent on that line (NaN = none yet) |
| `first_inc_time_s`, `first_inc_nodes`, `first_inc_value` | first incumbent, from the MIPSOL callback (for `mipstart`, the start itself at time 0) |
| `cuts` | cut classes and counts from the log's `Cutting planes:` block |
| `feasible`, `max_violation`, `obj_recomputed` | independent check of the incumbent against the instance data |
| `heur_*` | `mipstart` runs only: heuristic value, greedy value, LPs solved, time |

z_IP of an instance is the best value found by any run of either formulation of the track
(`summarize.reference_values`); `ip_proven` says whether some run proved it optimal.

Root gaps in 3(b): `root_gap_pct` is Gurobi's gap at the end of the root,
(root incumbent − z_root) / root incumbent, which is undefined without an incumbent
(the usual case with `Heuristics=0`); `root_bound_gap_pct` is (z_IP − z_root) / z_IP.

Gap closed in 3(e): (z_root − z_LP) / (z_IP − z_LP), with z_LP of the same formulation.

**Note on z_root with cuts off.** With `Cuts=0, Presolve=0` the root bound can still be
slightly above z_LP: Gurobi tightens the root node after its first LP solve without
adding cuts (e.g. (CFL) on S ratio 8 seed 401: z_LP = 37509.66, z_root = 38142.31; both
values show in the log). The tests therefore check z_LP ≤ z_root ≤ z_IP, not equality.
