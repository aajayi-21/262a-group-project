# IEOR 262A Group Project

Locating Capacitated Facilities: Bounds, Duality, and Branch and Bound.

Team 4 uses seeds 401, 402 and 403, with capacity ratios 2, 4 and 8. The extension is Track C, in which each site may be closed, built small or built large. Part 3 compares CFL, CFL+, CFL-C and CFL-C+.

## Installation

The experiments used Python 3.13 and Gurobi 14.0.0. From the repository root on macOS or Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r "Part 3/requirements.txt"
```

An academic Gurobi license is needed for the larger models. Configure your license on your own machine before starting optimization runs.

## Repository structure

| Folder | Contents |
| --- | --- |
| `Part 1/` | Instance generator, Pyomo models, strengthening experiments, and saved results |
| `Part 2/` | Lagrangian solver, experiment scripts in `work/`, and saved bounds in `results/` |
| `Part 3/` | Solver comparisons, scaling experiments, consistency tests, CSV summaries, and figures |
| `Final_Report/` | LaTeX report sources and report figures |

## Reproduce tables and figures from saved results

The repository includes the experiment results. Run the following from the repository root to summarize the Part 3 results and redraw the figures:

```bash
cd "Part 3"
python summarize.py
python summarize.py --trace L CFL 8 401
python summarize.py --trace L CFL-C 8 401
python part3f_scaling.py --plot-only
```

`summarize.py` writes the Part 3(a)--(e) tables to `Part 3/results/tables/` and prints means over seeds 401--403. It also prints cut-class counts aggregated over the runs. Its default figure is the family S, CFL, ratio 8, seed 401 comparison. The two `--trace` commands redraw the corresponding family L figures. `part3f_scaling.py --plot-only` reads the saved scaling CSV and redraws the scaling figure without running optimization.

| Report material | Saved data or generating script |
| --- | --- |
| Part 1 CFL and Track C tables | `Part 1/results/part1_cfl.csv`, `part1_cfl_c.csv` |
| Part 1 cutoff witness | `Part 1/results/part1_cutoff.csv` |
| Part 2 bounded Lagrangian values | `Part 2/results/part2c_S.csv`, `part2c_L.csv` |
| Part 2 unbounded and warm-start values | `Part 2/results/part2d_S.csv`, `part2d_L.csv` |
| Part 2 aggregate-capacity values | `Part 2/results/part2e_S.csv`, `part2e_L.csv` |
| Part 3(a) integrality gaps | `Part 3/results/tables/part3a_gaps.csv` |
| Part 3(a) small example | `Part 3/part3a_toy_example.py` |
| Part 3(b) heuristic comparison | `Part 3/results/tables/part3b_heuristics.csv` |
| Part 3(c) branching and MIP start comparison | `Part 3/results/tables/part3c_branching.csv` |
| Part 3(d) node selection comparison | `Part 3/results/tables/part3d_node_selection.csv` |
| Part 3(d) progress figures | `Part 3/summarize.py`, using `Part 3/results/traces/` |
| Part 3(e) cut comparison and root bounds | `Part 3/results/tables/part3e_cuts.csv` |
| Part 3(e) reported cut classes | `cuts` fields in `Part 3/results/runs/*.csv`, aggregated by `summarize.py` |
| Part 3(f) results and figure | `Part 3/results/part3f_scaling.csv`, `Part 3/figures/part3f_scaling.png` |

The report comparison tables average over the three seeds separately for each family, formulation and capacity ratio. Node counts are rounded for display. All scaling runs use ratio 4. Scaling lines average the three seeds at each problem size. The report's LaTeX tables contain the displayed entries from these saved results and summaries.

To print the small example, run `python part3a_toy_example.py` from `Part 3`. To compile the report, use the current LaTeX sources in `Final_Report/`, ensure the referenced figure files are included, and compile `main.tex` twice with pdfLaTeX or use Overleaf. Keep the final Overleaf sources synchronized with the repository.

## Repeat the optimization experiments

The following commands assume the repository root is the current directory and the environment is activated.

Part 1:

```bash
cd "Part 1"
python part1.py
python part1_cutoff.py
cd ..
```

Part 2:

```bash
cd "Part 2"
python work/part2c.py
python work/part2d.py
python work/part2e.py
cd ..
```

Part 3:

```bash
cd "Part 3"
python part3a_lp_relaxations.py
python part3a_toy_example.py
python part3_mip_runs.py --family S
python part3_mip_runs.py --family L
python part3f_scaling.py
python summarize.py
cd ..
```

The Part 3 MIP experiment and scaling scripts skip runs already saved. To repeat existing Part 3(b)--(e) runs, use the MIP script's `--force` option. To repeat all scaling solves, first retain a backup of `Part 3/results/part3f_scaling.csv`, then move that file out of its output location before starting the scaling script.

The baseline uses `Presolve=0`, `Cuts=0`, and `Heuristics=0`. Part 3(b)--(e) alternatives change one setting at a time. The Part 3 comparison runs use four threads, a 600-second limit for S and a 300-second limit for L. Part 3(f) uses a 300-second limit for each of its 60 runs. The committed scaling results contain 48 optimal terminations and 12 time-limit terminations.

Optimization runtimes depend on the machine and software environment. Time-limited node counts describe effort observed by the cutoff. Work units are also saved to support comparisons between machines.

## Consistency checks

From the repository root:

```bash
cd "Part 3"
python -m pytest tests -v
```

The 14 tests read saved results. They check feasibility flags, integrality deviations, agreement with independently recomputed objectives, LP and root bounds, agreement of proven optima across settings, agreement with Part 1, Lagrangian lower bounds, heuristic upper bounds, and scaling consistency. Agreement of proven optima is checked with relative tolerance `1e-4`. The feasibility and recomputed-cost fields were recorded when the original solver runs produced their incumbents.

All 14 tests passed when the supplied experiment files were checked together with the completed scaling CSV. Time-limit terminations remain in the saved data and are distinguished from runs that proved optimality.
