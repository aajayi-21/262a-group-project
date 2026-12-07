"""Parts 3(b)-(e): the nine Gurobi runs of every instance and formulation.

    python part3_mip_runs.py --family S                       # everything on family S
    python part3_mip_runs.py --family L --track base          # CFL and CFL+ on family L
    python part3_mip_runs.py --family L --forms CFL-C+ --runs baseline cuts2
    python part3_mip_runs.py --family S --force               # redo runs already saved

The runs are listed in config.RUNS: the solver settings of the project
(Presolve=0, Cuts=0, Heuristics=0) and eight runs that each change one
parameter.  Each run is one row of results/runs/<family>_<form>.csv, written
as soon as the run ends.  Runs already in the file are skipped, so an
interrupted job resumes where it stopped, and team members can split the
work by formulation (each formulation has its own file) and commit their
files.  For the runs in config.TRACE_RUNS the search progress is saved to
results/traces/<tag>_<run>.csv for the plot of Part 3(d).

Every solution is checked against the instance data (models.max_violation)
and its cost recomputed, independently of Gurobi.
"""
import argparse
import csv
import functools
import math
import os

from config import (FEAS_TOL, FORMULATIONS, RATIOS, RESULTS, RUNS, RUNS_DIR, SEEDS, TIME_LIMIT,
                    TRACE_RUNS, TRACES, TRACKS, file_tag, instance, instance_tag,
                    track_of)
from heuristic import heuristic
from models import (cost, gurobi_model, max_violation, max_y_rounding, read_solution,
                    set_mip_start)
from runner import solve_mip

COLUMNS = ['family', 'form', 'ratio', 'seed', 'run', 'part', 'params', 'time_limit',
           'status', 'obj', 'bound', 'mip_gap', 'nodes', 'simplex_iters', 'time_s', 'work',
           'root_bound', 'root_incumbent', 'first_inc_time_s', 'first_inc_nodes',
           'first_inc_value', 'cuts', 'n_open', 'n_large', 'max_violation', 'y_rounding',
           'feasible', 'obj_recomputed', 'heur_value', 'heur_greedy', 'heur_lps', 'heur_time_s',
           'threads', 'gurobi']


def results_file(fam, form):
    return os.path.join(RUNS_DIR, f'{fam}_{file_tag(form)}.csv')


def done_runs(path):
    """(ratio, seed, run) of the rows already in a results file."""
    if not os.path.exists(path):
        return set()
    with open(path) as fh:
        return {(int(r['ratio']), int(r['seed']), r['run']) for r in csv.DictReader(fh)}


def append_row(path, row):
    row = {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def drop_rows(path, keys):
    """Remove the rows with (ratio, seed, run) in `keys` (for --force)."""
    if not os.path.exists(path):
        return
    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh)
                if (int(r['ratio']), int(r['seed']), r['run']) not in keys]
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


def save_trace(tag, run, trace):
    os.makedirs(TRACES, exist_ok=True)
    with open(os.path.join(TRACES, f'{tag}_{run}.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['time_s', 'nodes', 'incumbent', 'bound'])
        w.writerows(trace)


@functools.cache
def mip_start_solution(fam, track, ratio, seed):
    """heuristic.py's solution of an instance.  It depends on the track only,
    so both formulations of a track share it and it is computed once."""
    return heuristic(instance(fam, ratio, seed), TRACKS[track][0])


def run_instance(fam, form, ratio, seed, runs, time_limit, path):
    """All requested runs of one instance and formulation."""
    inst = instance(fam, ratio, seed)
    tag = instance_tag(fam, form, ratio, seed)
    model = gurobi_model(inst, form, tag)

    for run in runs:
        spec = RUNS[run]
        start = None
        if spec.mip_start:
            heur = mip_start_solution(fam, track_of(form), ratio, seed)
            start = lambda m, sol=heur[0]: set_mip_start(m, inst, form, sol)   # noqa: E731

        row, trace, solved = solve_mip(model, spec.params, time_limit, f'{tag}_{run}',
                                       start=start, record_trace=run in TRACE_RUNS)

        # Check the incumbent against the instance data, independently of Gurobi.
        if solved.SolCount:
            sol = read_solution(solved, inst, form)
            row.update(n_open=len(sol.open),
                       n_large=sum(k == 'l' for k in sol.open.values()),
                       max_violation=max_violation(inst, form, sol),
                       y_rounding=max_y_rounding(solved, inst, form),
                       obj_recomputed=cost(inst, form, sol))
            row['feasible'] = row['max_violation'] <= FEAS_TOL
        if spec.mip_start:
            sol, value, info = heur
            row.update(heur_value=value, heur_greedy=info['greedy_cost'],
                       heur_lps=info['evaluations'], heur_time_s=round(info['seconds'], 3))

        row.update(family=fam, form=form, ratio=ratio, seed=seed, run=run, part=spec.part,
                   params=';'.join(f'{k}={v}' for k, v in spec.params.items())
                   + ('MIPStart=heuristic' if spec.mip_start else ''),
                   time_limit=time_limit)
        append_row(path, row)
        if run in TRACE_RUNS:
            save_trace(tag, run, trace)
        gap = '' if math.isnan(row['mip_gap']) else f"gap {100 * row['mip_gap']:.3f}%"
        print(f"  {tag:18s} {run:13s} {row['status']:10s} obj {row['obj']:12.2f} "
              f"nodes {row['nodes']:8d}  {row['time_s']:8.2f}s  {gap}", flush=True)
        solved.dispose()
    model.dispose()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--family', choices=['S', 'L'], required=True)
    ap.add_argument('--track', choices=list(TRACKS), help='only the formulations of one track')
    ap.add_argument('--forms', nargs='+', choices=list(FORMULATIONS))
    ap.add_argument('--runs', nargs='+', choices=list(RUNS), default=list(RUNS))
    ap.add_argument('--ratios', nargs='+', type=int, default=list(RATIOS))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    ap.add_argument('--time-limit', type=float, help='seconds per run (default: config.TIME_LIMIT)')
    ap.add_argument('--force', action='store_true', help='redo runs already in the results file')
    args = ap.parse_args()

    forms = args.forms or (TRACKS[args.track] if args.track else list(FORMULATIONS))
    time_limit = args.time_limit or TIME_LIMIT[args.family]
    os.makedirs(RUNS_DIR, exist_ok=True)
    print(f'family {args.family}, formulations {forms}, runs {args.runs}, '
          f'time limit {time_limit:g}s; results in {os.path.relpath(RESULTS)}')

    for ratio in args.ratios:
        for seed in args.seeds:
            for form in forms:
                path = results_file(args.family, form)
                keys = {(ratio, seed, run) for run in args.runs}
                if args.force:
                    drop_rows(path, keys)
                todo = [run for run in args.runs if (ratio, seed, run) not in done_runs(path)]
                if todo:
                    run_instance(args.family, form, ratio, seed, todo, time_limit, path)


if __name__ == '__main__':
    main()
