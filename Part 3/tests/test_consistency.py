"""Consistency checks of the Part 3 results (handout, rule 2).

    cd "Part 3" && python -m pytest tests -v

The tests read the saved results only; they run no optimization.  A test
whose results do not exist yet is skipped.  A failing test is reported and
explained in the report, not removed.

Tolerances: REL_TOL = 1e-4 is Gurobi's default MIPGap, so two runs that both
report 'optimal' may differ by up to that relative amount.
"""
import csv
import glob
import math
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from config import PART1, PART2, REL_TOL, RESULTS, RUNS_DIR, track_of  # noqa: E402

INSTANCE = ['family', 'track', 'ratio', 'seed']


def close_or_below(a, b, scale):
    """a <= b up to the relative tolerance."""
    return a <= b + REL_TOL * abs(scale)


@pytest.fixture(scope='module')
def runs():
    files = glob.glob(os.path.join(RUNS_DIR, '*.csv'))
    if not files:
        pytest.skip('no results/runs/*.csv')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df['track'] = df['form'].map(track_of)
    return df


@pytest.fixture(scope='module')
def lp():
    path = os.path.join(RESULTS, 'part3a_lp.csv')
    if not os.path.exists(path):
        pytest.skip('no results/part3a_lp.csv')
    df = pd.read_csv(path)
    df['track'] = df['form'].map(track_of)
    return df


@pytest.fixture(scope='module')
def best(runs):
    """Per instance and track: best incumbent and best proved bound over all runs."""
    return runs.groupby(INSTANCE).agg(z_ip=('obj', 'min'), bound=('bound', 'max')).reset_index()


# ---------------------------------------------------------------------------
# Solutions
# ---------------------------------------------------------------------------
def test_every_solution_is_feasible(runs):
    """Every incumbent satisfies the constraints, checked from the instance data."""
    with_solution = runs[runs['obj'].notna()]
    bad = with_solution[with_solution['feasible'] != True]          # noqa: E712
    assert bad.empty, bad[['family', 'form', 'ratio', 'seed', 'run', 'max_violation']]


def test_reported_objective_matches_recomputed_cost(runs):
    """Gurobi's objective equals the cost recomputed from the solution."""
    r = runs[runs['obj'].notna()]
    diff = (r['obj'] - r['obj_recomputed']).abs() / r['obj'].abs()
    assert (diff <= 1e-6).all(), r.loc[diff > 1e-6, ['family', 'form', 'ratio', 'seed', 'run']]


def test_y_is_integral(runs):
    """The incumbents' y are within Gurobi's integrality tolerance of 0 or 1."""
    r = runs[runs['obj'].notna()]
    assert (r['y_rounding'] <= 1e-5).all()


# ---------------------------------------------------------------------------
# Optimal values
# ---------------------------------------------------------------------------
def test_all_settings_return_the_same_optimum(runs):
    """Within an instance and track, every run proved optimal reports the same
    z* (both formulations and all nine settings)."""
    opt = runs[runs['status'] == 'optimal']
    for key, g in opt.groupby(INSTANCE):
        spread = (g['obj'].max() - g['obj'].min()) / g['obj'].min()
        assert spread <= REL_TOL, (key, g[['form', 'run', 'obj']])


def test_no_bound_above_any_incumbent(runs):
    """Every lower bound proved by any run is at most every feasible value
    found by any run of the same instance and track (also for runs that hit
    the time limit)."""
    for key, g in runs.groupby(INSTANCE):
        assert close_or_below(g['bound'].max(), g['obj'].min(), g['obj'].min()), key


def test_track_c_never_worse_than_base(best):
    """A (CFL) solution is a CFL-C solution with small modules only, so
    z*(CFL-C) <= z*(CFL)."""
    w = best.pivot_table(index=['family', 'ratio', 'seed'], columns='track', values='z_ip')
    if not {'base', 'C'} <= set(w.columns) or w.dropna().empty:
        pytest.skip('need both tracks')
    w = w.dropna()
    assert all(close_or_below(c, b, b) for c, b in zip(w['C'], w['base']))


def test_family_s_optimum_matches_part1(runs):
    """Part 3 and Part 1 find the same z* on family S."""
    part1 = {}
    for name in ('part1_cfl.csv', 'part1_cfl_c.csv'):
        with open(os.path.join(PART1, 'results', name)) as fh:
            for r in csv.DictReader(fh):
                part1[r['form'], int(r['ratio']), int(r['seed'])] = float(r['z_ip'])
    opt = runs[(runs['family'] == 'S') & (runs['status'] == 'optimal')]
    if opt.empty:
        pytest.skip('no optimal family S runs')
    for _, r in opt.iterrows():
        z1 = part1[r['form'], r['ratio'], r['seed']]
        assert abs(r['obj'] - z1) <= REL_TOL * z1, (r['form'], r['ratio'], r['seed'], r['run'])


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------
def test_lp_bound_below_ip(lp, best):
    """z_LP <= z_IP for every formulation (z_IP: best value found)."""
    t = lp.merge(best, on=INSTANCE)
    assert all(close_or_below(a, b, b) for a, b in zip(t['z_lp'], t['z_ip']))


def test_strong_lp_at_least_weak_lp(lp):
    """z_LP(CFL+) >= z_LP(CFL) and z_LP(CFL-C+) >= z_LP(CFL-C)."""
    w = lp.pivot_table(index=['family', 'ratio', 'seed'], columns='form', values='z_lp')
    for weak, strong in (('CFL', 'CFL+'), ('CFL-C', 'CFL-C+')):
        if {weak, strong} <= set(w.columns):
            assert (w[strong] >= w[weak] - 1e-6 * w[weak].abs()).all()


def test_lp_matches_part1(lp):
    """Part 3 and Part 1 compute the same LP bounds on family S."""
    part1 = {}
    for name in ('part1_cfl.csv', 'part1_cfl_c.csv'):
        with open(os.path.join(PART1, 'results', name)) as fh:
            for r in csv.DictReader(fh):
                part1[r['form'], int(r['ratio']), int(r['seed'])] = float(r['z_lp'])
    s = lp[lp['family'] == 'S']
    for _, r in s.iterrows():
        assert abs(r['z_lp'] - part1[r['form'], r['ratio'], r['seed']]) <= 0.01


def test_root_bound_between_lp_and_ip(runs, lp, best):
    """z_LP <= z_root <= z_IP.  The root bound can exceed z_LP even with
    Cuts=0 (Gurobi's root tightening; see runner.py), never z_IP."""
    t = runs.merge(lp[['family', 'form', 'ratio', 'seed', 'z_lp']],
                   on=['family', 'form', 'ratio', 'seed'])
    t = t.merge(best[INSTANCE + ['z_ip']], on=INSTANCE)
    t = t[t['root_bound'].notna()]
    assert (t['root_bound'] >= t['z_lp'] - 1e-6 * t['z_lp'].abs()).all()
    assert all(close_or_below(a, b, b) for a, b in zip(t['root_bound'], t['z_ip']))


# Every Lagrangian value Part 2 reports for (CFL), with the LP whose value is
# the Lagrangian dual's maximum.  Relaxing the demand rows leaves one problem
# per site whose convex hull is its LP relaxation (Part 1), so the maximum is
# z_LP(CFL+) with x_ij <= d_j kept and z_LP(CFL) with it dropped.  The
# aggregate capacity row of 2(e) couples the sites, so those bounds may
# exceed both LPs and have no LP ceiling (None).
PART2_BOUNDS = [
    ('part2c', 'w_star',     'z_lp_cflp'),   # (c) bounds kept, cold start
    ('part2d', 'w_nobounds', 'z_lp_cfl'),    # (d) bounds dropped, cold start
    ('part2d', 'w0_warm',    'z_lp_cflp'),   # (d) w at the CFL+ LP duals
    ('part2d', 'w_warm',     'z_lp_cflp'),   # (d) best w from the warm start
    ('part2d', 'min_w_warm', 'z_lp_cflp'),   # (d) worst w along that run
    ('part2d', 'w0_warm_nb', 'z_lp_cfl'),    # (d) CFL+ duals, bounds dropped
    ('part2d', 'w_warm_nb',  'z_lp_cfl'),    # (d) warm start, bounds dropped
    ('part2e', 'w_c',        'z_lp_cflp'),   # (e) bounds kept, no row
    ('part2e', 'w_d',        'z_lp_cfl'),    # (e) bounds dropped, no row
    ('part2e', 'w_c_knap',   None),          # (e) bounds kept, capacity row
    ('part2e', 'w_d_knap',   None),          # (e) bounds dropped, capacity row
]
BOUND_IDS = [f'{stage}-{col}' for stage, col, _ in PART2_BOUNDS]


def part2_results(stage):
    """results/<stage>_S.csv and _L.csv of Part 2, stacked."""
    files = [os.path.join(PART2, 'results', f'{stage}_{fam}.csv') for fam in ('S', 'L')]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        pytest.skip(f'no Part 2 results/{stage}_*.csv')
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


@pytest.mark.parametrize('stage,col,lp_col', PART2_BOUNDS, ids=BOUND_IDS)
def test_lagrangian_bound_below_ip(stage, col, lp_col, best):
    """Part 2: every reported w <= z_IP of (CFL), against both the IP value
    Part 2 solved for itself and the best value any Part 3 run found."""
    t = part2_results(stage)
    bad = t[[not close_or_below(w, z, z) for w, z in zip(t[col], t['z_ip'])]]
    assert bad.empty, bad[['family', 'ratio', 'seed', col, 'z_ip']]

    b = best[best['track'] == 'base'][['family', 'ratio', 'seed', 'z_ip']]
    t = t.merge(b.rename(columns={'z_ip': 'z_ip_part3'}), on=['family', 'ratio', 'seed'])
    assert not t.empty, 'no Part 3 runs match the Part 2 instances'
    bad = t[[not close_or_below(w, z, z) for w, z in zip(t[col], t['z_ip_part3'])]]
    assert bad.empty, bad[['family', 'ratio', 'seed', col, 'z_ip_part3']]


def test_part2_ip_matches_part3(best):
    """Part 2 solved (CFL) once per instance under a time limit.  Where it
    proved optimality its z_IP equals Part 3's; where it did not, its
    incumbent is no better than the best value found in Part 3."""
    t = part2_results('part2c').merge(
        best[best['track'] == 'base'][['family', 'ratio', 'seed', 'z_ip']],
        on=['family', 'ratio', 'seed'], suffixes=('', '_part3'))
    assert not t.empty
    opt = t[t['ip_optimal'] == True]                                 # noqa: E712
    bad = opt[(opt['z_ip'] - opt['z_ip_part3']).abs() > REL_TOL * opt['z_ip_part3']]
    assert bad.empty, bad[['family', 'ratio', 'seed', 'z_ip', 'z_ip_part3']]
    rest = t[t['ip_optimal'] != True]                                # noqa: E712
    assert all(close_or_below(p3, p2, p3) for p2, p3 in zip(rest['z_ip'], rest['z_ip_part3']))


@pytest.mark.parametrize('stage,col,lp_col',
                         [b for b in PART2_BOUNDS if b[2]],
                         ids=[i for i, b in zip(BOUND_IDS, PART2_BOUNDS) if b[2]])
def test_lagrangian_bound_below_its_lp(stage, col, lp_col):
    """Part 2: w <= z_LP(CFL+) with x_ij <= d_j kept, w <= z_LP(CFL) without.
    The CSVs round to cents, hence the 0.01 slack."""
    t = part2_results(stage)
    bad = t[t[col] > t[lp_col] + 0.01 + 1e-6 * t[lp_col].abs()]
    assert bad.empty, bad[['family', 'ratio', 'seed', col, lp_col]]


def test_heuristic_value_is_an_upper_bound(runs, best):
    """The MIP start of heuristic.py costs at least z_IP."""
    h = runs[runs['heur_value'].notna()].merge(best[INSTANCE + ['z_ip']], on=INSTANCE)
    if h.empty:
        pytest.skip('no MIP start runs')
    assert (h['heur_value'] >= h['z_ip'] * (1 - REL_TOL)).all()


# ---------------------------------------------------------------------------
# Part 3(f)
# ---------------------------------------------------------------------------
def test_scaling_runs_feasible_and_consistent():
    path = os.path.join(RESULTS, 'part3f_scaling.csv')
    if not os.path.exists(path):
        pytest.skip('no results/part3f_scaling.csv')
    df = pd.read_csv(path)
    assert (df.loc[df['obj'].notna(), 'feasible'] == True).all()   # noqa: E712
    df['track'] = df['form'].map(track_of)
    for key, g in df.groupby(['track', 'sites', 'ratio', 'seed']):
        assert close_or_below(g['bound'].max(), g['obj'].min(), g['obj'].min()), key
        opt = g[g['status'] == 'optimal']['obj']
        if len(opt) > 1:
            assert (opt.max() - opt.min()) / opt.min() <= REL_TOL, key
    assert not math.isnan(df['nodes'].sum())
