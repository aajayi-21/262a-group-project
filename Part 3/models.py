"""From an instance to a Gurobi model, and from a Gurobi solution back to the
instance's terms.

The formulations are built in Pyomo with the Part 1 builders, written to an
LP file in instances/ (so the exact model Gurobi receives can be read), and
read back into gurobipy.  Part 3 talks to Gurobi directly because it needs
per-run parameters, log files, MIP starts and callbacks.

Variable names in the LP file follow Pyomo's labels:
    base track (CFL, CFL+)      y(i)            x(i_j)
    Track C (CFL-C, CFL-C+)     y(i_s), y(i_l)  x(i_j)
"""
import os
from typing import NamedTuple

import gurobipy as gp

from config import FEAS_TOL, FORMULATIONS, INSTANCES, track_of

# One quiet Gurobi environment for every model: no license banner and no log
# on the console.  Each run writes its own log file instead (runner.py).
ENV = gp.Env(params={'LogToConsole': 0})


# ---------------------------------------------------------------------------
# Modules: a uniform view of both tracks.  In the base track a site has one
# module ('s'); in Track C it has a small ('s') and a large ('l') module.
# ---------------------------------------------------------------------------
def modules(inst, form):
    """{(i, k): (fixed cost, capacity)} for every site i and module k."""
    mods = {(i, 's'): (inst['f'][i], inst['q'][i]) for i in inst['I']}
    if track_of(form) == 'C':
        mods.update({(i, 'l'): (inst['f2'][i], inst['q2'][i]) for i in inst['I']})
    return mods


def y_name(form, i, k):
    return f'y({i})' if track_of(form) == 'base' else f'y({i}_{k})'


def x_name(i, j):
    return f'x({i}_{j})'


# ---------------------------------------------------------------------------
# Building and reading models
# ---------------------------------------------------------------------------
def gurobi_model(inst, form, tag):
    """The integer program of formulation `form` for `inst`, as a gurobipy
    model.  It is written to instances/<tag>.lp first.  Use model.relax()
    for the LP relaxation."""
    build, strong = FORMULATIONS[form]
    os.makedirs(INSTANCES, exist_ok=True)
    path = os.path.join(INSTANCES, tag + '.lp')
    build(inst, strong=strong).write(path, io_options={'symbolic_solver_labels': True})
    model = gp.read(path, ENV)
    model.ModelName = tag
    return model


class Solution(NamedTuple):
    """A solution in the instance's terms.
    open: {i: k} for every open site i, with k the module ('s' or 'l')
    x:    {(i, j): amount shipped}, nonzero entries only"""
    open: dict
    x: dict


def read_solution(model, inst, form):
    """The incumbent of a solved (or interrupted) model as a Solution.
    y is rounded to 0 or 1; check_feasible measures how far it was from it."""
    is_open = {}
    for (i, k) in modules(inst, form):
        if model.getVarByName(y_name(form, i, k)).X > 0.5:
            is_open[i] = k
    x = {}
    for i in inst['I']:
        for j in inst['J']:
            v = model.getVarByName(x_name(i, j)).X
            if v > 1e-9:
                x[i, j] = v
    return Solution(is_open, x)


def max_y_rounding(model, inst, form):
    """Largest distance of a y variable from its rounded value."""
    ys = [model.getVarByName(y_name(form, i, k)).X for (i, k) in modules(inst, form)]
    return max(min(abs(v), abs(1 - v)) for v in ys)


def set_mip_start(model, inst, form, sol):
    """Give `sol` to Gurobi as a MIP start: every y and every x is set."""
    for (i, k) in modules(inst, form):
        model.getVarByName(y_name(form, i, k)).Start = 1.0 if sol.open.get(i) == k else 0.0
    for i in inst['I']:
        for j in inst['J']:
            model.getVarByName(x_name(i, j)).Start = sol.x.get((i, j), 0.0)


# ---------------------------------------------------------------------------
# An independent feasibility check, from the instance data only
# ---------------------------------------------------------------------------
def cost(inst, form, sol):
    """Objective value of `sol`: fixed costs of the open modules plus shipping."""
    mods = modules(inst, form)
    fixed = sum(mods[i, k][0] for i, k in sol.open.items())
    shipping = sum(inst['c'][i, j] * v for (i, j), v in sol.x.items())
    return fixed + shipping


def max_violation(inst, form, sol):
    """Largest violation of a constraint of the integer program by `sol`:
    demand rows, capacity rows (with the module that is open) and x >= 0.
    At most one module per site holds by construction of Solution."""
    mods = modules(inst, form)
    worst = 0.0
    for j in inst['J']:                                     # sum_i x_ij = d_j
        shipped = sum(sol.x.get((i, j), 0.0) for i in inst['I'])
        worst = max(worst, abs(shipped - inst['d'][j]))
    for i in inst['I']:                                     # sum_j x_ij <= capacity
        cap = mods[i, sol.open[i]][1] if i in sol.open else 0.0
        load = sum(sol.x.get((i, j), 0.0) for j in inst['J'])
        worst = max(worst, load - cap)
    worst = max([worst] + [-v for v in sol.x.values()])     # x >= 0
    return worst


def check_feasible(inst, form, sol):
    """True if `sol` violates no constraint by more than FEAS_TOL."""
    return max_violation(inst, form, sol) <= FEAS_TOL
