"""One Gurobi run of an integer program, and what Part 3 reads from it.

solve_mip() copies the model, applies GUROBI_SETTINGS plus the run's
parameters, solves it with a callback that watches the search, and returns
a flat dictionary (one row of a results file) and, if asked, the search
trace.  From the callback it takes

    first incumbent  time, node count and value of the first incumbent (3(d))
    trace            (time, nodes, incumbent, bound) over the search (3(d))

and from the log file

    root bound       BestBd on the last log line of the root node, i.e. the
                     last line with 0 nodes explored (Parts 3(b) and 3(e))
    root incumbent   Incumbent on that line (Part 3(b))
    cut classes      the 'Cutting planes:' block (Part 3(e))

The root values come from the log rather than the callback because with
several threads the callback's node count can still read 0 while the first
children of the root are being solved.

Note: even with Cuts=0 and Presolve=0 the root bound can lie above z_LP,
because Gurobi still tightens the root node after its first LP solve (for
example by reduced-cost fixing and bound propagation).  Both numbers are
reported.
"""
import math
import os
import re

import gurobipy as gp
from gurobipy import GRB

from config import GUROBI_SETTINGS, LOGS, THREADS

STATUS = {GRB.OPTIMAL: 'optimal', GRB.TIME_LIMIT: 'time_limit',
          GRB.INFEASIBLE: 'infeasible', GRB.INTERRUPTED: 'interrupted'}


def _value(x):
    """Gurobi reports a missing incumbent or bound as +-1e100: make it NaN."""
    return math.nan if abs(x) >= GRB.INFINITY else x


class SearchMonitor:
    """Gurobi callback that records the root node and the search progress.

    Gurobi calls it at many points of the solve (`where`).  It reads, never
    changes, the search, so the tree is the same with or without it.
      MIP      periodically during branch and bound: node count, bounds
      MIPSOL   whenever a new incumbent is found
    """

    def __init__(self, record_trace=False):
        self.record_trace = record_trace
        self.first_incumbent = None          # (time, nodes, value)
        self.trace = []                      # (time, nodes, incumbent, bound)

    def __call__(self, model, where):
        if where == GRB.Callback.MIP and self.record_trace:
            self._record(model.cbGet(GRB.Callback.RUNTIME),
                         model.cbGet(GRB.Callback.MIP_NODCNT),
                         model.cbGet(GRB.Callback.MIP_OBJBST),
                         model.cbGet(GRB.Callback.MIP_OBJBND))
        elif where == GRB.Callback.MIPSOL:
            t = model.cbGet(GRB.Callback.RUNTIME)
            nodes = model.cbGet(GRB.Callback.MIPSOL_NODCNT)
            value = model.cbGet(GRB.Callback.MIPSOL_OBJ)
            if self.first_incumbent is None:
                self.first_incumbent = (t, nodes, value)
            if self.record_trace:
                self._record(t, nodes, min(value, model.cbGet(GRB.Callback.MIPSOL_OBJBST)),
                             model.cbGet(GRB.Callback.MIPSOL_OBJBND))

    def _record(self, t, nodes, incumbent, bound):
        point = (round(t, 4), int(nodes), _value(incumbent), _value(bound))
        if not self.trace or point[1:] != self.trace[-1][1:]:     # skip repeats
            self.trace.append(point)


def _number(token):
    """A log column as a number; '-' (no incumbent yet) becomes NaN."""
    try:
        return float(token.rstrip('%'))
    except ValueError:
        return math.nan


def root_node(log_path):
    """(bound, incumbent) on the last branch-and-bound log line of the root
    node.  Lines of the node log look like
        Expl Unexpl |  Obj  Depth IntInf | Incumbent    BestBd   Gap | It/Node Time
             0     0 37509.6579    0   12          - 37509.6579      -     -    0s
        H    0     0                    54586.4800 37509.6579  31.3%     -    0s
    so, counted from the right, BestBd is the 4th column and Incumbent the 5th.
    Returns (nan, nan) if the log has no node lines."""
    bound = incumbent = math.nan
    in_node_log = False
    with open(log_path) as fh:
        for line in fh:
            if 'Expl Unexpl' in line:
                in_node_log = True
                continue
            tokens = line.lstrip('H*').split()
            if in_node_log and len(tokens) >= 6 and tokens[0] == '0' and tokens[1].isdigit():
                bound, incumbent = _number(tokens[-4]), _number(tokens[-5])
    return bound, incumbent


def cut_classes(log_path):
    """Cut classes and counts from the 'Cutting planes:' block at the end of
    a Gurobi log, e.g. {'Implied bound': 412, 'Flow cover': 37}."""
    cuts, inside = {}, False
    with open(log_path) as fh:
        for line in fh:
            if line.startswith('Cutting planes:'):
                cuts, inside = {}, True          # keep the last block only
            elif inside:
                m = re.match(r'^\s+(.+?):\s+(\d+)\s*$', line)
                if m:
                    cuts[m.group(1)] = int(m.group(2))
                else:
                    inside = False
    return cuts


def solve_mip(model, params, time_limit, log_name, start=None, record_trace=False):
    """Solve a copy of `model` under GUROBI_SETTINGS + THREADS + `params`.

    start, if given, is a function that sets a MIP start on the copy.
    The log goes to logs/<log_name>.log.  Returns (row, trace, solved copy)."""
    m = model.copy()
    os.makedirs(LOGS, exist_ok=True)
    log_path = os.path.join(LOGS, log_name + '.log')
    if os.path.exists(log_path):
        os.remove(log_path)                       # Gurobi appends otherwise
    m.Params.LogFile = log_path
    for name, value in {**GUROBI_SETTINGS, 'Threads': THREADS,
                        'TimeLimit': time_limit, **params}.items():
        m.setParam(name, value)
    if start is not None:
        start(m)

    monitor = SearchMonitor(record_trace)
    m.optimize(monitor)

    nodes = int(m.NodeCount)
    root_bound, root_incumbent = root_node(log_path)
    if nodes == 0:                                 # the search ended at the root
        root_bound = m.ObjBound if math.isnan(root_bound) else max(root_bound, m.ObjBound)
        if m.SolCount:
            root_incumbent = m.ObjVal
    first = monitor.first_incumbent or (math.nan, math.nan, math.nan)
    row = dict(
        status=STATUS.get(m.Status, str(m.Status)),
        obj=_value(m.ObjVal) if m.SolCount else math.nan,
        bound=_value(m.ObjBound),
        mip_gap=m.MIPGap if m.SolCount else math.nan,
        nodes=nodes,
        simplex_iters=int(m.IterCount),
        time_s=round(m.Runtime, 3),
        work=round(m.Work, 3),
        root_bound=root_bound,
        root_incumbent=root_incumbent,
        first_inc_time_s=round(first[0], 3),
        first_inc_nodes=first[1] if math.isnan(first[1]) else int(first[1]),
        first_inc_value=first[2],
        cuts=';'.join(f'{k}:{v}' for k, v in cut_classes(log_path).items()),
        threads=THREADS,
        gurobi=gp.gurobi.version(),
    )
    row['gurobi'] = '.'.join(map(str, row['gurobi']))
    return row, monitor.trace, m


def solve_lp(model, time_limit=3600):
    """Solve the LP relaxation of `model` under GUROBI_SETTINGS + THREADS.
    Returns the relaxed model, solved."""
    lp = model.relax()
    for name, value in {**GUROBI_SETTINGS, 'Threads': THREADS, 'TimeLimit': time_limit}.items():
        lp.setParam(name, value)
    lp.optimize()
    if lp.Status != GRB.OPTIMAL:
        raise RuntimeError(f'LP relaxation of {model.ModelName}: status {lp.Status}')
    return lp
