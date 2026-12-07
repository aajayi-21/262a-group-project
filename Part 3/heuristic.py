"""Our own primal heuristic for the MIP start of Part 3(c).

For a fixed set of open modules, the best shipments come from a
transportation LP; the heuristic only has to choose what to open.

1. Greedy cover.  Rank every module (i, k) by an estimated cost per unit of
   capacity,
       score(i, k) = f_ik / q_ik + (sum_j d_j c_ij) / (sum_j d_j),
   i.e. its fixed cost spread over its capacity plus the demand-weighted
   average shipping cost from site i.  Open modules in that order, at most
   one per site, until the open capacity covers the total demand.
   In Track C this is done twice, once with small modules only and once
   with both sizes, and steps 2 runs from each cover; the better result is
   kept.  Neither start is best on its own: with tight capacity (ratio 2)
   the optimum uses large modules, with plentiful capacity small ones, and
   no single move below changes several modules at once.
2. Local search.  Repeatedly try, in this order, and accept the first move
   that lowers the total cost (fixed costs + transportation LP):
       close an open site            (least loaded first)
       switch the module of a site   (Track C only)
       open a closed site            (best score first)
       swap: close an open site and open a closed one
   Stop when no move improves, or after MAX_EVALUATIONS transportation LPs.

The limit is a count of LPs, not seconds, so the heuristic returns the same
solution on every machine.  It uses the instance data only (no LP relaxation
of either formulation), so (CFL) and (CFL+) receive the same MIP start, and
so do CFL-C and CFL-C+.

    python heuristic.py      # heuristic value against z_IP on family S
"""
import math
import time

import gurobipy as gp
from gurobipy import GRB

from config import GUROBI_SETTINGS, THREADS, track_of
from models import ENV, Solution, modules

MAX_EVALUATIONS = 1000


class TransportLP:
    """min sum_ij c_ij x_ij  s.t.  sum_i x_ij = d_j,  sum_j x_ij <= cap_i,  x >= 0,
    where cap_i is the capacity of the module open at site i (0 if closed).
    Only the right-hand sides change between evaluations, so Gurobi reuses
    the previous basis (dual simplex warm start)."""

    def __init__(self, inst):
        self.inst = inst
        self.m = gp.Model('transport', env=ENV)
        for name, value in {**GUROBI_SETTINGS, 'Threads': THREADS, 'OutputFlag': 0}.items():
            self.m.setParam(name, value)
        I, J = inst['I'], inst['J']
        self.x = self.m.addVars(I, J, obj={(i, j): inst['c'][i, j] for i in I for j in J})
        self.m.addConstrs((self.x.sum('*', j) == inst['d'][j] for j in J))
        self.cap = self.m.addConstrs((self.x.sum(i, '*') <= 0 for i in I))
        self.evaluations = 0

    def solve(self, is_open, mods):
        """Total cost (fixed + shipping) of opening `is_open` = {i: k}, and
        the shipments; infinite cost if the open capacity is too small."""
        self.evaluations += 1
        for i in self.inst['I']:
            self.cap[i].RHS = mods[i, is_open[i]][1] if i in is_open else 0.0
        self.m.optimize()
        if self.m.Status != GRB.OPTIMAL:
            return math.inf, {}
        fixed = sum(mods[i, k][0] for i, k in is_open.items())
        x = {key: v for key, v in self.m.getAttr('X', self.x).items() if v > 1e-9}
        return fixed + self.m.ObjVal, x


def scores(inst, mods):
    """Estimated cost per unit of capacity of every module (step 1)."""
    total = sum(inst['d'])
    avg_ship = {i: sum(inst['d'][j] * inst['c'][i, j] for j in inst['J']) / total
                for i in inst['I']}
    return {(i, k): f / q + avg_ship[i] for (i, k), (f, q) in mods.items()}


def greedy_cover(inst, mods, score, sizes):
    """Step 1: open the best-scored modules with a size in `sizes`, at most
    one per site, until the open capacity covers the total demand."""
    is_open, capacity = {}, 0
    for (i, k) in sorted(mods, key=lambda ik: (score[ik], ik)):
        if capacity >= sum(inst['d']):
            break
        if k in sizes and i not in is_open:
            is_open[i] = k
            capacity += mods[i, k][1]
    return is_open


def neighbours(inst, mods, score, is_open, x):
    """Step 2: the candidate moves from `is_open`, in the order they are tried."""
    load = {i: sum(v for (s, _), v in x.items() if s == i) for i in is_open}
    for i in sorted(is_open, key=lambda i: (load[i], i)):            # close
        yield {s: k for s, k in is_open.items() if s != i}
    for i in sorted(is_open):                                        # switch module
        for k in ('s', 'l'):
            if k != is_open[i] and (i, k) in mods:
                yield {**is_open, i: k}
    closed = sorted(((i, k) for (i, k) in mods if i not in is_open),
                    key=lambda ik: (score[ik], ik))
    for (i, k) in closed:                                            # open
        yield {**is_open, i: k}
    for out in sorted(is_open, key=lambda i: (load[i], i)):          # swap
        rest = {s: k for s, k in is_open.items() if s != out}
        for (i, k) in closed:
            yield {**rest, i: k}


def local_search(inst, mods, score, lp, is_open, max_evaluations):
    """Step 2 from the cover `is_open`.  Returns (open modules, x, cost)."""
    best, x = lp.solve(is_open, mods)
    improved = True
    while improved and lp.evaluations < max_evaluations:
        improved = False
        for candidate in neighbours(inst, mods, score, is_open, x):
            if sum(mods[i, k][1] for i, k in candidate.items()) < sum(inst['d']):
                continue                                  # cannot cover demand
            if lp.evaluations >= max_evaluations:
                break
            value, cand_x = lp.solve(candidate, mods)
            if value < best - 1e-6:
                is_open, x, best, improved = candidate, cand_x, value, True
                break                                     # first improvement
    return is_open, x, best


def heuristic(inst, form, max_evaluations=MAX_EVALUATIONS):
    """Run the heuristic.  Returns (Solution, cost, info) where info has the
    cost of the best greedy cover, the number of LPs solved and the time."""
    t0 = time.time()
    mods = modules(inst, form)
    score = scores(inst, mods)
    lp = TransportLP(inst)
    starts = [('s',)] if track_of(form) == 'base' else [('s',), ('s', 'l')]

    best = (None, None, math.inf)
    greedy_cost = math.inf
    for n, sizes in enumerate(starts, start=1):
        cover = greedy_cover(inst, mods, score, sizes)
        greedy_cost = min(greedy_cost, lp.solve(cover, mods)[0])
        budget = max_evaluations * n // len(starts)          # LPs shared fairly
        result = local_search(inst, mods, score, lp, cover, budget)
        if result[2] < best[2]:
            best = result

    is_open, x, value = best
    info = dict(greedy_cost=greedy_cost, evaluations=lp.evaluations,
                seconds=time.time() - t0)
    return Solution(is_open, x), value, info


if __name__ == '__main__':
    import csv
    import os
    from config import PART1, RATIOS, SEEDS, instance
    # Part 1's IP values, to see how good the heuristic is on family S.
    z_ip = {}
    for fname in ('part1_cfl.csv', 'part1_cfl_c.csv'):
        with open(os.path.join(PART1, 'results', fname)) as fh:
            for r in csv.DictReader(fh):
                z_ip[r['form'], int(r['ratio']), int(r['seed'])] = float(r['z_ip'])
    print(f"{'form':7s} {'ratio':>5s} {'seed':>5s} {'greedy':>10s} {'heuristic':>10s} "
          f"{'z_IP':>10s} {'gap %':>6s} {'LPs':>4s} {'s':>5s}")
    for form in ('CFL', 'CFL-C'):
        for ratio in RATIOS:
            for seed in SEEDS:
                inst = instance('S', ratio, seed)
                sol, value, info = heuristic(inst, form)
                z = z_ip[form, ratio, seed]
                print(f"{form:7s} {ratio:5d} {seed:5d} {info['greedy_cost']:10.2f} {value:10.2f} "
                      f"{z:10.2f} {100 * (value - z) / z:6.2f} {info['evaluations']:4d} "
                      f"{info['seconds']:5.2f}")
