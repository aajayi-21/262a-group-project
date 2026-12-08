"""Part 2(e): add the valid inequality sum_i q_i y_i >= sum_j d_j to the
Lagrangian problem and rerun the subgradient method.

With the inequality the Lagrangian problem no longer separates by site, but
for a fixed y the x-part still does (the new row involves y only), so

    w(lambda) = sum_j lambda_j d_j + min { sum_i v_i(lambda) y_i :
                                           sum_i q_i y_i >= D, y in {0,1}^m },

with D = sum_j d_j and v_i(lambda) the value of opening site i:
    bounded=True   x_ij <= d_j kept (part c): greedy continuous knapsack
    bounded=False  x_ij <= d_j dropped (part d): v_i = f_i + q_i min(0, min_j cbar_ij)
Sites with v_i <= 0 are opened (they lower the cost and add capacity).  The
rest is a 0-1 knapsack (Definition 5.1.2) in z_i = 1 - y_i over the sites
with v_i > 0, solved exactly by dynamic programming over the integer
capacities: best[k] = cheapest set of v_i > 0 sites with capacity >= k.

    python work/part2e.py          # check the oracles, then families S and L
    python work/part2e.py S        # one family

For each instance it reports four Lagrangian bounds, all from the same
subgradient settings: lambda^0 = min_i c_ij, Polyak step with UB = z_ip,
mu_0 = 2 halved after PATIENCE = 100 stalled iterations, at most MAX_ITER =
20000 iterations.  (part2.py uses 25 / 3000, which suffices with the bounds;
without them the subgradients are all-or-nothing and the method stalls
short of LP(CFL) under those settings.)
    w_c        bounds kept,    no knapsack row   (part c, recomputed)
    w_d        bounds dropped, no knapsack row   (part d)
    w_c_knap   bounds kept,    knapsack row      (part e)
    w_d_knap   bounds dropped, knapsack row      (part e)
The LP bounds and z_ip are read from results/part2c_<family>.csv, so Gurobi
is not needed.  Output: results/part2e_<family>.csv.
"""
import csv
import os
import sys
import time

import numpy as np

PART2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Part 2/
sys.path[:0] = [PART2, os.path.join(PART2, '..', 'Part 1')]
from cfl_data import family                                   # noqa: E402
from lagrangian import arrays, lagrangian, subgradient        # noqa: E402

PATIENCE, MAX_ITER = 100, 20000


# ---------------------------------------------------------------- site values
def site_values(lam, c, f, q, d, bounded):
    """Value v_i of opening site i and the matching shipments x (m x n)."""
    cbar = c - lam[None, :]
    if bounded:                                            # greedy, as in lagrangian()
        order = np.argsort(cbar, axis=1)
        cs = np.take_along_axis(cbar, order, axis=1)
        ds = d[order]
        room = q[:, None] - (np.cumsum(ds, axis=1) - ds)
        xs = np.clip(room, 0.0, ds)
        xs[cs >= 0] = 0.0
        x = np.zeros_like(c)
        np.put_along_axis(x, order, xs, axis=1)
    else:                                                  # all of q_i to the best customer
        jstar = cbar.argmin(axis=1)
        x = np.zeros_like(c)
        rows = np.arange(len(q))
        x[rows, jstar] = np.where(cbar[rows, jstar] < 0, q, 0.0)
    v = f + (cbar * x).sum(axis=1)
    return v, x


# ------------------------------------------------------------- 0-1 knapsack
def min_cover(v, q, R):
    """min sum_i v_i y_i  s.t.  sum_i q_i y_i >= R,  y binary  (v > 0, q integer).
    Equivalent to the 0-1 knapsack max sum v_i z_i s.t. sum q_i z_i <= sum q_i - R.
    DP over k = 0..R: best[k] = min cost of capacity >= k.  Returns (value, y)."""
    m = len(v)
    y = np.zeros(m, bool)
    if R <= 0:
        return 0.0, y
    qi = q.astype(int)
    best = np.full(R + 1, np.inf)
    best[0] = 0.0
    take = np.zeros((m, R + 1), bool)
    k = np.arange(R + 1)
    for i in range(m):
        cand = best[np.maximum(k - qi[i], 0)] + v[i]
        take[i] = cand < best
        best = np.where(take[i], cand, best)
    if not np.isfinite(best[R]):
        raise ValueError('total capacity below total demand: instance infeasible')
    r = R
    for i in range(m - 1, -1, -1):                         # walk the choices back
        if take[i, r]:
            y[i] = True
            r = max(r - qi[i], 0)
            if r == 0:
                break
    return float(best[R]), y


def knapsack_oracle(bounded):
    """Lagrangian problem with the row sum_i q_i y_i >= D added.
    Returns oracle(lam, c, f, q, d) -> (w, g, x, y) for subgradient()."""
    def oracle(lam, c, f, q, d):
        v, xopen = site_values(lam, c, f, q, d, bounded)
        D = int(round(d.sum()))
        forced = v <= 0                                    # open regardless
        R = D - int(round(q[forced].sum()))
        rest = np.flatnonzero(~forced)
        val, ysub = min_cover(v[rest], q[rest], R)
        y = forced.copy()
        y[rest[ysub]] = True
        x = np.where(y[:, None], xopen, 0.0)
        w = lam @ d + v[forced].sum() + val
        g = d - x.sum(axis=0)
        return w, g, x, y
    return oracle


def plain_oracle(bounded):
    """Lagrangian problem without the knapsack row (parts c and d), in this
    file's sign convention (lagrangian() uses the opposite sign of lam)."""
    def oracle(lam, c, f, q, d):
        v, xopen = site_values(lam, c, f, q, d, bounded)
        y = v < 0
        x = np.where(y[:, None], xopen, 0.0)
        return lam @ d + v[y].sum(), d - x.sum(axis=0), x, y
    return oracle


# -------------------------------------------------------------------- checks
def check(trials=20, seed=0):
    """Check the oracles on family S (20 sites) against brute force over all
    2^20 choices of y, and the bounded plain oracle against lagrangian()."""
    rng = np.random.default_rng(seed)
    for ratio in (2, 4, 8):
        inst = family('S', ratio=ratio, seed=401)
        c, f, q, d = arrays(inst)
        m, D = len(q), d.sum()
        # all subsets: capacity and a (m, 2^m) mask built by doubling
        caps = np.zeros(1)
        for i in range(m):
            caps = np.concatenate([caps, caps + q[i]])
        for _ in range(trials):
            lam = c.min(axis=0) + rng.uniform(0, 60, size=len(d))
            for bounded in (True, False):
                v, _ = site_values(lam, c, f, q, d, bounded)
                cost = np.zeros(1)
                for i in range(m):
                    cost = np.concatenate([cost, cost + v[i]])
                brute = lam @ d + cost[caps >= D].min()
                w, g, x, y = knapsack_oracle(bounded)(lam, c, f, q, d)
                assert abs(w - brute) < 1e-6 * max(1, abs(brute)), (ratio, bounded, w, brute)
                assert q[y].sum() >= D
                wp = plain_oracle(bounded)(lam, c, f, q, d)[0]
                assert w >= wp - 1e-6
            # lagrangian() adds +lam_j (sum_i x_ij - d_j), this file -lam_j: same w at -lam
            assert abs(site_values(lam, c, f, q, d, True)[0]
                       .clip(max=0).sum() + lam @ d - lagrangian(-lam, c, f, q, d)[0]) < 1e-6
    print(f'knapsack oracles match brute force on {3 * trials} multipliers x 2 versions')


# ----------------------------------------------------------------------- run
def reference(fam):
    with open(os.path.join(PART2, 'results', f'part2c_{fam}.csv')) as fh:
        return {(int(r['seed']), int(r['ratio'])): r for r in csv.DictReader(fh)}


def run(fam):
    ref, rows = reference(fam), []
    versions = [('w_c', plain_oracle(True)), ('w_d', plain_oracle(False)),
                ('w_c_knap', knapsack_oracle(True)), ('w_d_knap', knapsack_oracle(False))]
    for (seed, ratio), r in ref.items():
        inst = family(fam, ratio=ratio, seed=seed)
        c, f, q, d = arrays(inst)
        z_ip = float(r['z_ip'])
        row = dict(family=fam, seed=seed, ratio=ratio, z_lp_cfl=float(r['z_lp_cfl']),
                   z_lp_cflp=float(r['z_lp_cflp']))
        for name, oracle in versions:
            t = time.time()
            w, _, _, iters = subgradient(c, f, q, d, c.min(axis=0), UB=z_ip, oracle=oracle,
                                         patience=PATIENCE, max_iter=MAX_ITER)
            row[name] = round(w, 2)
            row[f'{name}_iters'] = iters
            row[f'{name}_s'] = round(time.time() - t, 2)
        row.update(z_ip=z_ip, ip_optimal=r['ip_optimal'])
        for name, _ in versions:
            row[f'gap_{name}_pct'] = round(100 * (z_ip - row[name]) / z_ip, 2)
        rows.append(row)
        print(f"{fam} s{seed} r{ratio}: LP(CFL) {row['z_lp_cfl']}  w_d {row['w_d']}  "
              f"w_d_knap {row['w_d_knap']}  |  LP(CFL+) {row['z_lp_cflp']}  w_c {row['w_c']}  "
              f"w_c_knap {row['w_c_knap']}  |  z_IP {z_ip}", flush=True)
    return rows


if __name__ == '__main__':
    check()
    for fam in sys.argv[1:] or ['S', 'L']:
        rows = run(fam)
        with open(os.path.join(PART2, 'results', f'part2e_{fam}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
