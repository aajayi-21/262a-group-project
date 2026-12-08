"""Part 2(d): the Lagrangian bound with and without x_ij <= d_j, and a warm start
at the LP duals of (CFL+).

    python work/part2d.py          # family S
    python work/part2d.py L        # family L
    python work/part2d.py S L      # both

Needs results/part2c_<family>.csv from part2c.py, for UB = z_ip (the IPs are
not solved again).  For each instance the script
  1. runs the subgradient method of (c) from lambda^0_j = -min_i c_ij with the
     bounds x_ij <= d_j dropped (w_nobounds; the run with the bounds is (c));
  2. solves the LP relaxation of (CFL+), reads the duals pi of the demand rows,
     and starts the method at lambda = -pi (the sign convention of
     lagrangian.py), with and without the bounds
     (w0_* = w(lambda^0), w_* = best bound found, iters_* = iterations).
It writes results/part2d_<family>.csv.

Settings as in (c) (mu_0 = 2, Polyak step with UB = z_ip, stop at mu < 1e-4 or
g = 0), except that mu is halved after PATIENCE = 200 iterations without
improvement instead of 25, with at most 20000 iterations.  Without the bounds
the maximum of w is z_LP(CFL), far below UB, so the Polyak steps overshoot;
with patience 25 the method stalled up to 10% below z_LP(CFL) on family S.
"""
import csv
import os
import sys

PART2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Part 2/
sys.path[:0] = [PART2, os.path.join(PART2, '..', 'Part 1')]
import numpy as np                                            # noqa: E402
from cfl_data import family                                   # noqa: E402
from cfl_model import build_cfl, solve                        # noqa: E402
from lagrangian import arrays, lagrangian, subgradient        # noqa: E402

PATIENCE = 200
MAX_ITER = 20000


def run(fam):
    with open(os.path.join(PART2, 'results', f'part2c_{fam}.csv')) as fh:
        z_ips = {(int(r['seed']), int(r['ratio'])): float(r['z_ip']) for r in csv.DictReader(fh)}
    rows = []
    for (seed, ratio), z_ip in z_ips.items():
        inst = family(fam, ratio=ratio, seed=seed)
        c, f, q, d = arrays(inst)
        z_cfl = solve(build_cfl(inst, relax=True))[0]
        lp = build_cfl(inst, relax=True, strong=True)
        z_cflp = solve(lp)[0]
        lam_lp = -np.array([lp.dual[lp.demand[j]] for j in inst['J']])

        cold = -c.min(axis=0)
        runs = {}
        for name, lam0, bounds in (('nobounds', cold, False), ('warm', lam_lp, True),
                                   ('warm_nb', lam_lp, False)):
            runs[name] = subgradient(c, f, q, d, lam0, UB=z_ip, bounds=bounds,
                                     patience=PATIENCE, max_iter=MAX_ITER)

        hw = runs['warm'][2]
        rows.append(dict(
            family=fam, seed=seed, ratio=ratio,
            z_lp_cfl=round(z_cfl, 2), z_lp_cflp=round(z_cflp, 2), z_ip=z_ip,
            w_nobounds=round(runs['nobounds'][0], 2), iters_nobounds=runs['nobounds'][3],
            nobounds_vs_cfl_pct=round(100 * (z_cfl - runs['nobounds'][0]) / z_cfl, 3),
            w0_warm=round(lagrangian(lam_lp, c, f, q, d)[0], 2),
            w_warm=round(runs['warm'][0], 2), min_w_warm=round(min(hw), 2),
            iters_warm=runs['warm'][3],
            w0_warm_nb=round(lagrangian(lam_lp, c, f, q, d, bounds=False)[0], 2),
            w_warm_nb=round(runs['warm_nb'][0], 2), iters_warm_nb=runs['warm_nb'][3]))
        r = rows[-1]
        print(f"{fam} s{seed} r{ratio}: LP(CFL) {r['z_lp_cfl']}  w no bounds {r['w_nobounds']}  |  "
              f"LP(CFL+) {r['z_lp_cflp']}  |  warm: w0 {r['w0_warm']} "
              f"-> {r['w_warm']} ({r['iters_warm']} it), no bounds w0 {r['w0_warm_nb']} "
              f"-> {r['w_warm_nb']}", flush=True)
    return rows


if __name__ == '__main__':
    for fam in sys.argv[1:] or ['S']:
        rows = run(fam)
        with open(os.path.join(PART2, 'results', f'part2d_{fam}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
