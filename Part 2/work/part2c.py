"""Part 2(c): the subgradient method on the Lagrangian dual of (CFL).

    python work/part2c.py          # family S
    python work/part2c.py L        # family L
    python work/part2c.py S L      # both

For each instance (seeds 401, 402, 403; ratios 2, 4, 8) the script computes
    z_lp_cfl, z_lp_cflp   LP bounds of (CFL) and (CFL+)
    z_ip                  IP value (best solution found within IP_TIME_LIMIT;
                          ip_optimal says whether Gurobi proved it optimal,
                          ip_bound is Gurobi's lower bound)
    w_star                best Lagrangian bound of the subgradient method
and writes results/part2c_<family>.csv.

Subgradient settings: lambda^0_j = -min_i c_ij; Polyak step
t_k = mu_k (UB - w_k) / ||g_k||^2 with UB = z_ip; mu_0 = 2, halved after 25
iterations without improvement; stop at mu < 1e-4, g = 0 or 3000 iterations.
"""
import csv
import math
import os
import sys
import time

PART2 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # Part 2/
sys.path[:0] = [PART2, os.path.join(PART2, '..', 'Part 1')]
import pyomo.environ as pyo                                   # noqa: E402
from cfl_data import family                                   # noqa: E402
from cfl_model import GUROBI_SETTINGS, build_cfl, solve       # noqa: E402
from lagrangian import arrays, subgradient                    # noqa: E402

SEEDS = (401, 402, 403)
RATIOS = (2, 4, 8)
IP_TIME_LIMIT = 600          # seconds per IP


def solve_ip(M, time_limit):
    """Solve the IP under GUROBI_SETTINGS with a time limit.  Returns the best
    solution value, Gurobi's lower bound, whether it is proven optimal, the
    node count and the time."""
    opt = pyo.SolverFactory('gurobi_direct')
    t = time.time()
    opt.solve(M, load_solutions=False,
              options={'OutputFlag': 0, **GUROBI_SETTINGS, 'TimeLimit': time_limit})
    gm = opt._solver_model
    value = gm.ObjVal if gm.SolCount > 0 else math.nan
    return value, gm.ObjBound, gm.Status == 2, int(gm.NodeCount), time.time() - t


def run(fam):
    rows = []
    for seed in SEEDS:
        for ratio in RATIOS:
            inst = family(fam, ratio=ratio, seed=seed)
            z_cfl = solve(build_cfl(inst, relax=True))[0]
            z_cflp = solve(build_cfl(inst, relax=True, strong=True))[0]
            z_ip, ip_bound, ip_opt, nodes, t_ip = solve_ip(build_cfl(inst), IP_TIME_LIMIT)

            c, f, q, d = arrays(inst)
            t = time.time()
            w_star, _, _, iters = subgradient(c, f, q, d, -c.min(axis=0), UB=z_ip)
            t_sg = time.time() - t

            rows.append(dict(
                family=fam, seed=seed, ratio=ratio,
                z_lp_cfl=round(z_cfl, 2), z_lp_cflp=round(z_cflp, 2), w_star=round(w_star, 2),
                z_ip=round(z_ip, 2), ip_optimal=ip_opt, ip_bound=round(ip_bound, 2),
                gap_w_pct=round(100 * (z_ip - w_star) / z_ip, 2),
                w_vs_cflp_pct=round(100 * (z_cflp - w_star) / z_cflp, 3),
                iterations=iters, time_sg_s=round(t_sg, 2), time_ip_s=round(t_ip, 1)))
            r = rows[-1]
            print(f"{fam} s{seed} r{ratio}: LP(CFL) {r['z_lp_cfl']}  LP(CFL+) {r['z_lp_cflp']}  "
                  f"w* {r['w_star']}  z_IP {r['z_ip']}{'' if ip_opt else ' (time limit)'}  "
                  f"iters {iters}", flush=True)
    return rows


if __name__ == '__main__':
    os.makedirs(os.path.join(PART2, 'results'), exist_ok=True)
    for fam in sys.argv[1:] or ['S']:
        rows = run(fam)
        with open(os.path.join(PART2, 'results', f'part2c_{fam}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
