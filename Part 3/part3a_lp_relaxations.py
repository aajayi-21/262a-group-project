"""Part 3(a): LP relaxations of all four formulations.

    python part3a_lp_relaxations.py          # families S and L
    python part3a_lp_relaxations.py S        # family S only

For every instance (seeds 401-403, ratios 2, 4, 8) and formulation, solves
the LP relaxation under GUROBI_SETTINGS and writes results/part3a_lp.csv:

    z_lp        LP bound
    frac_y      number of fractional y in the LP solution
    y_sum       sum of the y values (the number of sites the LP "opens")
    time_s      LP solve time

The integrality gaps (z_IP - z_LP) / z_IP need z_IP, which comes from the
runs of part3_mip_runs.py; summarize.py combines the two.
"""
import csv
import os
import sys

from config import FAMILIES, FORMULATIONS, RATIOS, RESULTS, SEEDS, instance, instance_tag
from models import gurobi_model, modules, y_name
from runner import solve_lp

OUT = os.path.join(RESULTS, 'part3a_lp.csv')
TOL = 1e-6


def lp_row(fam, form, ratio, seed):
    inst = instance(fam, ratio, seed)
    model = gurobi_model(inst, form, instance_tag(fam, form, ratio, seed))
    lp = solve_lp(model)
    ys = [lp.getVarByName(y_name(form, i, k)).X for (i, k) in modules(inst, form)]
    return dict(family=fam, form=form, ratio=ratio, seed=seed,
                z_lp=round(lp.ObjVal, 6),
                frac_y=sum(TOL < v < 1 - TOL for v in ys),
                y_sum=round(sum(ys), 4),
                time_s=round(lp.Runtime, 3))


def main(families):
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    if os.path.exists(OUT):                     # keep the families not rerun
        with open(OUT) as fh:
            rows = [r for r in csv.DictReader(fh) if r['family'] not in families]
    for fam in families:
        for form in FORMULATIONS:
            for ratio in RATIOS:
                for seed in SEEDS:
                    r = lp_row(fam, form, ratio, seed)
                    rows.append(r)
                    print(f"{fam} {form:7s} r{ratio} s{seed}: z_LP {r['z_lp']:12.2f}  "
                          f"fractional y {r['frac_y']:3d}  sum y {r['y_sum']:7.3f}  "
                          f"{r['time_s']:.2f}s", flush=True)
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main(sys.argv[1:] or list(FAMILIES))
