"""Part 3(f): how branch and bound scales with the number of sites.

    python part3f_scaling.py                 # run what is missing, then plot
    python part3f_scaling.py --plot-only     # plot the saved results
    python part3f_scaling.py --track base --time-limit 120

Instances: generate(m, 5m, ratio, seed) for m = |I| in config.SCALING_SITES
(20, 40, 60, 80, 100), ratio in config.SCALING_RATIOS, seeds 401-403.  Each
is solved under the project's solver settings (the 'baseline' run) with a
time limit of config.SCALING_TIME_LIMIT seconds.  One row per run goes to
results/part3f_scaling.csv (runs already there are skipped).  The figure
figures/part3f_scaling.png shows nodes and time against |I| on a log scale,
next to 2^|I|, the number of vectors y that enumeration would examine
(3^|I| for Track C, where each site is closed, small or large).
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

from config import (FIGURES, FORMULATIONS, RESULTS, RUNS, SCALING_RATIOS, SCALING_SITES,  # noqa: E402
                    SCALING_TIME_LIMIT, SEEDS, TRACKS, file_tag, generate)
from models import check_feasible, gurobi_model, read_solution  # noqa: E402
from runner import solve_mip  # noqa: E402

OUT = os.path.join(RESULTS, 'part3f_scaling.csv')
FIELDS = ['form', 'sites', 'customers', 'ratio', 'seed', 'time_limit', 'status', 'obj',
          'bound', 'mip_gap', 'nodes', 'time_s', 'work', 'feasible']
COLORS = {'CFL': '#257de0', 'CFL+': '#f47230', 'CFL-C': '#00b894', 'CFL-C+': '#f2a600'}
MARKERS = {'CFL': 'o', 'CFL+': 's', 'CFL-C': '^', 'CFL-C+': 'D'}


def done():
    if not os.path.exists(OUT):
        return set()
    with open(OUT) as fh:
        return {(r['form'], int(r['sites']), int(r['ratio']), int(r['seed']))
                for r in csv.DictReader(fh)}


def run(forms, time_limit):
    os.makedirs(RESULTS, exist_ok=True)
    finished = done()
    for m in SCALING_SITES:
        for ratio in SCALING_RATIOS:
            for seed in SEEDS:
                inst = generate(m, 5 * m, ratio, seed)
                for form in forms:
                    if (form, m, ratio, seed) in finished:
                        continue
                    tag = f'scaling_{file_tag(form)}_m{m}_r{ratio}_s{seed}'
                    model = gurobi_model(inst, form, tag)
                    row, _, solved = solve_mip(model, RUNS['baseline'].params, time_limit, tag)
                    feasible = (check_feasible(inst, form, read_solution(solved, inst, form))
                                if solved.SolCount else '')
                    row = dict(form=form, sites=m, customers=5 * m, ratio=ratio, seed=seed,
                               time_limit=time_limit, feasible=feasible,
                               **{k: row[k] for k in ('status', 'obj', 'bound', 'mip_gap',
                                                      'nodes', 'time_s', 'work')})
                    new = not os.path.exists(OUT)
                    with open(OUT, 'a', newline='') as fh:
                        w = csv.DictWriter(fh, fieldnames=FIELDS)
                        if new:
                            w.writeheader()
                        w.writerow(row)
                    print(f"  {tag:28s} {row['status']:10s} nodes {row['nodes']:9d} "
                          f"{row['time_s']:8.2f}s", flush=True)
                    solved.dispose()
                    model.dispose()


def plot():
    df = pd.read_csv(OUT)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, value, label in ((axes[0], 'nodes', 'nodes'), (axes[1], 'time_s', 'time (s)')):
        for form in [f for f in FORMULATIONS if f in set(df['form'])]:
            sub = df[df['form'] == form]
            mean = sub.groupby('sites')[value].mean()
            ax.plot(mean.index, mean.clip(lower=1e-3 if value == 'time_s' else 1).values,
                    color=COLORS[form], marker=MARKERS[form], ms=8, lw=2, label=form)
            limited = sub[sub['status'] != 'optimal']        # hollow marker: time limit hit
            ax.scatter(limited['sites'], limited[value].clip(lower=1), s=80,
                       facecolors='none', edgecolors=COLORS[form], lw=1.5, zorder=3)
        ax.set_yscale('log')
        ax.set_xlabel('sites |I|  (customers |J| = 5|I|)')
        ax.set_ylabel(label)
        ax.set_xticks(SCALING_SITES)
        ax.grid(alpha=0.25, lw=0.6, which='major')
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    sites = sorted(df['sites'].unique())
    axes[0].plot(sites, [2.0 ** m for m in sites], color='#6b6b6b', ls='--', lw=1.5,
                 label='$2^{|I|}$ (enumeration)')
    if any(f in set(df['form']) for f in TRACKS['C']):
        axes[0].plot(sites, [3.0 ** m for m in sites], color='#6b6b6b', ls=':', lw=1.5,
                     label='$3^{|I|}$ (Track C)')
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_title('hollow markers: runs stopped at the time limit', fontsize=8)
    fig.suptitle('Branch and bound against |I| (mean over seeds, solver settings, '
                 f'ratio {", ".join(map(str, sorted(df["ratio"].unique())))})', fontsize=11)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, 'part3f_scaling.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f'figure: {os.path.relpath(path)}')
    with pd.option_context('display.width', 200):
        print(df.groupby(['form', 'sites']).agg(nodes=('nodes', 'mean'), time_s=('time_s', 'mean'),
                                                 optimal=('status', lambda s: (s == 'optimal').sum())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--track', choices=list(TRACKS))
    ap.add_argument('--time-limit', type=float, default=SCALING_TIME_LIMIT)
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args()
    if not args.plot_only:
        run(TRACKS[args.track] if args.track else list(FORMULATIONS), args.time_limit)
    plot()
