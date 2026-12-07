"""Tables for Parts 3(a)-(e) and the figure of Part 3(d), from saved results.

    python summarize.py
    python summarize.py --trace L CFL 8 401     # instance of the Part 3(d) plot

Reads results/part3a_lp.csv (part3a_lp_relaxations.py) and
results/runs/*.csv (part3_mip_runs.py); runs nothing in Gurobi.  Writes

    results/tables/part3a_gaps.csv         per instance: z_LP, z_IP, gaps
    results/tables/part3b_heuristics.csv   baseline vs Heuristics=0.05
    results/tables/part3c_branching.csv    VarBranch 2, 3 and the MIP start
    results/tables/part3d_node_selection.csv   MIPFocus 1 and 3
    results/tables/part3e_cuts.csv         Cuts=2 and ImpliedCuts=2
    figures/part3d_<instance>.png          incumbent and bound against nodes

and prints each table averaged over the three seeds.

z_IP of an instance is the best objective value found by any run of either
formulation of its track (they have the same integer solutions);
`ip_proven` says whether some run proved it optimal (to Gurobi's default
relative gap of 1e-4).  On family L some runs stop at the time limit, so a
gap computed with an unproven z_IP is an upper bound on the true gap.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

from config import FIGURES, RESULTS, RUNS_DIR, TABLES, TRACES, instance_tag, track_of  # noqa: E402

KEY = ['family', 'form', 'ratio', 'seed']
INSTANCE = ['family', 'track', 'ratio', 'seed']
FORM_ORDER = ['CFL', 'CFL+', 'CFL-C', 'CFL-C+']

# Validated categorical palette (dataviz reference palette, slots 1-4).
COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600']
GRAY = '#6b6b6b'


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_runs():
    files = sorted(glob.glob(os.path.join(RUNS_DIR, '*.csv')))
    if not files:
        raise SystemExit('No results/runs/*.csv yet: run part3_mip_runs.py first.')
    runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    runs['track'] = runs['form'].map(track_of)
    return runs


def load_lp():
    path = os.path.join(RESULTS, 'part3a_lp.csv')
    if not os.path.exists(path):
        raise SystemExit('No results/part3a_lp.csv yet: run part3a_lp_relaxations.py first.')
    lp = pd.read_csv(path)
    lp['track'] = lp['form'].map(track_of)
    return lp


def reference_values(runs):
    """Per instance and track: best objective found (z_IP), best bound proved,
    and whether some run proved optimality."""
    ref = runs.groupby(INSTANCE).agg(z_ip=('obj', 'min'), best_bound=('bound', 'max'),
                                     ip_proven=('status', lambda s: (s == 'optimal').any()))
    return ref.reset_index()


def wide(runs, run_names, values):
    """One row per instance and formulation, one column per (value, run),
    e.g. nodes_baseline, nodes_heuristics."""
    sub = runs[runs['run'].isin(run_names)]
    table = sub.pivot_table(index=KEY, columns='run', values=values, aggfunc='first')
    table = table.reindex(columns=[(v, r) for v in values for r in run_names])
    table.columns = [f'{v}_{r}' for v, r in table.columns]
    return table.reset_index()


def sort_rows(df):
    df = df.copy()
    df['form'] = pd.Categorical(df['form'], FORM_ORDER, ordered=True)
    return df.sort_values(KEY).reset_index(drop=True)


def pct(numerator, denominator):
    return 100 * numerator / denominator


# ---------------------------------------------------------------------------
# Part 3(a): integrality gaps
# ---------------------------------------------------------------------------
def table_a(lp, ref):
    t = lp.merge(ref, on=INSTANCE, how='left')
    t['gap_pct'] = pct(t['z_ip'] - t['z_lp'], t['z_ip'])
    return sort_rows(t[KEY + ['z_lp', 'z_ip', 'ip_proven', 'gap_pct', 'frac_y', 'y_sum']])


# ---------------------------------------------------------------------------
# Part 3(b): primal heuristics on/off
# ---------------------------------------------------------------------------
def table_b(runs, ref):
    names = ['baseline', 'heuristics']
    t = wide(runs, names, ['status', 'nodes', 'time_s', 'work', 'root_bound', 'root_incumbent',
                           'first_inc_time_s'])
    t['track'] = t['form'].map(track_of)
    t = t.merge(ref[INSTANCE + ['z_ip']], on=INSTANCE).drop(columns='track')
    for r in names:
        # Gurobi's root gap: incumbent vs bound at the end of the root (NaN: no incumbent)
        t[f'root_gap_pct_{r}'] = pct(t[f'root_incumbent_{r}'] - t[f'root_bound_{r}'],
                                     t[f'root_incumbent_{r}'])
        # gap of the root bound to the optimum
        t[f'root_bound_gap_pct_{r}'] = pct(t['z_ip'] - t[f'root_bound_{r}'], t['z_ip'])
    return sort_rows(t)


# ---------------------------------------------------------------------------
# Part 3(c): branching rules and the MIP start
# ---------------------------------------------------------------------------
def table_c(runs, ref):
    names = ['baseline', 'varbranch2', 'varbranch3', 'mipstart']
    t = wide(runs, names, ['status', 'nodes', 'time_s', 'work'])
    heur = runs[runs['run'] == 'mipstart'][KEY + ['track', 'heur_value', 'heur_time_s', 'heur_lps']]
    t = t.merge(heur, on=KEY, how='left')
    t = t.merge(ref[INSTANCE + ['z_ip']], on=INSTANCE).drop(columns='track')
    t['heur_gap_pct'] = pct(t['heur_value'] - t['z_ip'], t['z_ip'])
    return sort_rows(t)


# ---------------------------------------------------------------------------
# Part 3(d): node selection
# ---------------------------------------------------------------------------
def table_d(runs):
    names = ['baseline', 'mipfocus1', 'mipfocus3']
    return sort_rows(wide(runs, names, ['status', 'nodes', 'time_s', 'work',
                                        'first_inc_time_s', 'first_inc_nodes', 'first_inc_value']))


def plot_d(fam, form, ratio, seed, z_ip=None):
    """Incumbent and best bound against nodes explored, one panel per run."""
    names = {'baseline': 'Solver settings', 'mipfocus1': 'MIPFocus=1', 'mipfocus3': 'MIPFocus=3'}
    tag = instance_tag(fam, form, ratio, seed)
    traces = {}
    for run in names:
        path = os.path.join(TRACES, f'{tag}_{run}.csv')
        if os.path.exists(path):
            tr = pd.read_csv(path)
            # Before the root LP is solved Gurobi reports the trivial bound 0
            # (all costs are nonnegative); the plot starts at the root LP.
            traces[run] = tr[tr['bound'] > 0]
    if not traces:
        print(f'No traces for {tag}; skipping the Part 3(d) figure.')
        return None
    fig, axes = plt.subplots(1, len(traces), figsize=(4.2 * len(traces), 3.4),
                             sharey=True, squeeze=False)
    for ax, (run, tr) in zip(axes[0], traces.items()):
        ax.step(tr['nodes'], tr['bound'], where='post', color=COLORS[0], lw=2, label='best bound')
        ax.step(tr['nodes'], tr['incumbent'], where='post', color=COLORS[1], lw=2,
                ls='--', label='incumbent')
        if z_ip is not None:
            ax.axhline(z_ip, color=GRAY, lw=1, ls=':', label='$z^*_{IP}$')
        ax.set_title(names[run], fontsize=10)
        ax.set_xlabel('nodes explored')
        ax.grid(alpha=0.25, lw=0.6)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel('objective value')
    axes[0][0].legend(frameon=False, fontsize=8, loc='lower right')
    lows = [tr['bound'].min() for tr in traces.values()]
    # Final incumbent of each run.  First incumbents can be far off (MIPFocus=1
    # starts from a trivial solution), so zoom on the band from the lowest bound
    # to just above the worst final incumbent; every panel's last value stays visible.
    finals = [tr['incumbent'].dropna().iloc[-1] for tr in traces.values() if tr['incumbent'].notna().any()]
    if finals:
        top = max(finals) * 1.03 if z_ip is None else max(z_ip, max(finals)) * 1.03
        axes[0][0].set_ylim(min(lows) * 0.98, top)
    fig.suptitle(f'Search progress, {form} on {fam} ratio {ratio} seed {seed}', fontsize=11)
    fig.tight_layout()
    os.makedirs(FIGURES, exist_ok=True)
    path = os.path.join(FIGURES, f'part3d_{tag}.png')
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Part 3(e): cut generation
# ---------------------------------------------------------------------------
def table_e(runs, lp, ref):
    names = ['baseline', 'cuts2', 'impliedcuts2']
    t = wide(runs, names, ['status', 'root_bound', 'nodes', 'time_s', 'work'])
    cuts = runs[runs['run'] == 'cuts2'][KEY + ['cuts']].rename(columns={'cuts': 'cut_classes_cuts2'})
    t = t.merge(cuts, on=KEY, how='left').merge(lp[KEY + ['track', 'z_lp']], on=KEY)
    t = t.merge(ref[INSTANCE + ['z_ip']], on=INSTANCE)
    for r in names:
        t[f'closed_{r}'] = (t[f'root_bound_{r}'] - t['z_lp']) / (t['z_ip'] - t['z_lp'])
    # z_LP of the strong formulation of the same track, to compare with the
    # root bound of the implied-bound-cuts run (Part 3(e) question).
    strong = lp[lp['form'].isin([f for f in lp['form'].unique() if f.endswith('+')])]
    strong = strong[INSTANCE + ['z_lp']].rename(columns={'z_lp': 'z_lp_strong'})
    t = t.merge(strong, on=INSTANCE)
    t['implied_minus_strong_lp'] = t['root_bound_impliedcuts2'] - t['z_lp_strong']
    return sort_rows(t.drop(columns='track'))


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def show(title, table, columns):
    """Print `columns` of `table`, averaged over seeds, one row per
    (family, formulation, ratio).  Status columns become 'optimal runs / 3'."""
    cols = [c for c in columns if c in table.columns]
    t = table.copy()
    for c in cols:
        if c.startswith('status_'):
            t[c] = (t[c] == 'optimal').astype(int)
    agg = t.groupby(['family', 'form', 'ratio'], observed=True)[cols].agg(
        {c: ('sum' if c.startswith('status_') else 'mean') for c in cols})
    agg = agg.rename(columns={c: c.replace('status_', 'opt_') for c in cols})
    print(f'\n=== {title} (mean over seeds; opt_* = runs proved optimal) ===')
    with pd.option_context('display.width', 250, 'display.max_columns', 40,
                           'display.float_format', '{:,.2f}'.format):
        print(agg)


def save(table, name):
    os.makedirs(TABLES, exist_ok=True)
    table.to_csv(os.path.join(TABLES, name), index=False, float_format='%.6g')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trace', nargs=4, metavar=('FAMILY', 'FORM', 'RATIO', 'SEED'),
                    default=['S', 'CFL', '8', '401'], help='instance of the Part 3(d) figure')
    args = ap.parse_args()

    runs, lp = load_runs(), load_lp()
    ref = reference_values(runs)

    a = table_a(lp, ref)
    save(a, 'part3a_gaps.csv')
    show('Part 3(a) integrality gap %', a, ['gap_pct', 'frac_y'])

    b = table_b(runs, ref)
    save(b, 'part3b_heuristics.csv')
    show('Part 3(b) primal heuristics', b,
         ['status_baseline', 'status_heuristics', 'nodes_baseline', 'nodes_heuristics',
          'time_s_baseline', 'time_s_heuristics', 'root_gap_pct_baseline',
          'root_gap_pct_heuristics', 'root_bound_gap_pct_baseline', 'root_bound_gap_pct_heuristics'])

    c = table_c(runs, ref)
    save(c, 'part3c_branching.csv')
    show('Part 3(c) branching and MIP start', c,
         ['status_baseline', 'status_varbranch2', 'status_varbranch3', 'status_mipstart',
          'nodes_baseline', 'nodes_varbranch2', 'nodes_varbranch3', 'nodes_mipstart',
          'time_s_baseline', 'time_s_varbranch2', 'time_s_varbranch3', 'time_s_mipstart',
          'heur_gap_pct', 'heur_time_s'])

    d = table_d(runs)
    save(d, 'part3d_node_selection.csv')
    show('Part 3(d) node selection', d,
         ['status_baseline', 'status_mipfocus1', 'status_mipfocus3',
          'nodes_baseline', 'nodes_mipfocus1', 'nodes_mipfocus3',
          'time_s_baseline', 'time_s_mipfocus1', 'time_s_mipfocus3',
          'first_inc_time_s_baseline', 'first_inc_time_s_mipfocus1', 'first_inc_time_s_mipfocus3'])
    fam, form, ratio, seed = args.trace[0], args.trace[1], int(args.trace[2]), int(args.trace[3])
    z = ref[(ref['family'] == fam) & (ref['track'] == track_of(form))
            & (ref['ratio'] == ratio) & (ref['seed'] == seed)]['z_ip']
    path = plot_d(fam, form, ratio, seed, z.iloc[0] if len(z) else None)
    if path:
        print(f'\nPart 3(d) figure: {os.path.relpath(path)}')

    e = table_e(runs, lp, ref)
    save(e, 'part3e_cuts.csv')
    show('Part 3(e) cut generation', e,
         ['closed_baseline', 'closed_cuts2', 'closed_impliedcuts2',
          'nodes_baseline', 'nodes_cuts2', 'nodes_impliedcuts2',
          'time_s_baseline', 'time_s_cuts2', 'time_s_impliedcuts2', 'implied_minus_strong_lp'])
    print('\nCut classes reported by the Cuts=2 runs (summed over instances):')
    for (fam, form), group in e.groupby(['family', 'form'], observed=True):
        total = {}
        for s in group['cut_classes_cuts2'].dropna():
            for item in s.split(';'):
                name, n = item.rsplit(':', 1)
                total[name] = total.get(name, 0) + int(n)
        print(f'  {fam} {form:7s} ' + ', '.join(f'{k} {v}' for k, v in
                                                 sorted(total.items(), key=lambda kv: -kv[1])))


if __name__ == '__main__':
    main()
