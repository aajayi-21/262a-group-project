"""Settings shared by every Part 3 script.

Everything that decides *which* numbers end up in the report lives here:
the team's instances, the four formulations, the nine Gurobi runs of
Parts 3(b)-(e), time limits and output folders.  Change a value here and
rerun the scripts; nothing else needs to be edited.
"""
import os
import sys
from typing import NamedTuple

HERE = os.path.dirname(os.path.abspath(__file__))
PART1 = os.path.abspath(os.path.join(HERE, '..', 'Part 1'))
PART2 = os.path.abspath(os.path.join(HERE, '..', 'Part 2'))
sys.path.insert(0, PART1)

# The course generator and the Part 1 Pyomo builders are reused unchanged.
from cfl_data import family, generate                          # noqa: E402,F401
from cfl_model import GUROBI_SETTINGS, build_cfl, build_cfl_c  # noqa: E402,F401

# ---------------------------------------------------------------------------
# Instances: team k uses seeds 100k+1, 100k+2, 100k+3 and ratios 2, 4, 8.
# ---------------------------------------------------------------------------
TEAM = 4
SEEDS = (100 * TEAM + 1, 100 * TEAM + 2, 100 * TEAM + 3)      # 401, 402, 403
RATIOS = (2, 4, 8)
FAMILIES = ('S', 'L')

# ---------------------------------------------------------------------------
# Formulations.  Each name maps to (Pyomo builder, strong).  strong=True adds
# x_ij <= d_j * (open indicator of site i), which gives the "+" formulation.
# The handout leaves open whether Part 3 is about the base model or the
# extension, so every script runs both tracks.
# ---------------------------------------------------------------------------
FORMULATIONS = {
    'CFL':    (build_cfl, False),
    'CFL+':   (build_cfl, True),
    'CFL-C':  (build_cfl_c, False),     # Track C: small or large module per site
    'CFL-C+': (build_cfl_c, True),
}
TRACKS = {
    'base': ('CFL', 'CFL+'),
    'C':    ('CFL-C', 'CFL-C+'),
}


def track_of(form):
    """'base' for CFL and CFL+, 'C' for CFL-C and CFL-C+."""
    return next(t for t, forms in TRACKS.items() if form in forms)


def file_tag(form):
    """Formulation name usable in a file name: 'CFL+' -> 'CFLp'."""
    return form.replace('+', 'p')


# ---------------------------------------------------------------------------
# The nine Gurobi runs of Parts 3(b)-(e).  Every run starts from
# GUROBI_SETTINGS (Presolve=0, Cuts=0, Heuristics=0, from Part 1's
# cfl_model.py) and changes exactly one thing.
# ---------------------------------------------------------------------------
class Run(NamedTuple):
    part: str              # the part of the handout that uses the run
    params: dict           # Gurobi parameters on top of GUROBI_SETTINGS
    mip_start: bool = False


RUNS = {
    'baseline':     Run('b-e', {}),
    'heuristics':   Run('b', {'Heuristics': 0.05}),
    'varbranch2':   Run('c', {'VarBranch': 2}),         # most fractional
    'varbranch3':   Run('c', {'VarBranch': 3}),         # strong branching
    'mipstart':     Run('c', {}, mip_start=True),       # heuristic.py incumbent
    'mipfocus1':    Run('d', {'MIPFocus': 1}),          # toward feasible solutions
    'mipfocus3':    Run('d', {'MIPFocus': 3}),          # toward the bound
    'cuts2':        Run('e', {'Cuts': 2}),              # all cut classes, aggressive
    'impliedcuts2': Run('e', {'ImpliedCuts': 2}),       # Cuts=0 stays, implied bound only
}

# Runs whose search progress (incumbent and bound against nodes) is saved for
# the plot of Part 3(d).
TRACE_RUNS = ('baseline', 'mipfocus1', 'mipfocus3')

# ---------------------------------------------------------------------------
# Reproducibility.  Gurobi is deterministic for a fixed version, machine
# type, parameter set and thread count, so the thread count is fixed rather
# than left to the number of cores of whoever runs the scripts.  Work units
# (Gurobi's deterministic effort measure) are recorded next to wall time.
# ---------------------------------------------------------------------------
THREADS = 4
TIME_LIMIT = {'S': 600, 'L': 300}        # seconds per run, Parts 3(b)-(e)
SCALING_TIME_LIMIT = 300                 # seconds per run, Part 3(f)
SCALING_SITES = (20, 40, 60, 80, 100)    # |I|, with |J| = 5 |I|
SCALING_RATIOS = (4,)

# Tolerances used by the feasibility check and the consistency tests.
FEAS_TOL = 1e-4          # absolute, on demand and capacity rows and on y in {0, 1}
REL_TOL = 1e-4           # relative; Gurobi's default MIPGap is 1e-4

# ---------------------------------------------------------------------------
# Folders (created when needed).  instances/ and logs/ are regenerated and
# not committed; results/ and figures/ are what the report uses.
# ---------------------------------------------------------------------------
INSTANCES = os.path.join(HERE, 'instances')
LOGS = os.path.join(HERE, 'logs')
RESULTS = os.path.join(HERE, 'results')
RUNS_DIR = os.path.join(RESULTS, 'runs')
TRACES = os.path.join(RESULTS, 'traces')
TABLES = os.path.join(RESULTS, 'tables')
FIGURES = os.path.join(HERE, 'figures')


def instance(fam, ratio, seed):
    """Instance of family 'S' or 'L' with the given capacity ratio and seed."""
    return family(fam, ratio=ratio, seed=seed)


def instance_tag(fam, form, ratio, seed):
    """Name of one (instance, formulation), e.g. 'S_CFLp_r4_s401'."""
    return f'{fam}_{file_tag(form)}_r{ratio}_s{seed}'
