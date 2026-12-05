"""Part 2: Lagrangian relaxation of the demand constraints of (CFL).

The demand rows sum_i x_ij = d_j are relaxed with multipliers lambda_j (free
in sign), adding lambda_j (sum_i x_ij - d_j) to the objective; the capacity
rows, the bounds 0 <= x_ij <= d_j and y_i in {0, 1} stay in the Lagrangian
problem.  Then

    w(lambda) = -sum_j lambda_j d_j + sum_i min(0, v_i(lambda)),

where v_i is the value of opening site i: the continuous knapsack
    min  f_i + sum_j (c_ij + lambda_j) x_ij
    s.t. sum_j x_ij <= q_i,  0 <= x_ij <= d_j,
solved by the greedy rule (customers by increasing reduced cost, those with
negative reduced cost only, each filled to d_j until the capacity runs out).
Site i opens iff v_i < 0.  A supergradient of w at lambda is
g_j = sum_i x_ij(lambda) - d_j.  The optimal lambda of the LP relaxation
are the negated LP duals of the demand rows (Gurobi's duals pi satisfy
reduced cost = c_ij - pi_j).

With bounds=False (part (d)) the bounds x_ij <= d_j are dropped; an open site
then sends its whole capacity to its customer of least reduced cost:
    v_i = f_i + q_i min(0, min_j (c_ij + lambda_j)).

    python lagrangian.py      # checks w(lambda) against Gurobi on family S
"""
import numpy as np


def arrays(inst):
    """The instance as numpy arrays: c (m x n), f, q (m), d (n)."""
    m, n = len(inst['I']), len(inst['J'])
    c = np.array([[inst['c'][i, j] for j in range(n)] for i in range(m)])
    return (c, np.array(inst['f'], float), np.array(inst['q'], float),
            np.array(inst['d'], float))


def open_value(cbar, f, q, d, bounds=True):
    """Value a_i of opening each site at reduced costs cbar (the greedy rule,
    or one customer if bounds=False), and the shipments x (m x n)."""
    if not bounds:
        rows = np.arange(len(f))
        jstar = cbar.argmin(axis=1)                    # best customer of each site
        v = f + q * np.minimum(0.0, cbar[rows, jstar])
        x = np.zeros_like(cbar)
        x[rows, jstar] = np.where(cbar[rows, jstar] < 0, q, 0.0)
        return v, x
    order = np.argsort(cbar, axis=1)                   # per site, most negative first
    cs = np.take_along_axis(cbar, order, axis=1)
    ds = d[order]
    room = q[:, None] - (np.cumsum(ds, axis=1) - ds)   # capacity left before each customer
    xs = np.clip(room, 0.0, ds)                        # greedy: d_j, then a partial, then 0
    xs[cs >= 0] = 0.0                                  # serve only negative reduced costs
    x = np.zeros_like(cbar)
    np.put_along_axis(x, order, xs, axis=1)
    return f + (cs * xs).sum(axis=1), x


def lagrangian(lam, c, f, q, d, bounds=True):
    """Solve the Lagrangian problem at lam, with or without x_ij <= d_j.
    Returns w(lam), a supergradient g, and the solution x (m x n) and
    y (boolean, m)."""
    cbar = c + lam[None, :]                            # reduced costs c_ij + lambda_j
    v, x = open_value(cbar, f, q, d, bounds)
    y = v < 0                                          # open iff better than closing
    x[~y] = 0.0
    w = -(lam @ d) + v[y].sum()
    g = x.sum(axis=0) - d
    return w, g, x, y


def subgradient(c, f, q, d, lam0, UB, mu=2.0, patience=25, mu_min=1e-4, max_iter=3000,
                bounds=True, oracle=None):
    """Subgradient method with the Polyak step
        t_k = mu_k (UB - w(lambda^k)) / ||g^k||^2,
    mu_0 = 2, halved after `patience` iterations without improving the best w.
    Stops when g = 0, mu < mu_min or after max_iter iterations.
    bounds=False drops x_ij <= d_j from the Lagrangian problem.
    `oracle(lam, c, f, q, d)`, if given, solves the Lagrangian problem instead
    and returns (w, g, x, y); the default is lagrangian() with `bounds`.
    Returns the best w, its lambda, the history of w(lambda^k) and the
    number of iterations."""
    lam = np.array(lam0, float)
    best, best_lam, stall, history = -np.inf, lam.copy(), 0, []
    for k in range(1, max_iter + 1):
        if oracle is None:
            w, g, _, _ = lagrangian(lam, c, f, q, d, bounds)
        else:
            w, g, _, _ = oracle(lam, c, f, q, d)
        history.append(w)
        if w > best + 1e-9:
            best, best_lam, stall = w, lam.copy(), 0
        else:
            stall += 1
            if stall >= patience:
                mu, stall = mu / 2, 0
        gg = g @ g
        if gg < 1e-12 or mu < mu_min:
            break
        lam = lam + mu * (UB - w) / gg * g
    return best, best_lam, history, k


def check(trials=5, seed=0):
    """Compare lagrangian() with Gurobi solving the Lagrangian problem directly."""
    import os
    import sys
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Part 1'))
    import pyomo.environ as pyo
    from cfl_data import family
    from cfl_model import solve
    rng = np.random.default_rng(seed)
    for ratio in (2, 4, 8):
        inst = family('S', ratio=ratio, seed=401)
        c, f, q, d = arrays(inst)
        for bounds in [b for _ in range(trials) for b in (True, False)]:
            lam = -c.min(axis=0) - rng.uniform(0, 40, size=len(d))
            M = pyo.ConcreteModel()
            M.I, M.J = pyo.Set(initialize=inst['I']), pyo.Set(initialize=inst['J'])
            M.y = pyo.Var(M.I, within=pyo.Binary)
            M.x = pyo.Var(M.I, M.J, bounds=lambda M, i, j: (0, inst['d'][j] if bounds else None))
            M.obj = pyo.Objective(expr=-float(lam @ d)
                                  + sum(inst['f'][i] * M.y[i] for i in M.I)
                                  + sum((inst['c'][i, j] + lam[j]) * M.x[i, j]
                                        for i in M.I for j in M.J))
            M.capacity = pyo.Constraint(M.I, rule=lambda M, i:
                                        sum(M.x[i, j] for j in M.J) <= inst['q'][i] * M.y[i])
            z = solve(M, MIPGap=0)[0]      # exact, so the comparison can be tight
            w = lagrangian(lam, c, f, q, d, bounds)[0]
            assert abs(z - w) < 1e-6 * max(1, abs(z)), (ratio, bounds, z, w)
    print(f'lagrangian() matches Gurobi on {3 * trials} random multipliers, '
          'each with and without x_ij <= d_j')


if __name__ == '__main__':
    check()
