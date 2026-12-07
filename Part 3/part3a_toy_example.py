"""Part 3(a): a small example of why the gap of (CFL) grows with the ratio.

One site, one customer: demand d = 10, shipping cost c = 1 per unit, fixed
cost f = 100, capacity q = ratio * d (and, for Track C, a large module with
capacity 2q at cost 1.6f).  The customer must be served, so the integer
program opens the site and pays f + c d.

    (CFL)     The capacity row x <= q y only forces y >= d / q = 1 / ratio,
              so the LP pays f / ratio:  gap = f (1 - 1/ratio) / (f + c d).
    (CFL+)    x <= d y forces y >= 1:   gap 0.
    (CFL-C)   The LP opens 1 / (2 ratio) of the large module and pays
              1.6 f / (2 ratio) = 0.8 f / ratio, below the f / ratio of
              (CFL): the large module is cheaper per unit of capacity.
    (CFL-C+)  x <= d (y_s + y_l) forces y_s + y_l >= 1: gap 0.

The same happens site by site on the real instances: the more capacity a
site has relative to the demand it serves, the smaller the fraction of its
fixed cost the LP relaxation of (CFL) pays.

    python part3a_toy_example.py
"""
from config import FORMULATIONS
from models import gurobi_model
from runner import solve_lp, solve_mip

F, C, D = 100, 1.0, 10


def toy(ratio):
    """The one-site, one-customer instance, in the generator's format."""
    q = ratio * D
    return dict(I=[0], J=[0], f=[F], q=[q], d=[D], c={(0, 0): C},
                f2=[1.6 * F], q2=[2 * q])


if __name__ == '__main__':
    print(f'f = {F}, c = {C}, d = {D}; gap = (z_IP - z_LP) / z_IP in %')
    print(f"{'ratio':>5s} " + ' '.join(f'{form:>18s}' for form in FORMULATIONS))
    for ratio in (1, 2, 4, 8, 16):
        cells = []
        for form in FORMULATIONS:
            model = gurobi_model(toy(ratio), form, f'toy_{form.replace("+", "p")}_r{ratio}')
            z_lp = solve_lp(model).ObjVal
            z_ip = solve_mip(model, {}, 60, f'toy_{form.replace("+", "p")}_r{ratio}')[0]['obj']
            cells.append(f'{z_lp:6.1f}/{z_ip:5.1f} {100 * (z_ip - z_lp) / z_ip:4.1f}%')
        print(f'{ratio:5d} ' + ' '.join(f'{c:>18s}' for c in cells))
    print('cells: z_LP/z_IP gap.  Formula for (CFL): '
          + ', '.join(f'r={r}: {100 * F * (1 - 1 / r) / (F + C * D):.1f}%' for r in (1, 2, 4, 8, 16)))
