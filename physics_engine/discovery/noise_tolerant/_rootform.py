import numpy as np, sympy as sp
def split_scale(R):
    """R rational expression with float coefficients -> (s, R0), R0 with small rational coefficients if possible."""
    R = sp.together(R); N, D = sp.fraction(R)
    tn = sp.Poly(sp.expand(N), *sorted(R.free_symbols, key=str)).coeffs(); td = sp.Poly(sp.expand(D), *sorted(R.free_symbols, key=str)).coeffs()
    s = float(tn[0]) / float(td[0])
    N0 = sp.nsimplify(sp.expand(N / tn[0]), rational=True, tolerance=1e-6); D0 = sp.nsimplify(sp.expand(D / td[0]), rational=True, tolerance=1e-6)
    return s, N0 / D0
def signed_root(R, syms, Xcols, y):
    """Readable, sign-aware form of sqrt(R) matching y's sign on the data, or None."""
    s, R0 = split_scale(R)
    if s <= 0: s, R0 = -s, -R0
    N, D = sp.fraction(sp.together(R0))
    coeff, facs = sp.factor_list(sp.expand(N * D))
    out_f, in_f = sp.Integer(1), sp.Integer(coeff)
    for f, e in facs:
        out_f *= f ** (e // 2)
        if e % 2: in_f *= f ** (e % 2)
    f = lambda e: np.broadcast_to(np.asarray(sp.lambdify(syms, e, "numpy")(*Xcols), float), y.shape)
    with np.errstate(all="ignore"):
        inv, Dv = f(in_f), f(D)
        if not (np.all(inv > 0) and (np.all(Dv > 0) or np.all(Dv < 0))): return None
        cand = sp.Float(np.sqrt(s), 10) * sp.cancel(out_f / D) * sp.sqrt(sp.expand(in_f))
        v = f(cand)
    agree = np.mean(np.sign(v) == np.sign(y))
    if agree < 0.5: cand, agree = -cand, 1 - agree
    return cand if agree > 0.99 else None
