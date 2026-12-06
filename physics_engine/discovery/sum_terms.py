"""Sum-of-terms family (3.12 prototype, env PIR312_SUM_TERMS=1, off by default), exact use only (noise 0).

y_T = sum_{k=1..K} c_k * prod_i x_i**a_ki,  K in 2..4, y_T in {y, y**2 (y > 0 only)}.
1. Pool: monomials of at most 3 inputs, exponents in {-2,-1,1,2,3}, plus the constant.
2. Beam OMP (width 3) on a 2,000-row screen: supports of size 2..4.
3. Each support: Gauss-Newton refinement of all exponents and coefficients (positive inputs),
   exponents snapped to p/q (q <= 2), coefficients refit by least squares on all fitting rows.
4. Accepted only if exact: max |pred - y| / max |y| < 1e-6 on all rows (back-transformed).
Positive inputs only. Deterministic (fixed row subsets).
"""
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import sympy as sp
from scipy.optimize import least_squares

POW = (-2, -1, 1, 2, 3)
MAX_VARS, BEAM, KMAX = 3, 3, 4
REFINE_TOP, REFINE_NFEV = 6, 100   # fixed work limits (not time); refinement uses the 2,000 screen rows
EXACT_TOL = 1e-6
A_GRID = np.array(sorted({float(Fraction(p, q)) for q in (1, 2) for p in range(-8 * q, 8 * q + 1)}))


def _pool(L):
    d = L.shape[1]
    labels = [()]
    for r in range(1, min(MAX_VARS, d) + 1):
        for idx in combinations(range(d), r):
            for pw in product(POW, repeat=r):
                labels.append(tuple(zip(idx, pw)))
    E = np.zeros((len(labels), d))
    for j, lab in enumerate(labels):
        for i, p in lab:
            E[j, i] = p
    return labels, E


def _omp_beam(F, t):
    """F: (n, m) pool columns (unit norm), t: target. Returns list of supports (tuples)."""
    found = []
    beam = [((), t.copy())]
    for k in range(1, KMAX + 1):
        nxt = {}
        for sup, r in beam:
            sc = np.abs(F.T @ r)
            sc[list(sup)] = -1
            for j in np.argsort(sc)[::-1][:BEAM]:
                s = tuple(sorted(sup + (int(j),)))
                if s in nxt:
                    continue
                A = F[:, s]
                c, *_ = np.linalg.lstsq(A, t, rcond=None)
                res = t - A @ c
                nxt[s] = (float(res @ res), res)
        beam = [(s, v[1]) for s, v in sorted(nxt.items(), key=lambda kv: kv[1][0])[:BEAM]]
        if k >= 2:
            found += [s for s, _ in beam]
    return found


def _refine(L, t, E0, c0):
    """Gauss-Newton (trust region) on all exponents and coefficients, analytic Jacobian."""
    K, d = E0.shape

    def parts(th):
        c, a = th[:K], th[K:].reshape(K, d)
        M = np.exp(L @ a.T)
        return c, M

    def res(th):
        c, M = parts(th)
        return M @ c - t

    def jac(th):
        c, M = parts(th)
        J_a = (M * c)[:, :, None] * L[:, None, :]          # (n, K, d)
        return np.hstack([M, J_a.reshape(len(t), K * d)])

    th0 = np.r_[c0, E0.ravel()]
    try:
        r = least_squares(res, th0, jac=jac, x_scale="jac", max_nfev=REFINE_NFEV)
    except Exception:
        return None
    return r.x[K:].reshape(K, d)


def som_exact(X, y, names, seed=0, max_rows=20000, screen_rows=2000):
    try:
        from threadpoolctl import threadpool_limits
    except Exception:
        return _som_exact(X, y, names, seed, max_rows, screen_rows)
    with threadpool_limits(limits=1):
        return _som_exact(X, y, names, seed, max_rows, screen_rows)


def _som_exact(X, y, names, seed, max_rows, screen_rows):
    import time as _time
    _t0 = _time.time()
    X = np.asarray(X, float); y = np.asarray(y, float).ravel()
    info = {"tried": 0}
    if np.any(X <= 0):
        return None, dict(info, decision="nonpositive_inputs")
    rng = np.random.default_rng(seed)
    n = len(y)
    fit = np.sort(rng.choice(n, min(n, max_rows), replace=False))
    scr = fit[np.sort(rng.choice(len(fit), min(len(fit), screen_rows), replace=False))]
    L = np.log(X)
    labels, E = _pool(L)
    scale_y = max(np.max(np.abs(y)), 1e-300)
    transforms = [("y", y, lambda p: p)]
    if np.all(y > 0):
        transforms.append(("y**2", y ** 2, lambda p: np.sqrt(np.clip(p, 0, None))))
    best = None
    for tname, t, back in transforms:
        Fs = np.exp(L[scr] @ E.T)
        nrm = np.linalg.norm(Fs, axis=0); nrm[nrm == 0] = 1
        ok = np.isfinite(nrm)
        Fs = Fs / nrm
        Fs[:, ~ok] = 0
        sups = _omp_beam(Fs, t[scr] / np.linalg.norm(t[scr]))
        def _lin_res(sp_):
            A_ = np.exp(L[scr] @ E[list(sp_)].T)
            c_, *_ = np.linalg.lstsq(A_, t[scr], rcond=None)
            return float(np.sum((A_ @ c_ - t[scr]) ** 2))
        sups = sorted(dict.fromkeys(sups), key=_lin_res)[:REFINE_TOP]
        for s in sups:
            info["tried"] += 1
            E0 = E[list(s)]
            A = np.exp(L[scr] @ E0.T)
            c0, *_ = np.linalg.lstsq(A, t[scr], rcond=None)
            a = _refine(L[scr], t[scr], E0, c0)
            if a is None:
                continue
            a_s = A_GRID[np.argmin(np.abs(a[:, :, None] - A_GRID[None, None, :]), axis=2)]
            # drop duplicate / zero monomials
            uniq = {tuple(r) for r in a_s}
            a_s = np.array(sorted(uniq))
            Af = np.exp(L @ a_s.T)
            c, *_ = np.linalg.lstsq(Af[fit], t[fit], rcond=None)
            p = back(Af @ c)
            err = float(np.max(np.abs(p - y)) / scale_y)
            if np.isfinite(err) and (best is None or err < best[0]):
                best = (err, tname, a_s, c)
            if err < EXACT_TOL:
                break
        if best is not None and best[0] < EXACT_TOL:
            break
    if best is None:
        return None, dict(info, decision="none", secs=round(_time.time() - _t0, 2))
    info["secs"] = round(_time.time() - _t0, 2)   # recorded only, never used in a decision
    err, tname, a_s, c = best
    sy = [sp.Symbol(nm) for nm in names]
    terms = []
    for ck, ak in zip(c, a_s):
        cr = sp.nsimplify(ck, rational=True, tolerance=1e-9) if abs(ck - round(ck * 12) / 12) < 1e-9 else sp.Float(ck, 10)
        terms.append(cr * sp.Mul(*[sy[i] ** sp.Rational(Fraction(float(e)).limit_denominator(2)) for i, e in enumerate(ak) if e != 0]))
    body = sp.Add(*terms)
    expr = body if tname == "y" else sp.sqrt(body)
    info.update(best_err=err, transform=tname, K=len(a_s))
    if err < EXACT_TOL:
        return str(expr), dict(info, decision="exact")
    return None, dict(info, decision="none_exact", best_expr=str(expr))
