"""3.13 prototype (T1n): sums of 2-4 monomials (of y or y**2) on noisy data, as a stage-V family.

Search as sum_terms (T1): pool of monomials of at most 3 inputs, beam orthogonal matching pursuit,
Gauss-Newton refinement, exponents snapped to p/q (q <= 2), here limited to |a| <= A_MAX. Then, on the
stage-V rows: coefficients fitted on the 75% rows; ratios snapped to p/q (q <= 6) within K_SE standard
errors (as V5); one overall scale (for y**2: sqrt(scale) fitted to y), snapped to p/q (q <= 6) if within
K_SE standard errors; the fewest terms within SIZE_TOL of the best held-out MSE (as V4) whose every term
is significant (dropping it raises the held-out squared error with a paired z >= Z_MIN); accepted only if
the held-out MSE is at most (1 + LOF) times the flexible reference (as V6). Inputs must be positive.
"""
from fractions import Fraction

import numpy as np
import sympy as sp

from physics_engine.discovery import sum_terms as ST

K_SE, SLACK, SIZE_TOL, LOF = 3.0, 0.01, 0.02, 0.05
SCREEN, BEAM, A_MAX, Z_MIN = 10000, 5, 3.0, 3.0


def _num(v):
    f = Fraction(float(v)).limit_denominator(6)
    return sp.Rational(f.numerator, f.denominator) if abs(float(f) - v) < 1e-12 * max(1.0, abs(v)) else sp.Float(v, 10)


def _snap(A, t, c, yraw=None):
    n, K = A.shape
    res = t - A @ c
    s2 = float(res @ res) / max(n - K, 1)
    cov = s2 * np.linalg.pinv(A.T @ A)
    j = int(np.argmax(np.abs(c)))
    out = np.empty(K)
    for k in range(K):
        if k == j:
            out[k] = 1.0
            continue
        r = c[k] / c[j]
        g = np.zeros(K)
        g[k], g[j] = 1 / c[j], -c[k] / c[j] ** 2
        se = float(np.sqrt(max(g @ cov @ g, 0.0)))
        f = Fraction(r).limit_denominator(6)
        if abs(float(f) - r) > K_SE * se + SLACK * abs(r):
            return None
        out[k] = float(f)
    u = A @ out
    if yraw is None:
        scale = float(u @ t) / float(u @ u)
        se_s = float(np.sqrt(max(float((t - scale * u) @ (t - scale * u)) / max(n - 1, 1), 0.0) / float(u @ u)))
    else:
        sgn = 1.0 if np.median(u) > 0 else -1.0
        r = np.sqrt(np.clip(sgn * u, 0, None))
        a = float(r @ yraw) / float(r @ r)
        se_a = float(np.sqrt(max(float((yraw - a * r) @ (yraw - a * r)) / max(n - 1, 1), 0.0) / float(r @ r)))
        scale, se_s = sgn * a * a, 2 * abs(a) * se_a
    f = Fraction(scale).limit_denominator(6)
    if f != 0 and abs(float(f) - scale) <= K_SE * se_s:
        scale = float(f)
    return scale * out


def _significant(c, L, yk, tr, va, t, back):
    Af = np.exp(L @ c["a"].T)
    e_full = (back(Af[va] @ c["c"]) - yk[va]) ** 2
    for k in range(c["K"]):
        keep = [j for j in range(c["K"]) if j != k]
        cc, *_ = np.linalg.lstsq(Af[tr][:, keep], t[tr], rcond=None)
        d = (back(Af[va][:, keep] @ cc) - yk[va]) ** 2 - e_full
        z = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)) + 1e-300)
        if not z >= Z_MIN:
            return False
    return True


def v_sum(X, y, names, seed=0):
    from physics_engine.discovery.noise_tolerant import stage as V
    from physics_engine.discovery.noise_tolerant.vcomp import _generic_ref

    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    sub = {}
    if np.any(X <= 0) or not np.all(np.isfinite(X)):
        sub["decision"] = "nonpositive_inputs"
        return None, sub
    keep, tr, va = V._rows(len(y), seed)
    Xk, yk = X[keep], y[keep]
    L = np.log(Xk)
    ref = _generic_ref(Xk, yk, L, tr, va)
    labels, E = ST._pool(L)
    scr = np.sort(np.random.default_rng(seed).choice(tr, min(len(tr), SCREEN), replace=False))
    trans = [("y", yk, lambda p: p)]
    if np.all(yk > 0):
        trans.append(("y**2", yk ** 2, lambda p: np.sqrt(np.clip(p, 0, None))))
    beam0 = ST.BEAM
    cands = []
    try:
        ST.BEAM = BEAM
        for tname, t, back in trans:
            Fs = np.exp(L[scr] @ E.T)
            nrm = np.linalg.norm(Fs, axis=0)
            nrm[~np.isfinite(nrm) | (nrm == 0)] = 1.0
            Fs = np.nan_to_num(Fs / nrm)
            sups = list(dict.fromkeys(ST._omp_beam(Fs, t[scr] / np.linalg.norm(t[scr]))))

            def lin(s):
                A = np.exp(L[scr] @ E[list(s)].T)
                c, *_ = np.linalg.lstsq(A, t[scr], rcond=None)
                return float(np.sum((A @ c - t[scr]) ** 2))

            for s in sorted(sups, key=lin)[: ST.REFINE_TOP * 2]:
                E0 = E[list(s)]
                A = np.exp(L[scr] @ E0.T)
                c0, *_ = np.linalg.lstsq(A, t[scr], rcond=None)
                a = ST._refine(L[scr], t[scr], E0, c0)
                if a is None:
                    continue
                a_s = ST.A_GRID[np.argmin(np.abs(a[:, :, None] - ST.A_GRID[None, None, :]), axis=2)]
                a_s = np.array(sorted({tuple(r) for r in a_s}))
                if np.max(np.abs(a_s)) > A_MAX or len(a_s) < 2:
                    continue
                Af = np.exp(L @ a_s.T)
                c, *_ = np.linalg.lstsq(Af[tr], t[tr], rcond=None)
                vm_un = float(np.mean((back(Af[va] @ c) - yk[va]) ** 2))
                cs = _snap(Af[tr], t[tr], c, yk[tr] if tname == "y**2" else None)
                if cs is None:
                    continue
                vm = float(np.mean((back(Af[va] @ cs) - yk[va]) ** 2))
                if not (np.isfinite(vm) and vm <= vm_un * (1 + SIZE_TOL)):
                    continue
                cands.append(dict(t=tname, a=a_s, c=cs, K=len(a_s), val=vm, tt=t, back=back))
    finally:
        ST.BEAM = beam0
    sub.update(ref_val_mse=ref, n_candidates=len(cands))
    if not cands:
        sub["decision"] = "no_candidate"
        return None, sub
    bestv = min(c["val"] for c in cands)
    b = None
    for c in sorted([c for c in cands if c["val"] <= bestv * (1 + SIZE_TOL)], key=lambda c: (c["K"], c["val"])):
        if _significant(c, L, yk, tr, va, c["tt"], c["back"]):
            b = c
            break
    if b is None:
        sub["decision"] = "no_significant_candidate"
        return None, sub
    if not b["val"] <= ref * (1 + LOF):
        sub["decision"] = "lack_of_fit"
        return None, sub
    sy = [sp.Symbol(n) for n in names]
    terms = [_num(ck) * sp.Mul(*[sy[i] ** sp.Rational(Fraction(float(e)).limit_denominator(2))
                                 for i, e in enumerate(ak) if e != 0]) for ck, ak in zip(b["c"], b["a"])]
    expr = sp.Add(*terms) if b["t"] == "y" else sp.sqrt(sp.Add(*terms))
    sub.update(decision="accepted", K=b["K"], target=b["t"])
    return {"expr": str(expr), "val_mse": b["val"]}, sub
