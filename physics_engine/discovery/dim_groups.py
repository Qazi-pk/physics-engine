"""Dimensionless groups from data (3.12 prototype, env PIR312_DIMGROUPS=1, off by default), exact use only.

A scaling symmetry is (s, b) with y(lambda^s1 x1, ..., lambda^sd xd) = lambda^b y(x) for all lambda.
Differentiating at lambda = 1:  sum_i s_i * dy/dlog(x_i) = b * y   at every point.
1. Estimate g_i = dy/dlog(x_i) at anchor points by local linear regression on nearest neighbours in log x.
2. Rows [g_1 .. g_d, -y] (each row scaled to unit norm); right singular vectors with tiny singular
   values span the symmetries. Snap a reduced row-echelon basis to small rationals (q <= 6).
3. Invariants: integer null space of S (groups pi_j = prod x^a_j); prefactor M = prod x^m with S m = b.
4. Reduced problem: y / M = f(pi_1 .. pi_k), with k = d - (number of symmetries) < d.
Positive inputs only. Deterministic (fixed anchor subsample).
"""
from fractions import Fraction

import numpy as np
import sympy as sp
from scipy.spatial import cKDTree

N_ANCHOR, K_NN, SV_TOL, Q_MAX = 1500, 40, 2e-3, 6


def _snap(v, q=Q_MAX):
    return Fraction(float(v)).limit_denominator(q)


def find_symmetries(X, y, seed=0, max_rows=40000):
    X = np.asarray(X, float); y = np.asarray(y, float).ravel()
    n, d = X.shape
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(n, min(n, max_rows), replace=False))
    L = np.log(X[rows]); yy = y[rows]
    mu, sd = L.mean(0), L.std(0) + 1e-12
    tree = cKDTree((L - mu) / sd)
    anc = np.sort(rng.choice(len(rows), min(len(rows), N_ANCHOR), replace=False))
    _, nb = tree.query(((L - mu) / sd)[anc], k=K_NN)
    G = np.zeros((len(anc), d)); Y = yy[anc]
    for r, (a, idx) in enumerate(zip(anc, nb)):
        D = np.c_[np.ones(K_NN), L[idx] - L[a]]
        # local quadratic in log x reduces the curvature bias of the slope
        Q = np.column_stack([D] + [(L[idx, i] - L[a, i]) * (L[idx, j] - L[a, j]) for i in range(d) for j in range(i, d)]) \
            if K_NN > 1 + d + d * (d + 1) // 2 else D
        coef, *_ = np.linalg.lstsq(Q, yy[idx], rcond=None)
        G[r] = coef[1:1 + d]
    A = np.c_[G, -Y]
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-300)
    _, sv, Vt = np.linalg.svd(A, full_matrices=False)
    rel = sv / sv[0]
    r = int(np.sum(rel < SV_TOL))
    info = {"sv_rel": [float(f"{v:.2e}") for v in rel], "n_sym": r}
    if r == 0:
        return None, info
    N = Vt[-r:]                                   # (r, d+1) basis of symmetries
    # reduced row-echelon form, pivoting on the largest input-column entry (robust to small noise)
    R = N.copy(); piv = []
    for i in range(r):
        cand = [j for j in range(d) if j not in piv]
        j = max(cand, key=lambda c: abs(R[i, c]))
        R[i] /= R[i, j]
        for k in range(r):
            if k != i:
                R[k] -= R[k, j] * R[i]
        piv.append(j)
    R[np.abs(R) < 1e-3] = 0.0
    Sb = np.array([[_snap(v) for v in row] for row in R], dtype=object)
    S = np.array([[float(v) for v in row[:d]] for row in Sb]); b = np.array([float(row[d]) for row in Sb])
    resid = float(np.max(np.abs(G @ S.T - Y[:, None] * b[None, :])) / (np.max(np.abs(Y)) + 1e-300))
    info.update(S=[[str(v) for v in row[:d]] for row in Sb], b=[str(row[d]) for row in Sb], snap_resid=resid)
    return (Sb, piv), info


def groups_from_symmetries(Sb, d):
    """Return prefactor exponents m (length d) and invariant exponent vectors (k x d), all rational."""
    S = sp.Matrix([[sp.Rational(v.numerator, v.denominator) for v in row[:d]] for row in Sb])
    b = sp.Matrix([sp.Rational(row[d].numerator, row[d].denominator) for row in Sb])
    inv = [list(v) for v in S.nullspace()]
    # integer, small entries
    out = []
    for v in inv:
        den = sp.ilcm(*[sp.fraction(x)[1] for x in v])
        w = [int(x * den) for x in v]
        g = int(np.gcd.reduce([abs(x) for x in w if x != 0])) or 1
        out.append([x // g for x in w])
    # prefactor: particular solution of S m = b (least-norm rational)
    sol, params = S.gauss_jordan_solve(b)
    sol = sol.subs({p: 0 for p in params})
    m = [sp.nsimplify(v) for v in sol]
    return m, out


def reduce_problem(X, y, names, seed=0):
    X = np.asarray(X, float); y = np.asarray(y, float).ravel()
    if np.any(X <= 0):
        return None, {"decision": "nonpositive_inputs"}
    res, info = find_symmetries(X, y, seed)
    if res is None:
        return None, dict(info, decision="no_symmetry")
    Sb, _ = res
    d = X.shape[1]
    m, inv = groups_from_symmetries(Sb, d)
    if not inv or len(inv) >= d:
        return None, dict(info, decision="no_reduction")
    sy = [sp.Symbol(nm) for nm in names]
    M_expr = sp.Mul(*[s ** e for s, e in zip(sy, m) if e != 0])
    pis = [sp.Mul(*[s ** e for s, e in zip(sy, a) if e != 0]) for a in inv]
    L = np.log(X)
    Mv = np.exp(L @ np.array([float(e) for e in m]))
    P = np.exp(L @ np.array(inv, float).T)
    info.update(decision="reduced", prefactor=str(M_expr), groups=[str(p) for p in pis])
    return {"M_expr": M_expr, "pis": pis, "Mv": Mv, "P": P}, info


def sqrt_form(R, gsyms, Gvals, tvals):
    """Readable root form of sqrt(R) (R rational in the groups), checked on the data.
    Signs of N and D (R = N/D) are normalised so that N > 0 on all rows; then sqrt(N/D) = N/sqrt(N*D),
    perfect-square factors of N*D are taken out of the root, and N is cancelled against them.
    If N or D changes sign on the data, sqrt(R) is returned unchanged. The overall sign is fixed on the data."""
    R = sp.together(sp.nsimplify(R, rational=True, tolerance=1e-9))
    N, D = sp.fraction(R)

    def vals(e):
        f = sp.lambdify(gsyms, e, "numpy")
        return np.broadcast_to(np.asarray(f(*Gvals.T), float), (len(tvals),))

    Nv = vals(N)
    if np.all(Nv < 0):
        N, D, Nv = -N, -D, -Nv
    if not np.all(Nv > 0):
        expr = sp.sqrt(R)
    else:
        coeff, facs = sp.factor_list(sp.expand(N * D))
        out_f, in_f = sp.Integer(1), sp.Integer(coeff)
        for f, e in facs:
            out_f *= f ** (e // 2)
            if e % 2:
                in_f *= f ** (e % 2)
        expr = sp.cancel(N / out_f) / sp.sqrt(sp.expand(in_f))
    v = vals(expr)
    s = np.sign(np.median(v * tvals))
    return -expr if s < 0 else expr
