"""3.13 prototype (T2n): dimensionless groups on noisy data, as a stage-V family.

Symmetries of the data from one smooth global fit (polynomial of degree DEG_SMALL in standardized log
inputs, DEG_LARGE if more than 4 inputs) and its analytic gradients at anchor rows; the number of
symmetries is set by the largest gap (ratio >= GAP) between successive singular values. Groups and the
prefactor monomial M as in dim_groups (T2). The reduced problems y/M = f(groups) and (y/M)**2 are fitted
by `inner_fit` (the engine with the noisy stages on); a root is written in a sign-aware readable form
(_rootform.signed_root) or the candidate is dropped; the back-substituted law is judged on the stage-V
held-out rows and accepted only if its held-out MSE is at most (1 + LOF) times the flexible reference.
Inputs must be positive; at most MAX_GROUPS groups.
"""
import numpy as np
import sympy as sp

from physics_engine.discovery.dim_groups import _snap, groups_from_symmetries
from physics_engine.discovery.noise_tolerant._rootform import signed_root
from physics_engine.discovery.noise_tolerant._symsmooth import sym_svd

GAP, DEG_SMALL, DEG_LARGE, ZERO, MAX_GROUPS, LOF = 8.0, 5, 4, 2e-2, 3, 0.05


def symmetries(X, y):
    d = X.shape[1]
    rel, Vt, _ = sym_svd(X, y, deg=DEG_SMALL if d <= 4 else DEG_LARGE)
    ratios = rel[:-1] / np.maximum(rel[1:], 1e-300)
    cand = [k for k in range(1, len(rel)) if ratios[k - 1] >= GAP]
    info = {"sv_rel": [round(float(v), 6) for v in rel]}
    if not cand:
        return None, dict(info, n_sym=0)
    r = len(rel) - cand[-1]
    R = Vt[-r:].copy()
    piv = []
    for i in range(r):
        j = max([c for c in range(d) if c not in piv], key=lambda c: abs(R[i, c]))
        R[i] /= R[i, j]
        for k in range(r):
            if k != i:
                R[k] -= R[k, j] * R[i]
        piv.append(j)
    R[np.abs(R) < ZERO] = 0.0
    Sb = np.array([[_snap(v) for v in row] for row in R], dtype=object)
    return Sb, dict(info, n_sym=r)


def v_dim(X, y, names, inner_fit, seed=0):
    """inner_fit(P, t, group_names) -> sympy expression in sympy.Symbol(group_names) (or None)."""
    from physics_engine.discovery.noise_tolerant import stage as V
    from physics_engine.discovery.noise_tolerant.vcomp import _generic_ref

    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    sub = {}
    if np.any(X <= 0) or not np.all(np.isfinite(X)):
        sub["decision"] = "nonpositive_inputs"
        return None, sub
    d = X.shape[1]
    Sb, sinfo = symmetries(X, y)
    sub.update(sinfo)
    if Sb is None:
        sub["decision"] = "no_symmetry"
        return None, sub
    m, inv = groups_from_symmetries(Sb, d)
    if not inv or len(inv) >= d or len(inv) > MAX_GROUPS:
        sub["decision"] = "no_reduction"
        return None, sub
    sy = [sp.Symbol(n) for n in names]
    M = sp.Mul(*[s ** e for s, e in zip(sy, m) if e != 0])
    pis = [sp.Mul(*[s ** e for s, e in zip(sy, a) if e != 0]) for a in inv]
    L = np.log(X)
    Mv = np.exp(L @ np.array([float(e) for e in m]))
    P0 = np.exp(L @ np.array(inv, float).T)
    keep, tr, va = V._rows(len(y), seed)
    yk = y[keep]
    ref = _generic_ref(X[keep], yk, L[keep], tr, va)
    sub.update(M=str(M), groups=[str(p) for p in pis], ref_val_mse=ref)
    gn = [f"g{i + 1}" for i in range(len(pis))]
    gs = [sp.Symbol(g) for g in gn]
    best = None
    tried = []
    # Work limit (counted): a group that is a single input is never flipped (flipping it changes nothing the
    # engine cannot already do), and at most one group is flipped at a time.
    flippable = [i for i, a in enumerate(inv) if sum(1 for e in a if e != 0) > 1 or any(abs(float(e)) != 1 for e in a if e != 0)]
    orients = [tuple([False] * len(pis))] + [tuple(j == i for j in range(len(pis))) for i in flippable]
    sub["n_orientations"] = len(orients)
    for flips in orients:
        P, pp = P0.copy(), list(pis)
        for i, fl in enumerate(flips):
            if fl:
                P[:, i], pp[i] = 1 / P[:, i], 1 / pp[i]
        for target in ("y", "y**2"):
            t = y / Mv if target == "y" else (y / Mv) ** 2
            f = inner_fit(P, t, gn)
            if f is None:
                continue
            if target == "y**2":
                try:
                    f = signed_root(f, gs, [P[:, i] for i in range(len(gs))], y / Mv)
                except Exception:
                    f = None
                if f is None:
                    tried.append((flips, target, "no_root_form"))
                    continue
            full = M * f.subs({g: p for g, p in zip(gs, pp)})
            fn = sp.lambdify(sy, full, "numpy")
            with np.errstate(all="ignore"):
                pred = np.broadcast_to(np.asarray(fn(*[X[keep][:, i] for i in range(d)]), float), yk.shape)
            vm = float(np.mean((pred[va] - yk[va]) ** 2))
            tried.append((flips, target, round(vm, 12)))
            if np.isfinite(vm) and (best is None or vm < best[0]):
                best = (vm, full)

    sub["tried"] = [str(t) for t in tried]
    if best is None:
        sub["decision"] = "no_candidate"
        return None, sub
    if not best[0] <= ref * (1 + LOF):
        sub["decision"] = "lack_of_fit"
        return None, sub
    sub["decision"] = "accepted"
    return {"expr": str(best[1]), "val_mse": best[0]}, sub
