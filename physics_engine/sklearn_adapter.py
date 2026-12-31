"""scikit-learn compatible wrapper around PIR's discover_law, for SRBench.

discover_law(csv_path, target_var, ...) reads a CSV, treats every non-target
column as a candidate variable, and returns (best_expr, val_error, significant)
where best_expr is a sympy expression in terms of the CSV's column names.
This wrapper bridges SRBench's ndarray fit/predict interface to that.

Optional fallback gates (new in 3.6, OFF by default, so the default behaviour
is unchanged from 3.5). With gates="all" (or a tuple of names), after the
engine's fit the regressor tries, in order, stopping at the first accepted:

  "rational"  y = P(x)/Q(x), low-degree polynomials   -- accepted only if EXACT
  "exp"       y = C*exp(sum of monomials)              -- accepted only if EXACT
  "noisy"     y = C*prod x_j**(p/q), noise-tolerant     -- accepted only if its
              training MSE is <= the engine's training MSE

"EXACT" means max|y_hat - y| / max|y| < 1e-6 for the model string parsed back
from text. A gate model replaces the engine's model only when it passes; any
error inside a gate keeps the engine's model. `gate_info_` records what each
gate did. Thresholds are fixed a priori (see each gate module's docstring).

Safeguard (new in 3.7, OFF by default). With safeguard=True, after the engine
and the gates, the final formula is compared with two honest baselines, a
linear model (ridge regression) and the mean of y. Rule, fixed a priori
(pir37 plan, section 4.2):

  1. If the formula's R^2 on the training rows is >= 0.999, keep it.
  2. R^2(formula): in-sample on the training rows (optimistic for PIR).
  3. R^2(linear): 5-fold cross-validated, RidgeCV on standardized inputs,
     alphas 10^-6 ... 10^3 (honest).
  4. If both are < 0, return the mean of y.
  5. Else if R^2(linear) > R^2(formula) + 0.05, return the linear model,
     refitted on all training rows and written in the original variables.
  6. Otherwise keep the formula. Any error inside the safeguard keeps it.
At most 20,000 training rows (seeded sample) are used for the comparison.
`gate_info_["safeguard"]` records the scores and the decision, and
`final_source_` becomes "linear_fallback" or "mean_fallback" when it acts.

Separability (new in 3.8, OFF by default). With separability=True, if the engine's
model is not exact, PIR looks for a split of the inputs with y = g(A) * h(B), solves g and h
separately and accepts the product only if it reproduces the training data EXACTLY
(max scaled error < 1e-6) and beats the engine. It runs before the gates; rules in
physics_engine/discovery/separability/stage.py. `gate_info_["separability"]` records it.
Since 3.9, a second (late) separability pass runs after the gates when nothing is exact
yet, with extra extraction solvers (rules R5-R8 in stage.py); `gate_info_["separability_late"]`
records it.

Noise-tolerant stage (3.10, OFF by default): noise_tolerant=True; rules V1-V9 in
physics_engine/discovery/noise_tolerant/stage.py.

Composition and readable forms (3.11, OFF by default). With composition=True: (W2) a composition
family y = C*M(A)*g(k*u) (physics_engine/discovery/noise_tolerant/vcomp.py) is tried exactly after
the late separability pass when nothing is exact, and as a fourth family inside the noise-tolerant
stage; (W1) an exact final model is rewritten, if possible, in an equivalent form that SRBench's
scorer can verify without positivity assumptions (physics_engine/discovery/readable.py), checked
numerically against the model on the training rows.

Column names (3.7): a column whose name is not a valid Python identifier
(e.g. "inv-nodes") gets a safe name ("inv_nodes") in the model string, so the
formula can always be parsed back. Valid names are never changed.
"""
import keyword
import re
import os
import time
import tempfile

import numpy as np
import pandas as pd
import sympy as sp
from sklearn.base import BaseEstimator, RegressorMixin

from physics_engine.discovery.symbolic_search import discover_law

# Internal target column name, unlikely to collide with real feature names.
_TARGET_COL = "pir_target__"
_GATE_ORDER = ("rational", "exp", "noisy")

# Safeguard constants (3.7), fixed a priori -- see module docstring.
SAFE_KEEP_R2 = 0.999
SAFE_MARGIN = 0.05
SAFE_FOLDS = 5
SAFE_ALPHAS = tuple(10.0 ** k for k in range(-6, 4))
SAFE_MAX_ROWS = 20_000


def _safe_names(names):
    """Valid, unique identifiers; names that already are valid are unchanged."""
    out, used = [], set()
    for n in names:
        s = str(n)
        if not s.isidentifier() or keyword.iskeyword(s):
            s = re.sub(r"\W", "_", s)
            if not s or s[0].isdigit() or keyword.iskeyword(s):
                s = "x_" + s
        base, k = s, 1
        while s in used:
            s, k = f"{base}_{k}", k + 1
        used.add(s)
        out.append(s)
    return out


_DG_ACTIVE = [False]   # recursion guard for the dimensionless-groups stage


class PIRRegressor(BaseEstimator, RegressorMixin):
    def __init__(
        self,
        enforce_dimensions=True,
        use_ransac=True,
        use_residual=True,
        use_sparse=True,
        use_ot_loss=False,
        alpha=0.7,
        beta=0.3,
        allowed_powers=None,
        unary_functions=None,
        include_pairwise_products=True,
        add_physics_features=False,
        max_basis_terms=5,
        lambda_penalty=0.01,
        random_state=42,
        max_train_rows=800,
        max_time=None,
        gates=None,
        safeguard=False,
        separability=False,
        noise_tolerant=False,
        composition=False,
        sum_terms=False,
        dim_groups=False,
        root_merge=False,
        comp_nondegenerate=False,
        noisy_sums=False,
        noisy_groups=False,
    ):

        self.enforce_dimensions = enforce_dimensions
        self.use_ransac = use_ransac
        self.use_residual = use_residual
        self.use_sparse = use_sparse
        self.use_ot_loss = use_ot_loss
        self.alpha = alpha
        self.beta = beta
        self.allowed_powers = allowed_powers
        self.unary_functions = unary_functions
        self.include_pairwise_products = include_pairwise_products
        self.add_physics_features = add_physics_features
        self.max_basis_terms = max_basis_terms
        self.lambda_penalty = lambda_penalty
        self.random_state = random_state
        self.max_train_rows = max_train_rows
        self.max_time = max_time
        self.gates = gates
        self.safeguard = safeguard
        self.separability = separability
        self.noise_tolerant = noise_tolerant
        self.composition = composition
        self.sum_terms = sum_terms        # 3.12: sum of 2-4 monomials (exact use)
        self.dim_groups = dim_groups      # 3.12: dimensionless groups from data (exact use)
        self.root_merge = root_merge      # 3.12: merge square-root factors in the output (form only)
        self.comp_nondegenerate = comp_nondegenerate   # 3.12: non-degeneracy test for noisy composition
        self.noisy_sums = noisy_sums      # 3.13 prototype: sums of monomials on noisy data (stage-V family)
        self.noisy_groups = noisy_groups  # 3.13 prototype: dimensionless groups on noisy data (stage-V family)

    def _gate_list(self):
        g = self.gates
        if g is None or g is False or g == ():
            return ()
        if g == "all" or g is True:
            return _GATE_ORDER
        g = (g,) if isinstance(g, str) else tuple(g)
        bad = [x for x in g if x not in _GATE_ORDER]
        if bad:
            raise ValueError(f"unknown gates {bad}; choose from {_GATE_ORDER} or 'all'")
        return tuple(x for x in _GATE_ORDER if x in g)  # always in the fixed order

    def fit(self, X, y):
        gates = self._gate_list()  # validate before the (slow) engine fit
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = _safe_names(X.columns)
            X_df = X.copy()
            X_df.columns = self.feature_names_
        else:
            X = np.asarray(X)
            self.feature_names_ = [f"x_{i}" for i in range(X.shape[1])]
            X_df = pd.DataFrame(X, columns=self.feature_names_)

        X_df[_TARGET_COL] = np.asarray(y, dtype=float)

        if self.max_train_rows and len(X_df) > self.max_train_rows:
            X_df = X_df.sample(
                n=self.max_train_rows,
                random_state=self.random_state,
            ).reset_index(drop=True)

        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, newline=""
        )
        try:
            X_df.to_csv(tmp.name, index=False)
            tmp.close()
            result = discover_law(
                tmp.name,
                _TARGET_COL,
                enforce_dimensions=self.enforce_dimensions,
                use_ransac=self.use_ransac,
                use_residual=self.use_residual,
                use_sparse=self.use_sparse,
                use_ot_loss=self.use_ot_loss,
                alpha=self.alpha,
                beta=self.beta,
                allowed_powers=self.allowed_powers,
                unary_functions=self.unary_functions,
                include_pairwise_products=self.include_pairwise_products,
                add_physics_features=self.add_physics_features,
                max_basis_terms=self.max_basis_terms,
                lambda_penalty=self.lambda_penalty,
                random_state=self.random_state,
                return_metadata=False,
            )
        finally:
            os.unlink(tmp.name)

        best_expr = result[0] if isinstance(result, tuple) else result
        if best_expr is None:
            best_expr = sp.Integer(0)

        self.expr_ = sp.sympify(best_expr)
        self.symbols_ = [sp.Symbol(n) for n in self.feature_names_]
        self._fn = sp.lambdify(self.symbols_, self.expr_, modules="numpy")
        self.final_source_ = "engine"
        self.gate_info_ = {"gates": list(gates), "decision": "gates_off" if not gates else None}
        if self.separability:
            try:
                self._run_separability(X, y)
            except Exception as e:  # separability must never break the engine's result
                self.gate_info_["separability"] = {"error": f"{type(e).__name__}: {e}"}
        if gates:
            try:
                self._run_gates(X, y, gates)
            except Exception as e:  # a gate must never break the engine's result
                self.gate_info_["error"] = f"{type(e).__name__}: {e}"
        if self.separability:
            # 3.9 prototype (C): late pass with the transformed-sum solvers, only if nothing so far
            # is exact; runs after the gates so that a clean rational form is never displaced
            from physics_engine.discovery.separability import exact as _sep_exact
            first = self.gate_info_.get("separability")
            try:
                _sep_exact.ENABLE_TRANSFORMED = True
                self._run_separability(X, y)
            except Exception as e:
                self.gate_info_["separability_late"] = {"error": f"{type(e).__name__}: {e}"}
            finally:
                _sep_exact.ENABLE_TRANSFORMED = False
            late = self.gate_info_.get("separability")
            if late is not first and self.final_source_ == "separability" and np.all(np.asarray(X, dtype=float) > 0):
                # readable form for the late pass: merge roots of positive factors
                # (sqrt(G)*sqrt(m1 + m2) -> sqrt(G*(m1 + m2))), kept only if it re-verifies
                try:
                    merged = sp.powsimp(self.expr_, force=True)
                    fn_m = sp.lambdify(self.symbols_, merged, modules="numpy")
                    Xv = np.asarray(X, dtype=float); yv = np.asarray(y, dtype=float).ravel()
                    if float(np.max(np.abs(self._eval(fn_m, Xv, len(yv)) - yv)) / np.max(np.abs(yv))) < 1e-6:
                        self.expr_, self._fn = merged, fn_m
                except Exception:
                    pass
            if late is not first:
                self.gate_info_["separability_late"] = late
                self.gate_info_["separability"] = first
        if self.composition:
            # 3.11 (W2, exact use): composition forms, only if nothing so far is exact
            try:
                _t_stage = time.time()
                try:
                    self._run_composition(X, y)
                finally:
                    self.gate_info_.setdefault("stage_secs", {})["composition"] = round(time.time() - _t_stage, 2)
            except Exception as e:  # must never break the result
                self.gate_info_["composition"] = {"error": f"{type(e).__name__}: {e}"}
        if self.sum_terms:
            # 3.12 prototype (off by default): sum of 2-4 monomials (of y or y**2), exact use only
            try:
                _t_stage = time.time()
                try:
                    self._run_sum_terms(X, y)
                finally:
                    self.gate_info_.setdefault("stage_secs", {})["sum_terms"] = round(time.time() - _t_stage, 2)
            except Exception as e:  # must never break the result
                self.gate_info_["sum_terms"] = {"error": f"{type(e).__name__}: {e}"}
        if self.dim_groups and not _DG_ACTIVE[0]:
            # 3.12 prototype (off by default): dimensionless groups from data, reduced fit, exact use only
            try:
                _t_stage = time.time()
                try:
                    self._run_dim_groups(X, y)
                finally:
                    self.gate_info_.setdefault("stage_secs", {})["dim_groups"] = round(time.time() - _t_stage, 2)
            except Exception as e:  # must never break the result
                self.gate_info_["dim_groups"] = {"error": f"{type(e).__name__}: {e}"}
        if self.noise_tolerant:
            # 3.10 (V): validated, noise-tolerant forms, only if nothing so far is exact
            try:
                _t_stage = time.time()
                try:
                    self._run_noise_tolerant(X, y)
                finally:
                    self.gate_info_.setdefault("stage_secs", {})["noise_tolerant"] = round(time.time() - _t_stage, 2)
            except Exception as e:  # must never break the result
                self.gate_info_["noise_tolerant"] = {"error": f"{type(e).__name__}: {e}"}
        if self.safeguard:
            try:
                _t_stage = time.time()
                try:
                    self._run_safeguard(X, y)
                finally:
                    self.gate_info_.setdefault("stage_secs", {})["safeguard"] = round(time.time() - _t_stage, 2)
            except Exception as e:  # the safeguard must never break the result
                self.gate_info_["safeguard"] = {"error": f"{type(e).__name__}: {e}"}
        if self.composition:
            # 3.11 (W1): a readable, verifiable form for an exact final model (same law, rewritten)
            try:
                self._run_readable(X, y)
            except Exception as e:
                self.gate_info_["readable"] = {"error": f"{type(e).__name__}: {e}"}
        if self.root_merge:
            # 3.12 prototype (off by default): merge square-root factors into one root (same law)
            try:
                self._run_rootmerge(X, y)
            except Exception as e:
                self.gate_info_["rootmerge"] = {"error": f"{type(e).__name__}: {e}"}
        if gates or self.safeguard or self.separability or self.noise_tolerant or self.composition:
            self.gate_info_["final_source"] = self.final_source_
        return self

    def _run_rootmerge(self, X, y):
        """Rewrite c*sqrt(a)*sqrt(b)/sqrt(d) as c*sqrt(a*b/d) (factors with exponent +-1/2 only).
        Adopted only if predictions on all training rows agree to 1e-9 relative (inputs positive)."""
        half = sp.Rational(1, 2)

        def merge(e):
            if e.is_Atom:
                return e
            e = e.func(*[merge(a) for a in e.args])
            if not e.is_Mul:
                return e
            roots = [a for a in e.args if a.is_Pow and a.exp in (half, -half)]
            if len(roots) < 2:
                return e
            rest = [a for a in e.args if a not in roots]
            inner = sp.Mul(*[a.base if a.exp == half else 1 / a.base for a in roots])
            return sp.Mul(*rest) * sp.Pow(inner, half, evaluate=False)

        new = merge(self.expr_)
        if new == self.expr_ or str(new) == str(self.expr_):
            self.gate_info_["rootmerge"] = {"decision": "unchanged"}
            return
        Xv = np.asarray(X, dtype=float)
        n = Xv.shape[0]
        fn = sp.lambdify(self.symbols_, new, modules="numpy")
        a, b = self._eval(self._fn, Xv, n), self._eval(fn, Xv, n)
        scale = float(max(np.max(np.abs(a)), 1e-300))
        if not (np.all(np.isfinite(b)) and float(np.max(np.abs(a - b))) <= 1e-9 * scale):
            self.gate_info_["rootmerge"] = {"decision": "rejected_not_identical", "to": str(new)}
            return
        self.gate_info_["rootmerge"] = {"decision": "rewritten", "from": str(self.expr_), "to": str(new)}
        self.expr_, self._fn = new, fn

    # ----------------------------------------------------------- separability
    def _run_separability(self, X, y):
        from physics_engine.discovery.separability.stage import run_separability

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        scale = float(max(np.max(np.abs(yv)), 1e-300))
        base = self._eval(self._fn, Xv, len(yv))
        base_err = float(np.max(np.abs(base - yv)) / scale)
        if not np.isfinite(base_err):
            base_err = float("inf")
        X_df = pd.DataFrame(Xv, columns=self.feature_names_)
        txt, factors, info = run_separability(X_df, yv, base_err)
        self.gate_info_["separability"] = info
        if txt is None:
            return
        # 3.9 prototype: prefer the verified model string (exact Float literals); the factors may
        # print with fewer digits than they hold, which made a correct product fail the recheck
        try:
            expr = sp.sympify(txt, locals={str(s): s for s in self.symbols_}) if info.get("string_verified") else sp.Mul(*factors)
        except Exception:
            expr = sp.Mul(*factors)
        fn = sp.lambdify(self.symbols_, expr, modules="numpy")
        if float(np.max(np.abs(self._eval(fn, Xv, len(yv)) - yv)) / scale) >= 1e-6:
            info["decision"] = "rejected_on_recheck"
            return
        self.expr_, self._fn, self.final_source_ = sp.sympify(txt, locals={str(s): s for s in self.symbols_}), fn, "separability"

    # ---------------------------------------------------------- noise-tolerant
    def _run_noise_tolerant(self, X, y):
        from physics_engine.discovery.noise_tolerant.stage import run_noise_tolerant

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        cur = self._eval(self._fn, Xv, len(yv))
        extra = []
        if self.noisy_sums:
            from physics_engine.discovery.noise_tolerant.vsum import v_sum
            extra.append(("sum", v_sum))
        if self.noisy_groups and not _DG_ACTIVE[0]:
            from physics_engine.discovery.noise_tolerant.vdim import v_dim
            extra.append(("dim", lambda X_, y_, n_, seed=0: v_dim(X_, y_, n_, self._noisy_inner_fit, seed=seed)))
        txt, info = run_noise_tolerant(Xv, yv, self.feature_names_, cur, seed=0, composition=self.composition,
                                       comp_nondegenerate=self.comp_nondegenerate, extra_families=extra)
        self.gate_info_["noise_tolerant"] = info
        if txt is None:
            return
        expr = sp.sympify(txt, locals={str(s): s for s in self.symbols_})
        fn = sp.lambdify(self.symbols_, expr, modules="numpy")
        pred = self._eval(fn, Xv, len(yv))
        if not np.all(np.isfinite(pred)):
            info["decision"] = "rejected_nonfinite"
            return
        self.expr_, self._fn, self.final_source_ = expr, fn, "noise_tolerant"

    def _noisy_inner_fit(self, P, t, gnames):
        """3.13 prototype (T2n): fit a reduced problem with this regressor's settings, noisy stages on,
        no groups (no recursion), no safeguard. Returns a sympy expression in Symbol(gnames)."""
        params = dict(self.get_params(), noise_tolerant=True, safeguard=False, dim_groups=False, noisy_groups=False)
        _DG_ACTIVE[0] = True
        try:
            inner = PIRRegressor(**params).fit(pd.DataFrame(P, columns=gnames), t)
        finally:
            _DG_ACTIVE[0] = False
        return inner.expr_.subs({s: sp.Symbol(g) for s, g in zip(inner.symbols_, gnames)})

    # ------------------------------------------------------- composition (3.11)
    def _run_composition(self, X, y):
        from physics_engine.discovery.noise_tolerant.vcomp import comp_exact, EXACT_TOL

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        n = len(yv)
        scale = float(max(np.max(np.abs(yv)), 1e-300))
        cur_err = float(np.max(np.abs(self._eval(self._fn, Xv, n) - yv)) / scale)
        if np.isfinite(cur_err) and cur_err < EXACT_TOL:
            self.gate_info_["composition"] = {"decision": "current_exact"}
            return
        if n < 2000:   # same minimum-data rule as V9
            self.gate_info_["composition"] = {"decision": "too_few_rows"}
            return
        res, info = comp_exact(Xv, yv, self.feature_names_, seed=0)
        self.gate_info_["composition"] = info
        if res is None:
            return
        expr, fn = self._parse(res["expr"])
        err = float(np.max(np.abs(self._eval(fn, Xv, n) - yv)) / scale)
        info["string_err_scaled"] = err
        if np.isfinite(err) and err < EXACT_TOL and err < cur_err:
            self._adopt(expr, fn, "composition")
        else:
            info["decision"] = "rejected_on_recheck"

    # ------------------------------------------------------- sum of terms (3.12 prototype)
    def _run_sum_terms(self, X, y):
        from physics_engine.discovery.sum_terms import som_exact, EXACT_TOL

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        n = len(yv)
        scale = float(max(np.max(np.abs(yv)), 1e-300))
        cur_err = float(np.max(np.abs(self._eval(self._fn, Xv, n) - yv)) / scale)
        if np.isfinite(cur_err) and cur_err < EXACT_TOL:
            self.gate_info_["sum_terms"] = {"decision": "current_exact"}
            return
        if n < 2000:   # same minimum-data rule as V9
            self.gate_info_["sum_terms"] = {"decision": "too_few_rows"}
            return
        txt, info = som_exact(Xv, yv, self.feature_names_, seed=0)
        self.gate_info_["sum_terms"] = info
        if txt is None:
            return
        expr, fn = self._parse(txt)
        err = float(np.max(np.abs(self._eval(fn, Xv, n) - yv)) / scale)
        info["string_err_scaled"] = err
        if np.isfinite(err) and err < EXACT_TOL and err < cur_err:
            self._adopt(expr, fn, "sum_terms")
        else:
            info["decision"] = "rejected_on_recheck"

    # ------------------------------------------------------- dimensionless groups (3.12 prototype)
    def _run_dim_groups(self, X, y):
        from itertools import product as _prod
        from physics_engine.discovery.dim_groups import reduce_problem, sqrt_form

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        n = len(yv)
        scale = float(max(np.max(np.abs(yv)), 1e-300))
        cur_err = float(np.max(np.abs(self._eval(self._fn, Xv, n) - yv)) / scale)
        info = {}
        self.gate_info_["dim_groups"] = info
        if np.isfinite(cur_err) and cur_err < 1e-6:
            info["decision"] = "current_exact"; return
        if n < 2000:
            info["decision"] = "too_few_rows"; return
        red, rinfo = reduce_problem(Xv, yv, self.feature_names_, seed=0)
        info.update({k: v for k, v in rinfo.items() if k in ("decision", "n_sym", "prefactor", "groups", "snap_resid")})
        if red is None:
            return
        k = len(red["pis"])
        if k > 3:
            info["decision"] = "too_many_groups"; return
        gs = [sp.Symbol(f"g{i + 1}") for i in range(k)]
        names = [str(g) for g in gs]
        base_t = yv / red["Mv"]
        tried = []
        params = dict(self.get_params(), noise_tolerant=False, safeguard=False)   # exact use only: skip slow noisy stages
        for flips in _prod((False, True), repeat=k):          # fixed order: original orientation first
            P = red["P"].copy(); pis = list(red["pis"])
            for i, fl in enumerate(flips):
                if fl:
                    P[:, i] = 1.0 / P[:, i]; pis[i] = 1 / pis[i]
            for target in ("y", "y**2"):
                t = base_t if target == "y" else base_t ** 2
                inner = type(self)(**params)
                _DG_ACTIVE[0] = True
                try:
                    inner.fit(pd.DataFrame(P, columns=names), t)
                finally:
                    _DG_ACTIVE[0] = False
                t_err = float(np.max(np.abs(inner.predict(pd.DataFrame(P, columns=names)) - t)) /
                              max(float(np.max(np.abs(t))), 1e-300))
                tried.append({"flips": [int(f) for f in flips], "target": target, "src": inner.final_source_,
                              "err": t_err})
                if not (np.isfinite(t_err) and t_err < 1e-6):
                    continue
                f = inner.expr_.subs({s: g for s, g in zip(inner.symbols_, gs)})
                if target == "y**2":
                    f = sqrt_form(f, gs, P, base_t)
                full = red["M_expr"] * f.subs({g: p for g, p in zip(gs, pis)})
                expr, fn = self._parse(str(full))
                err = float(np.max(np.abs(self._eval(fn, Xv, n) - yv)) / scale)
                tried[-1]["full_err"] = err
                if np.isfinite(err) and err < 1e-6 and err < cur_err:
                    info.update(decision="exact", flips=[int(x) for x in flips], target=target, tried=tried)
                    self._adopt(expr, fn, "dim_groups")
                    return
        info.update(decision="none_exact", tried=tried)

    def _run_readable(self, X, y):
        from physics_engine.discovery.readable import readable_exact
        from physics_engine.discovery.noise_tolerant.vcomp import EXACT_TOL

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        n = len(yv)
        scale = float(max(np.max(np.abs(yv)), 1e-300))
        err = float(np.max(np.abs(self._eval(self._fn, Xv, n) - yv)) / scale)
        if not (np.isfinite(err) and err < EXACT_TOL):
            self.gate_info_["readable"] = {"decision": "not_exact"}
            return
        new = readable_exact(self.expr_, self.symbols_, Xv, yv)
        if new is None:
            self.gate_info_["readable"] = {"decision": "unchanged"}
            return
        self.gate_info_["readable"] = {"decision": "rewritten", "from": str(self.expr_), "to": str(new)}
        self.expr_, self._fn = new, sp.lambdify(self.symbols_, new, modules="numpy")

    # -------------------------------------------------------------- safeguard
    def _run_safeguard(self, X, y):
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import KFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        info = {"rule": f"keep>={SAFE_KEEP_R2}, margin {SAFE_MARGIN}, {SAFE_FOLDS}-fold RidgeCV"}
        self.gate_info_["safeguard"] = info
        if len(yv) > SAFE_MAX_ROWS:
            idx = np.random.default_rng(self.random_state).choice(len(yv), SAFE_MAX_ROWS, replace=False)
            Xv, yv = Xv[idx], yv[idx]
        n = len(yv)
        var = float(np.var(yv))
        if n < 2 * SAFE_FOLDS or var == 0:
            info["decision"] = "skipped_too_few_rows_or_constant_y"
            return
        pred = self._eval(self._fn, Xv, n)
        r2_f = 1.0 - float(np.mean((pred - yv) ** 2)) / var
        if not np.isfinite(r2_f):
            r2_f = -np.inf
        info["r2_formula_train"] = r2_f
        if r2_f >= SAFE_KEEP_R2:
            info["decision"] = "kept_near_exact"
            return

        def ridge():
            return make_pipeline(StandardScaler(), RidgeCV(alphas=SAFE_ALPHAS))

        cv = KFold(SAFE_FOLDS, shuffle=True, random_state=self.random_state)
        r2_lin = float(np.mean(cross_val_score(ridge(), Xv, yv, cv=cv, scoring="r2")))
        info["r2_linear_cv"] = r2_lin

        if r2_lin < 0 and r2_f < 0:
            mean = float(np.mean(np.asarray(y, dtype=float)))
            expr = sp.Float(mean)
            self._adopt(expr, sp.lambdify(self.symbols_, expr, modules="numpy"), "mean_fallback")
            info["decision"] = "mean_fallback"
            return
        if r2_lin > r2_f + SAFE_MARGIN:
            Xa = np.asarray(X, dtype=float)
            ya = np.asarray(y, dtype=float).ravel()
            pipe = ridge().fit(Xa, ya)
            sc, rg = pipe.named_steps["standardscaler"], pipe.named_steps["ridgecv"]
            scale = np.where(sc.scale_ == 0, 1.0, sc.scale_)
            w = rg.coef_ / scale
            b = float(rg.intercept_ - np.sum(w * sc.mean_))
            expr = sp.Float(b) + sum(sp.Float(float(wi)) * s for wi, s in zip(w, self.symbols_) if wi != 0)
            self._adopt(expr, sp.lambdify(self.symbols_, expr, modules="numpy"), "linear_fallback")
            info["decision"] = "linear_fallback"
            info["ridge_alpha"] = float(rg.alpha_)
            return
        info["decision"] = "kept_formula"

    # ------------------------------------------------------------------ gates
    def _parse(self, expr_str):
        syms = {n: sp.Symbol(n) for n in self.feature_names_}
        expr = sp.sympify(expr_str, locals=syms)
        fn = sp.lambdify([syms[n] for n in self.feature_names_], expr, modules="numpy")
        return expr, fn

    @staticmethod
    def _eval(fn, Xv, n):
        with np.errstate(all="ignore"):
            return np.broadcast_to(np.asarray(fn(*Xv.T), dtype=float), (n,))

    def _adopt(self, expr, fn, source):
        self.expr_, self._fn, self.final_source_ = expr, fn, source

    def _run_gates(self, X, y, gates):
        from physics_engine.discovery.rational_gate import EXACT_TOL

        info = self.gate_info_
        names = self.feature_names_
        Xv = np.asarray(X, dtype=float)
        yv = np.asarray(y, dtype=float).ravel()
        n = len(yv)
        scale = float(max(np.max(np.abs(yv)), 1e-300))
        base = self._eval(self._fn, Xv, n)
        base_err = float(np.max(np.abs(base - yv)) / scale)
        base_mse = float(np.mean((base - yv) ** 2))
        if not np.isfinite(base_err):
            base_err, base_mse = float("inf"), float("inf")
        info["engine_err_scaled"] = base_err
        if base_err < EXACT_TOL:
            info["decision"] = "engine_exact"
            return

        def exact_ok(res, tag):
            info[f"{tag}_expr"] = res["expr"]
            if not res.get("exact"):
                info[tag] = "not_exact"
                return False
            expr, fn = self._parse(res["expr"])
            err = float(np.max(np.abs(self._eval(fn, Xv, n) - yv)) / scale)
            info[f"{tag}_string_err_scaled"] = err
            if np.isfinite(err) and err < EXACT_TOL and err < base_err:
                self._adopt(expr, fn, tag)
                return True
            info[tag] = "rejected_not_better"
            return False

        if "rational" in gates:
            from physics_engine.discovery.rational_gate import rational_gate
            res = rational_gate(Xv, yv, names)
            if res is None:
                info["rational"] = "no_form"
            elif exact_ok(res, "rational"):
                info["decision"] = "rational_accepted"
                return

        if "exp" in gates:
            from physics_engine.discovery.exp_gate import exp_gate
            res = exp_gate(Xv, yv, names)
            if res is None:
                info["exp"] = "no_form"
            elif exact_ok(res, "exp"):
                info["decision"] = "exp_accepted"
                return

        if "noisy" in gates:
            from physics_engine.discovery.noisy_gate import noisy_power_gate
            res = noisy_power_gate(Xv, yv, names)
            if res is None:
                info["noisy"] = "no_form"
            else:
                info["noisy_expr"] = res["expr"]
                expr, fn = self._parse(res["expr"])
                mse = float(np.mean((self._eval(fn, Xv, n) - yv) ** 2))
                info["noisy_train_mse"], info["engine_train_mse"] = mse, base_mse
                if np.isfinite(mse) and (not np.isfinite(base_mse) or mse <= base_mse):
                    self._adopt(expr, fn, "noisy")
                    info["decision"] = "noisy_accepted"
                    return
                info["noisy"] = "rejected_not_better"
        info["decision"] = "engine_kept"

    # -------------------------------------------------------------- interface
    def model(self):
        return str(self.expr_)

    def predict(self, X):
        X = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        cols = [X[:, i] for i in range(X.shape[1])]
        out = np.asarray(self._fn(*cols), dtype=float)
        if out.ndim == 0:
            out = np.full(X.shape[0], float(out))
        return out
