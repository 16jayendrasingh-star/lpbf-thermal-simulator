"""Pure NumPy/SciPy global Sobol UQ, Bayesian identifiability & constrained BO.

Zero external ML/BO packages required:
- Saltelli (2010) quasi-Monte Carlo Sobol sampling + Jansen (1999) S_i, S_Ti
  estimators with bootstrap 95% confidence intervals.
- Exact discrete 2D Bayesian posterior p(A, sigma | W_B, D_B) over the saved
  63-point transfer grid in docs/transfer.json.
- Matern 5/2 Gaussian Process surrogate (MLE via L-BFGS-B) with Gardner et al.
  (2014) Constrained Expected Improvement (EI * P_feasible) handling failed
  evaluations honestly via a separate feasibility GP.
"""

from math import pi, sqrt
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import qmc


def saltelli_design(n_base, bounds, seed=42):
    """Generate Saltelli (2010) A, B, and AB_i matrices scaled to ``bounds``.

    Returns ``(points, d)`` where ``points`` has shape ``((d + 2) * n_base, d)``.
    Blocks are stacked as ``[A; B; AB_0; AB_1; ...; AB_{d-1}]``.
    """
    bounds = np.asarray(bounds, dtype=float)
    d = len(bounds)
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    m = int(np.ceil(np.log2(max(n_base, 2))))
    raw = sampler.random_base2(m)[:n_base]
    lo, hi = bounds[:, 0], bounds[:, 1]
    A = lo + raw[:, :d] * (hi - lo)
    B = lo + raw[:, d:] * (hi - lo)
    blocks = [A, B]
    for i in range(d):
        ab = A.copy()
        ab[:, i] = B[:, i]
        blocks.append(ab)
    return np.vstack(blocks), d


def sobol_indices_jansen(y, n_base, d, n_boot=300, seed=42):
    """Compute Jansen (1999) first-order S_i and total-order S_Ti with 95% CIs."""
    y = np.asarray(y, dtype=float)
    if len(y) != (d + 2) * n_base:
        raise ValueError("Sample array length does not match Saltelli design")
    y_a = y[:n_base]
    y_b = y[n_base : 2 * n_base]
    y_ab = [y[(2 + i) * n_base : (3 + i) * n_base] for i in range(d)]

    def _calc(idx):
        ya = y_a[idx]
        yb = y_b[idx]
        var = float(np.var(np.r_[ya, yb], ddof=1))
        if var <= 0.0:
            return np.zeros(d), np.zeros(d)
        s1 = np.empty(d)
        st = np.empty(d)
        for i in range(d):
            yabi = y_ab[i][idx]
            s1[i] = 1.0 - float(np.mean((yb - yabi) ** 2)) / (2.0 * var)
            st[i] = float(np.mean((ya - yabi) ** 2)) / (2.0 * var)
        return s1, st

    full = np.arange(n_base)
    s1_hat, st_hat = _calc(full)
    rng = np.random.default_rng(seed)
    boot_s1 = np.empty((n_boot, d))
    boot_st = np.empty((n_boot, d))
    for b in range(n_boot):
        idx = rng.integers(0, n_base, size=n_base)
        boot_s1[b], boot_st[b] = _calc(idx)
    return {
        "S1": s1_hat.tolist(),
        "S1_ci95": np.percentile(boot_s1, [2.5, 97.5], axis=0).T.tolist(),
        "ST": st_hat.tolist(),
        "ST_ci95": np.percentile(boot_st, [2.5, 97.5], axis=0).T.tolist(),
        "n_base": n_base,
    }


def bayesian_posterior_ab(grid_rows, obs_b, eval_rows):
    """Exact discrete posterior p(A, sigma | W_B, D_B) under uniform prior.

    Assumes independent Gaussian microscopy likelihoods with sigma = U(k=2) / 2
    and zero model-form discrepancy (explicitly flagged as optimistic).
    """
    w_obs, d_obs, _, _, uw, ud, _ = obs_b
    sw, sd = uw / 2.0, ud / 2.0
    pairs = []
    log_lik = []
    for r in grid_rows:
        ll = -0.5 * (
            ((r["width_um"] - w_obs) / sw) ** 2 + ((r["depth_um"] - d_obs) / sd) ** 2
        )
        pairs.append((float(r["a"]), float(r["sigma_um"])))
        log_lik.append(ll)
    ll_arr = np.array(log_lik)
    ll_arr -= ll_arr.max()
    post = np.exp(ll_arr)
    post /= post.sum()

    # Map (a, sigma) -> posterior probability.
    p_map = dict(zip(pairs, post.tolist()))
    ess = float(1.0 / np.sum(post**2))
    map_idx = int(np.argmax(post))
    a_vals = sorted({a for a, _ in pairs})
    s_vals = sorted({s for _, s in pairs})
    matrix = np.zeros((len(s_vals), len(a_vals)))
    for (a, s), prob in p_map.items():
        matrix[s_vals.index(s), a_vals.index(a)] = prob

    # Posterior predictive summaries for A, B, C from the 189-case grid.
    predictive = {}
    for case in ("A", "B", "C"):
        sub = [
            r
            for r in eval_rows
            if r["case"] == case and (r["a"], r["sigma_um"]) in p_map
        ]
        weights = np.array([p_map[(r["a"], r["sigma_um"])] for r in sub])
        weights /= weights.sum()
        case_out = {}
        for key in ("width_um", "depth_um", "length_um", "peak_K"):
            vals = np.array([r[key] for r in sub], dtype=float)
            order = np.argsort(vals)
            cdf = np.cumsum(weights[order])
            idx_q = np.clip(
                np.searchsorted(cdf, [0.05, 0.50, 0.95], side="left"),
                0,
                len(vals) - 1,
            )
            q05, q50, q95 = (float(vals[order][i]) for i in idx_q)
            mean = float(np.sum(weights * vals))
            case_out[key] = {"mean": mean, "q05": q05, "q50": q50, "q95": q95}
        peaks = np.array([r["peak_K"] for r in sub], dtype=float)
        case_out["prob_exceeds_boiling_proxy"] = float(np.sum(weights[peaks > 3186.15]))
        predictive[case] = case_out

    return {
        "a_values": a_vals,
        "sigma_um_values": s_vals,
        "posterior_matrix": matrix.tolist(),
        "map_pair": {
            "a": pairs[map_idx][0],
            "sigma_um": pairs[map_idx][1],
            "prob": float(post[map_idx]),
        },
        "effective_sample_size": ess,
        "likelihood_note": "Independent Gaussian microscopy errors (sigma = U/2), uniform prior, zero model discrepancy assumed.",
        "predictive": predictive,
    }


def _matern52(x1, x2, lengthscale, variance):
    r = sqrt(5.0) * cdist(x1 / lengthscale, x2 / lengthscale, "euclidean")
    return variance * (1.0 + r + (r * r) / 3.0) * np.exp(-r)


class MaternGP:
    """Isotropic/ARD Matérn 5/2 Gaussian process with marginal-likelihood MLE."""

    def __init__(self, noise=1e-4):
        self.noise = noise
        self.X = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.lengthscale = np.ones(1)
        self.variance = 1.0
        self.L = None
        self.alpha = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.X = X
        d = X.shape[1]
        self.y_mean = float(np.mean(y))
        std = float(np.std(y))
        self.y_std = std if std > 1e-12 else 1.0
        ys = (y - self.y_mean) / self.y_std

        if len(y) < 3 or std <= 1e-12:
            self.lengthscale = np.full(d, 0.35)
            self.variance = 1.0
            K = _matern52(X, X, self.lengthscale, self.variance) + self.noise * np.eye(
                len(X)
            )
            self.L = np.linalg.cholesky(K)
            self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, ys))
            return self

        def neg_lml(theta):
            ls = np.exp(theta[:d])
            var = float(np.exp(theta[d]))
            noise = max(self.noise, 1e-6)
            K = _matern52(X, X, ls, var) + noise * np.eye(len(X))
            try:
                L = np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, ys))
            return float(
                0.5 * ys @ alpha
                + np.sum(np.log(np.diag(L)))
                + 0.5 * len(X) * np.log(2 * pi)
            )

        bnds = [(-3.0, 2.0)] * d + [(-3.0, 3.0)]
        best = minimize(
            neg_lml, np.r_[np.full(d, -1.0), 0.0], method="L-BFGS-B", bounds=bnds
        )
        self.lengthscale = np.exp(best.x[:d])
        self.variance = float(np.exp(best.x[d]))
        K = _matern52(X, X, self.lengthscale, self.variance) + max(
            self.noise, 1e-6
        ) * np.eye(len(X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, ys))
        return self

    def predict(self, X_new):
        X_new = np.asarray(X_new, dtype=float)
        K_s = _matern52(self.X, X_new, self.lengthscale, self.variance)
        mu = self.y_mean + self.y_std * (K_s.T @ self.alpha)
        v = np.linalg.solve(self.L, K_s)
        var = np.maximum(1e-12, self.variance - np.sum(v * v, axis=0))
        std = self.y_std * np.sqrt(var)
        return mu, std


def constrained_bo_run(
    eval_fn,
    bounds,
    *,
    budget=20,
    n_init=5,
    seed=0,
    n_candidates=1200,
):
    """Minimize ``obj`` subject to ``feasible == True`` using Constrained EI.

    ``eval_fn(x)`` returns a dict containing ``feasible`` (bool), ``obj`` (float
    or None if failed), and arbitrary metadata/runtime fields.
    """
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(bounds)
    rng = np.random.default_rng(seed)

    def to_phys(u):
        return lo + u * (hi - lo)

    # Stratified LHS initial design in [0, 1]^d.
    init_u = qmc.LatinHypercube(d=d, seed=seed).random(n_init)
    X_u = []
    history = []
    gp_overhead_s = 0.0
    solver_s = 0.0

    for step in range(budget):
        if step < n_init:
            u = init_u[step]
        else:
            t_gp = perf_counter()
            Xu_arr = np.asarray(X_u)
            feas_y = np.array([1.0 if h["feasible"] else 0.0 for h in history])
            ok_idx = [
                i
                for i, h in enumerate(history)
                if h["obj"] is not None and np.isfinite(h["obj"])
            ]
            cand_u = rng.uniform(0.0, 1.0, size=(n_candidates, d))
            # Avoid exact duplicates.
            min_dist = cdist(cand_u, Xu_arr).min(axis=1)
            cand_u = cand_u[min_dist > 1e-3]
            if len(cand_u) == 0:
                cand_u = rng.uniform(0.0, 1.0, size=(200, d))

            gp_f = MaternGP(noise=0.02).fit(Xu_arr, feas_y)
            pf_mu, pf_std = gp_f.predict(cand_u)
            # Probability that latent feasibility >= 0.5 (Gardner et al. 2014 style).
            p_feas = np.clip(ndtr((pf_mu - 0.5) / np.maximum(pf_std, 1e-6)), 1e-4, 1.0)

            feas_objs = [
                h["obj"]
                for h in history
                if h["feasible"] and h["obj"] is not None and np.isfinite(h["obj"])
            ]
            if len(ok_idx) >= 3 and feas_objs:
                gp_obj = MaternGP(noise=1e-4).fit(
                    Xu_arr[ok_idx], [history[i]["obj"] for i in ok_idx]
                )
                mu, std = gp_obj.predict(cand_u)
                f_best = min(feas_objs)
                imp = f_best - mu
                z = imp / np.maximum(std, 1e-9)
                ei = imp * ndtr(z) + std * np.exp(-0.5 * z * z) / sqrt(2.0 * pi)
                acq = p_feas * np.maximum(ei, 0.0)
            else:
                # No feasible point yet -> pure feasibility exploration.
                acq = p_feas
            u = cand_u[int(np.argmax(acq))]
            gp_overhead_s += perf_counter() - t_gp

        x_phys = to_phys(u)
        res = eval_fn(x_phys)
        solver_s += float(res.get("runtime_s", 0.0))
        X_u.append(u)
        history.append({"step": step + 1, "x": x_phys.tolist(), **res})

    best_trace = []
    cur = None
    for h in history:
        if h["feasible"] and h["obj"] is not None and np.isfinite(h["obj"]):
            cur = h["obj"] if cur is None else min(cur, h["obj"])
        best_trace.append(cur)
    return {
        "method": "constrained_bo",
        "seed": seed,
        "budget": budget,
        "n_init": n_init,
        "solver_s": float(solver_s),
        "gp_overhead_s": float(gp_overhead_s),
        "best_feasible_trace": best_trace,
        "final_best_feasible": best_trace[-1],
        "n_feasible": sum(h["feasible"] for h in history),
        "n_failed": sum(h.get("status") != "ok" for h in history),
        "history": history,
    }


def baseline_search_run(eval_fn, bounds, *, method="lhs", budget=20, seed=0):
    """Equal-budget LHS random or 4x5 uniform grid baseline."""
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    if method == "lhs":
        pts_u = qmc.LatinHypercube(d=len(bounds), seed=seed).random(budget)
    elif method == "grid":
        # 4 speeds x 5 powers = 20 points covering [0.05, 0.95]^2.
        gp = np.linspace(0.05, 0.95, 5)
        gv = np.linspace(0.05, 0.95, 4)
        V, P = np.meshgrid(gv, gp)
        pts_u = np.column_stack([P.ravel(), V.ravel()])[:budget]
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    history = []
    solver_s = 0.0
    for step, u in enumerate(pts_u):
        x_phys = lo + u * (hi - lo)
        res = eval_fn(x_phys)
        solver_s += float(res.get("runtime_s", 0.0))
        history.append({"step": step + 1, "x": x_phys.tolist(), **res})

    best_trace = []
    cur = None
    for h in history:
        if h["feasible"] and h["obj"] is not None and np.isfinite(h["obj"]):
            cur = h["obj"] if cur is None else min(cur, h["obj"])
        best_trace.append(cur)
    return {
        "method": method,
        "seed": seed,
        "budget": budget,
        "solver_s": float(solver_s),
        "gp_overhead_s": 0.0,
        "best_feasible_trace": best_trace,
        "final_best_feasible": best_trace[-1],
        "n_feasible": sum(h["feasible"] for h in history),
        "n_failed": sum(h.get("status") != "ok" for h in history),
        "history": history,
    }
