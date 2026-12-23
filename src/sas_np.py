"""
Shock-Adaptive Score-Driven Network Pricing (SAS-NP) Model.

Unified econometric and asset-pricing framework comprising two tightly coupled pillars:
  Pillar 1 (SASNPModel — Structural Shock-Pricing & Leontief Network Amplification):
    r_t - mu_{t|t-1} = rho_t W (r_t - mu_{t|t-1}) + B u_t + eps_t,  eps_t | F_{t-1} ~ t_nu(0, D_t^{1/2} C_0 D_t^{1/2})
    mu_{t|t-1} = alpha_0 + M(rho_t) B Sigma_{u,t|t-1} lambda,       M(rho_t) = (I - rho_t W)^{-1}
    Delivers exact analytical scores, nested likelihood-ratio tests, Direct vs. Network-Amplified
    SDF risk premia, and the real-time Network Amplification Share Index (NASI_t).

  Pillar 2 (SASNPPredictiveFilter — Shock-Adaptive Score-Driven Predictive Covariance):
    Combines shock-gated asymmetric Student-t score-driven marginal scales D_{r,t} with a
    robust Student-t score-driven dynamic correlation matrix C_t guided by adverse economic
    shocks along the structural network W, yielding strictly causal one-step-ahead predictive
    densities, closed-form Student-t VaR/ES, and optimal portfolio weights.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import optimize, special, stats

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator


# ---------------------------------------------------------------------------
# Numba-Accelerated Exact Filter Kernels
# ---------------------------------------------------------------------------
@njit(cache=True)
def _univariate_gas_t_kernel(
    u: np.ndarray,
    nu_u: float,
    omega: float,
    phi: float,
    a: float,
) -> tuple[np.ndarray, float]:
    """Exact univariate Student-t score-driven log-scale filter for structural shock volatility."""
    T = len(u)
    h = np.empty(T)
    ht = omega
    ll = 0.0
    for t in range(T):
        if ht < -4.0:
            ht = -4.0
        elif ht > 4.0:
            ht = 4.0
        h[t] = ht
        inv_v = np.exp(-2.0 * ht)
        q = (u[t] * u[t]) * inv_v
        ll += -ht - 0.5 * (nu_u + 1.0) * np.log(1.0 + q / (nu_u - 2.0))
        w = (nu_u + 1.0) / (nu_u - 2.0 + q)
        s = w * q - 1.0
        ht = omega + phi * (ht - omega) + a * s
    return h, ll


@njit(cache=True)
def _sas_np_filter_kernel(
    Rc: np.ndarray,
    WRc: np.ndarray,
    Bu_lam: np.ndarray,
    psi_tot: np.ndarray,
    psi_neg: np.ndarray,
    psi_pos: np.ndarray,
    C0_inv: np.ndarray,
    logdet_C0: float,
    eig_re: np.ndarray,
    eig_im: np.ndarray,
    nu: float,
    rho_max: float,
    const_ll: float,
    omega_rho: float,
    phi_rho: float,
    a_rho: float,
    gamma_rho_neg: float,
    gamma_rho_pos: float,
    omega_h: np.ndarray,
    phi_h: np.ndarray,
    a_h: np.ndarray,
    delta_h: np.ndarray,
    gamma_h: np.ndarray,
    include_shock_gate: bool,
    include_leverage: bool,
):
    """Exact observation-driven SAS-NP structural filter kernel."""
    T, N = Rc.shape
    rho_tilde = np.empty(T)
    rho_arr = np.empty(T)
    h_arr = np.empty((T, N))
    e_arr = np.empty((T, N))
    wt_arr = np.empty(T)
    s_rho_arr = np.empty(T)
    s_h_arr = np.empty((T, N))
    ll_t = np.empty(T)

    rt = omega_rho
    ht = omega_h.copy()
    z_buf = np.empty(N)
    v_buf = np.empty(N)
    inv_sd_buf = np.empty(N)

    for t in range(T):
        if rt < -5.0:
            rt = -5.0
        elif rt > 5.0:
            rt = 5.0
        for i in range(N):
            if ht[i] < -5.0:
                ht[i] = -5.0
            elif ht[i] > 5.0:
                ht[i] = 5.0

        th = np.tanh(rt)
        rho = rho_max * th
        rho_tilde[t] = rt
        rho_arr[t] = rho

        sum_h = 0.0
        for i in range(N):
            h_arr[t, i] = ht[i]
            sum_h += ht[i]
            et_i = Rc[t, i] - rho * WRc[t, i] - Bu_lam[t, i]
            e_arr[t, i] = et_i
            inv_sd = np.exp(-ht[i])
            inv_sd_buf[i] = inv_sd
            z_buf[i] = et_i * inv_sd

        qt = 0.0
        for i in range(N):
            vi = 0.0
            for j in range(N):
                vi += C0_inv[i, j] * z_buf[j]
            v_buf[i] = vi
            qt += z_buf[i] * vi

        wt = (nu + N) / (nu - 2.0 + qt)
        wt_arr[t] = wt

        logdet = 0.0
        tr_val = 0.0
        for k in range(N):
            dr = 1.0 - rho * eig_re[k]
            di = -rho * eig_im[k]
            mod2 = dr * dr + di * di
            logdet += 0.5 * np.log(mod2)
            tr_val += (eig_re[k] * dr + eig_im[k] * di) / mod2

        ll_t[t] = (
            const_ll
            + logdet
            - 0.5 * logdet_C0
            - sum_h
            - 0.5 * (nu + N) * np.log(1.0 + qt / (nu - 2.0))
        )

        dot_term = 0.0
        for i in range(N):
            dot_term += WRc[t, i] * inv_sd_buf[i] * v_buf[i]
            s_h_arr[t, i] = wt * z_buf[i] * v_buf[i] - 1.0

        drho_drt = rho_max * (1.0 - th * th)
        s_rho = drho_drt * (-tr_val + wt * dot_term)
        s_rho_arr[t] = s_rho

        shock_rho = (
            gamma_rho_neg * psi_neg[t] + gamma_rho_pos * psi_pos[t]
            if include_shock_gate
            else 0.0
        )
        rt = omega_rho + phi_rho * (rt - omega_rho) + a_rho * s_rho + shock_rho

        for i in range(N):
            s_hi = s_h_arr[t, i]
            lev_i = s_hi if (include_leverage and e_arr[t, i] < 0.0) else 0.0
            sh_i = gamma_h[i] * psi_tot[t] if include_shock_gate else 0.0
            ht[i] = (
                omega_h[i]
                + phi_h[i] * (ht[i] - omega_h[i])
                + a_h[i] * s_hi
                + delta_h[i] * lev_i
                + sh_i
            )

    if rt < -5.0:
        rt = -5.0
    elif rt > 5.0:
        rt = 5.0
    for i in range(N):
        if ht[i] < -5.0:
            ht[i] = -5.0
        elif ht[i] > 5.0:
            ht[i] = 5.0
    rho_next = rho_max * np.tanh(rt)
    return rho_tilde, rho_arr, h_arr, e_arr, wt_arr, s_rho_arr, s_h_arr, ll_t, rho_next, ht


@njit(cache=True)
def _sas_np_loglik_kernel(
    Rc: np.ndarray,
    WRc: np.ndarray,
    Bu_lam: np.ndarray,
    psi_tot: np.ndarray,
    psi_neg: np.ndarray,
    psi_pos: np.ndarray,
    C0_inv: np.ndarray,
    logdet_C0: float,
    eig_re: np.ndarray,
    eig_im: np.ndarray,
    nu: float,
    rho_max: float,
    const_ll: float,
    omega_rho: float,
    phi_rho: float,
    a_rho: float,
    gamma_rho_neg: float,
    gamma_rho_pos: float,
    omega_h: np.ndarray,
    phi_h: np.ndarray,
    a_h: np.ndarray,
    delta_h: np.ndarray,
    gamma_h: np.ndarray,
    include_shock_gate: bool,
    include_leverage: bool,
) -> float:
    """Zero-allocation scalar log-likelihood kernel for fast L-BFGS-B optimization."""
    T, N = Rc.shape
    rt = omega_rho
    ht = omega_h.copy()
    z_buf = np.empty(N)
    v_buf = np.empty(N)
    e_buf = np.empty(N)
    inv_sd_buf = np.empty(N)
    total_ll = 0.0

    for t in range(T):
        if rt < -5.0:
            rt = -5.0
        elif rt > 5.0:
            rt = 5.0

        th = np.tanh(rt)
        rho = rho_max * th

        sum_h = 0.0
        for i in range(N):
            hi = ht[i]
            if hi < -5.0:
                hi = -5.0
                ht[i] = hi
            elif hi > 5.0:
                hi = 5.0
                ht[i] = hi
            sum_h += hi
            et_i = Rc[t, i] - rho * WRc[t, i] - Bu_lam[t, i]
            e_buf[i] = et_i
            inv_sd = np.exp(-hi)
            inv_sd_buf[i] = inv_sd
            z_buf[i] = et_i * inv_sd

        qt = 0.0
        for i in range(N):
            vi = 0.0
            for j in range(N):
                vi += C0_inv[i, j] * z_buf[j]
            v_buf[i] = vi
            qt += z_buf[i] * vi

        wt = (nu + N) / (nu - 2.0 + qt)

        logdet = 0.0
        tr_val = 0.0
        for k in range(N):
            dr = 1.0 - rho * eig_re[k]
            di = -rho * eig_im[k]
            mod2 = dr * dr + di * di
            logdet += 0.5 * np.log(mod2)
            tr_val += (eig_re[k] * dr + eig_im[k] * di) / mod2

        total_ll += (
            const_ll
            + logdet
            - 0.5 * logdet_C0
            - sum_h
            - 0.5 * (nu + N) * np.log(1.0 + qt / (nu - 2.0))
        )

        dot_term = 0.0
        for i in range(N):
            dot_term += WRc[t, i] * inv_sd_buf[i] * v_buf[i]
            s_hi = wt * z_buf[i] * v_buf[i] - 1.0
            lev_i = s_hi if (include_leverage and e_buf[i] < 0.0) else 0.0
            sh_i = gamma_h[i] * psi_tot[t] if include_shock_gate else 0.0
            ht[i] = (
                omega_h[i]
                + phi_h[i] * (ht[i] - omega_h[i])
                + a_h[i] * s_hi
                + delta_h[i] * lev_i
                + sh_i
            )

        drho_drt = rho_max * (1.0 - th * th)
        s_rho = drho_drt * (-tr_val + wt * dot_term)
        shock_rho = (
            gamma_rho_neg * psi_neg[t] + gamma_rho_pos * psi_pos[t]
            if include_shock_gate
            else 0.0
        )
        rt = omega_rho + phi_rho * (rt - omega_rho) + a_rho * s_rho + shock_rho

    return total_ll


@njit(cache=True)
def _univ_sas_gas_nll(
    r: np.ndarray,
    psi_tot: np.ndarray,
    nu: float,
    om: float,
    phi: float,
    a: float,
    d: float,
    g: float,
    inc_sg: bool,
) -> float:
    T = len(r)
    ht = om
    ll = 0.0
    for t in range(T):
        if ht < -4.0:
            ht = -4.0
        elif ht > 4.0:
            ht = 4.0
        iv = np.exp(-2.0 * ht)
        q = r[t] * r[t] * iv
        ll += -ht - 0.5 * (nu + 1.0) * np.log(1.0 + q / (nu - 2.0))
        w = (nu + 1.0) / (nu - 2.0 + q)
        s = w * q - 1.0
        lev = s if r[t] < 0.0 else 0.0
        sh = g * psi_tot[t] if inc_sg else 0.0
        ht = om + phi * (ht - om) + a * s + d * lev + sh
    return ll


@njit(cache=True)
def _univ_sas_gas_filter(
    r: np.ndarray,
    psi_tot: np.ndarray,
    nu: float,
    om: float,
    phi: float,
    a: float,
    d: float,
    g: float,
    inc_sg: bool,
) -> np.ndarray:
    T = len(r)
    h = np.empty(T)
    ht = om
    for t in range(T):
        if ht < -4.0:
            ht = -4.0
        elif ht > 4.0:
            ht = 4.0
        h[t] = ht
        iv = np.exp(-2.0 * ht)
        q = r[t] * r[t] * iv
        w = (nu + 1.0) / (nu - 2.0 + q)
        s = w * q - 1.0
        lev = s if r[t] < 0.0 else 0.0
        sh = g * psi_tot[t] if inc_sg else 0.0
        ht = om + phi * (ht - om) + a * s + d * lev + sh
    return h


@njit(cache=True)
def _t_corr_nll(
    Z: np.ndarray,
    C0: np.ndarray,
    psi_neg: np.ndarray,
    W: np.ndarray,
    nu: float,
    a_c: float,
    b_c: float,
    g_c: float,
    inc_sg: bool,
) -> float:
    T, N = Z.shape
    Q = C0.copy()
    c_bar = 1.0 - a_c - b_c
    ll = 0.0
    for t in range(T):
        d = np.sqrt(np.maximum(np.diag(Q), 1e-8))
        C = np.empty((N, N))
        for i in range(N):
            for j in range(N):
                C[i, j] = Q[i, j] / (d[i] * d[j])
        sign, ld = np.linalg.slogdet(C)
        if sign <= 0.0:
            return 1e12
        z = Z[t]
        sol = np.linalg.solve(C, z)
        q = 0.0
        for i in range(N):
            q += z[i] * sol[i]
        ll += -0.5 * ld - 0.5 * (nu + N) * np.log(1.0 + q / (nu - 2.0))
        wt = (nu + N) / (nu - 2.0 + q)
        sh = g_c * psi_neg[t] if inc_sg else 0.0
        for i in range(N):
            for j in range(N):
                Q[i, j] = c_bar * C0[i, j] + a_c * wt * z[i] * z[j] + b_c * Q[i, j] + sh * W[i, j]
    return -ll


# ---------------------------------------------------------------------------
# Data Classes and Helpers
# ---------------------------------------------------------------------------
@dataclass
class SASNPParams:
    """Container for estimated SAS-NP structural parameters."""
    alpha0: np.ndarray
    B: np.ndarray
    lam: np.ndarray
    C0: np.ndarray
    nu: float
    omega_rho: float
    phi_rho: float
    a_rho: float
    gamma_rho_neg: float
    gamma_rho_pos: float
    omega_h: np.ndarray
    phi_h: np.ndarray
    a_h: np.ndarray
    delta_h: np.ndarray
    gamma_h: np.ndarray
    shock_vol_params: list[tuple[float, float, float, float]] | None = None


def compute_shock_accelerators(U: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute centered, arcsinh-compressed exogenous shock energy accelerators.
    U columns: [MP, INF, EN, UNC] (standardized orthogonal shocks).
    """
    T, M = U.shape
    signs = np.array([1.0, 1.0, -1.0, 1.0])[:M]
    signed_u = U * signs[None, :]
    adv_sq = np.where(signed_u > 0.0, U ** 2, 0.0)
    rel_sq = np.where(signed_u <= 0.0, U ** 2, 0.0)

    psi_tot = np.arcsinh(np.mean(U ** 2, axis=1) - 1.0)
    psi_neg = np.arcsinh(np.mean(adv_sq, axis=1) - 0.5)
    psi_pos = np.arcsinh(np.mean(rel_sq, axis=1) - 0.5)
    return psi_tot, psi_neg, psi_pos


def fit_shock_volatility_filters(U: np.ndarray) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Fit univariate Student-t GAS filters to each orthogonal structural shock u_{m,t}."""
    T, M = U.shape
    sig2_u = np.empty((T, M))
    shock_vol_params = []
    for m in range(M):
        um = np.ascontiguousarray(U[:, m], dtype=np.float64)
        om0 = float(np.log(np.std(um) + 1e-4))

        def neg_ll(x):
            nu_u, om, phi, a = float(x[0]), float(x[1]), float(x[2]), float(x[3])
            if nu_u <= 2.3 or phi < 0.5 or phi >= 0.999 or a < 0.0 or a > 0.4:
                return 1e12
            c_ll = (
                special.gammaln(0.5 * (nu_u + 1.0))
                - special.gammaln(0.5 * nu_u)
                - 0.5 * np.log(np.pi * (nu_u - 2.0))
            )
            _, ll_core = _univariate_gas_t_kernel(um, nu_u, om, phi, a)
            return -(T * c_ll + ll_core)

        res = optimize.minimize(
            neg_ll,
            x0=[6.0, om0, 0.96, 0.05],
            method="L-BFGS-B",
            bounds=[(2.5, 40.0), (-2.0, 2.0), (0.50, 0.998), (0.001, 0.35)],
            options={"maxiter": 60},
        )
        nu_u, om, phi, a = [float(v) for v in res.x]
        hm, _ = _univariate_gas_t_kernel(um, nu_u, om, phi, a)
        sig2_u[:, m] = np.exp(2.0 * hm)
        shock_vol_params.append((nu_u, om, phi, a))
    return sig2_u, shock_vol_params


def filter_shock_volatility(U: np.ndarray, shock_vol_params: list[tuple[float, float, float, float]]) -> np.ndarray:
    """Apply frozen univariate Student-t GAS parameters causally to shock series U."""
    T, M = U.shape
    sig2_u = np.empty((T, M))
    for m in range(M):
        um = np.ascontiguousarray(U[:, m], dtype=np.float64)
        nu_u, om, phi, a = shock_vol_params[m]
        hm, _ = _univariate_gas_t_kernel(um, nu_u, om, phi, a)
        sig2_u[:, m] = np.exp(2.0 * hm)
    return sig2_u


# ---------------------------------------------------------------------------
# Pillar 1: Structural SAS-NP Model
# ---------------------------------------------------------------------------
class SASNPModel:
    """Structural Shock-Adaptive Score-Driven Network Pricing (SAS-NP) model."""

    def __init__(
        self,
        W: np.ndarray,
        rho_max: float = 0.85,
        include_shock_gate: bool = True,
        include_leverage: bool = True,
        use_interdependence_core: bool = True,
    ):
        self.W = np.asarray(W, dtype=float)
        self.N = self.W.shape[0]
        self.rho_max = float(rho_max)
        self.include_shock_gate = include_shock_gate
        self.include_leverage = include_leverage
        self.use_interdependence_core = use_interdependence_core

        self.eigvals_W = np.linalg.eigvals(self.W)
        self.params_: SASNPParams | None = None
        self.loglik_: float = np.nan

    def filter_states(
        self,
        R: np.ndarray,
        U: np.ndarray,
        params: SASNPParams,
        sig2_u: np.ndarray | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Run the exact observation-driven SAS-NP filter over t = 0, ..., T-1."""
        T, N = R.shape
        W = self.W
        nu = params.nu
        rho_max = self.rho_max

        if sig2_u is None:
            if params.shock_vol_params is not None:
                sig2_u = filter_shock_volatility(U, params.shock_vol_params)
            else:
                sig2_u = np.ones_like(U)

        psi_tot, psi_neg, psi_pos = compute_shock_accelerators(U)

        Rc = R - params.alpha0[None, :]
        WRc = Rc @ W.T
        Bu_lam = (U + sig2_u * params.lam[None, :]) @ params.B.T

        C0 = params.C0
        C0_inv = np.ascontiguousarray(np.linalg.inv(C0), dtype=np.float64)
        _, logdet_C0 = np.linalg.slogdet(C0)

        const_ll = (
            special.gammaln(0.5 * (nu + N))
            - special.gammaln(0.5 * nu)
            - 0.5 * N * np.log(np.pi * (nu - 2.0))
        )

        eig_re = np.ascontiguousarray(self.eigvals_W.real, dtype=np.float64)
        eig_im = np.ascontiguousarray(self.eigvals_W.imag, dtype=np.float64)

        (
            rho_tilde, rho_arr, h_arr, e_arr, wt_arr,
            s_rho_arr, s_h_arr, ll_t, rho_next, ht_next,
        ) = _sas_np_filter_kernel(
            np.ascontiguousarray(Rc, dtype=np.float64),
            np.ascontiguousarray(WRc, dtype=np.float64),
            np.ascontiguousarray(Bu_lam, dtype=np.float64),
            np.ascontiguousarray(psi_tot, dtype=np.float64),
            np.ascontiguousarray(psi_neg, dtype=np.float64),
            np.ascontiguousarray(psi_pos, dtype=np.float64),
            C0_inv, float(logdet_C0), eig_re, eig_im,
            float(nu), float(rho_max), float(const_ll),
            float(params.omega_rho), float(params.phi_rho), float(params.a_rho),
            float(params.gamma_rho_neg), float(params.gamma_rho_pos),
            np.ascontiguousarray(params.omega_h, dtype=np.float64),
            np.ascontiguousarray(params.phi_h, dtype=np.float64),
            np.ascontiguousarray(params.a_h, dtype=np.float64),
            np.ascontiguousarray(params.delta_h, dtype=np.float64),
            np.ascontiguousarray(params.gamma_h, dtype=np.float64),
            bool(self.include_shock_gate),
            bool(self.include_leverage),
        )

        return {
            "rho_tilde": rho_tilde,
            "rho": rho_arr,
            "h": h_arr,
            "e": e_arr,
            "w_t": wt_arr,
            "score_rho": s_rho_arr,
            "score_h": s_h_arr,
            "ll_t": ll_t,
            "loglik": float(np.sum(ll_t)),
            "rho_next": float(rho_next),
            "h_next": ht_next,
            "sig2_u": sig2_u,
        }

    def _fit_linear_block_irls(
        self,
        R: np.ndarray,
        U: np.ndarray,
        rho_arr: np.ndarray,
        h_arr: np.ndarray,
        w_t: np.ndarray,
        sig2_u: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Closed-form Student-t IRLS update for (alpha0, B, lam) and shrunk interdependence core C0."""
        T, N = R.shape
        M = U.shape[1]
        W = self.W

        WR = R @ W.T
        Y = R - rho_arr[:, None] * WR
        X = np.hstack([np.ones((T, 1)), U])

        c_hat = np.zeros(N)
        B_hat = np.zeros((N, M))
        for i in range(N):
            weights = np.clip(w_t * np.exp(-2.0 * h_arr[:, i]), 1e-6, 1e6)
            Xw = X * weights[:, None]
            XtWX = Xw.T @ X + 1e-6 * np.eye(1 + M)
            coef = np.linalg.solve(XtWX, Xw.T @ Y[:, i])
            c_hat[i] = coef[0]
            B_hat[i] = coef[1:]

        rho_bar = float(np.mean(rho_arr))
        A_bar = np.eye(N) - rho_bar * W
        sig2_u_bar = np.mean(sig2_u, axis=0)
        BtB = B_hat.T @ B_hat + 1e-4 * np.eye(M)
        eff_lam = np.linalg.solve(BtB, B_hat.T @ c_hat)
        lam_hat = eff_lam / np.maximum(sig2_u_bar, 1e-4)
        resid_c = c_hat - B_hat @ eff_lam
        alpha0_hat = np.linalg.solve(A_bar, resid_c)

        if self.use_interdependence_core:
            E_hat = Y - c_hat[None, :] - U @ B_hat.T
            Z_hat = E_hat * np.exp(-h_arr)
            wt_norm = w_t / np.sum(w_t)
            cov_z = (Z_hat * wt_norm[:, None]).T @ Z_hat
            d = np.sqrt(np.maximum(np.diag(cov_z), 1e-8))
            C0 = cov_z / np.outer(d, d)
            C0 = 0.95 * (0.5 * (C0 + C0.T)) + 0.05 * np.eye(N)
            np.fill_diagonal(C0, 1.0)
        else:
            C0 = np.eye(N)

        return alpha0_hat, B_hat, lam_hat, C0

    def fit(
        self,
        R: np.ndarray,
        U: np.ndarray,
        max_outer_iter: int = 2,
        max_lbfgs_iter: int = 80,
        init_params: SASNPParams | None = None,
    ) -> SASNPParams:
        """Estimate SAS-NP structural parameters by alternating concentrated Maximum Likelihood."""
        R = np.asarray(R, dtype=float)
        U = np.asarray(U, dtype=float)
        T, N = R.shape

        sig2_u, shock_vol_params = fit_shock_volatility_filters(U)

        if init_params is None:
            X = np.hstack([np.ones((T, 1)), U])
            coef = np.linalg.lstsq(X, R, rcond=None)[0]
            E0 = R - X @ coef
            rho_init_arr = np.full(T, 0.15)
            h_init_arr = np.tile(np.log(np.std(E0, axis=0) + 1e-4), (T, 1))
            w_init_arr = np.ones(T)
            alpha0, B, lam, C0 = self._fit_linear_block_irls(
                R, U, rho_init_arr, h_init_arr, w_init_arr, sig2_u
            )
            cur = SASNPParams(
                alpha0=alpha0, B=B, lam=lam, C0=C0, nu=8.0,
                omega_rho=0.15, phi_rho=0.96, a_rho=0.03,
                gamma_rho_neg=0.03 if self.include_shock_gate else 0.0,
                gamma_rho_pos=0.00,
                omega_h=np.log(np.std(E0, axis=0) + 1e-4),
                phi_h=np.full(N, 0.96),
                a_h=np.full(N, 0.04),
                delta_h=np.full(N, 0.02 if self.include_leverage else 0.0),
                gamma_h=np.full(N, 0.02 if self.include_shock_gate else 0.0),
                shock_vol_params=shock_vol_params,
            )
        else:
            cur = SASNPParams(
                alpha0=init_params.alpha0.copy(), B=init_params.B.copy(),
                lam=init_params.lam.copy(), C0=init_params.C0.copy(),
                nu=float(init_params.nu), omega_rho=float(init_params.omega_rho),
                phi_rho=float(init_params.phi_rho), a_rho=float(init_params.a_rho),
                gamma_rho_neg=float(init_params.gamma_rho_neg),
                gamma_rho_pos=float(init_params.gamma_rho_pos),
                omega_h=init_params.omega_h.copy(), phi_h=init_params.phi_h.copy(),
                a_h=init_params.a_h.copy(), delta_h=init_params.delta_h.copy(),
                gamma_h=init_params.gamma_h.copy(),
                shock_vol_params=shock_vol_params,
            )

        def pack(p: SASNPParams) -> np.ndarray:
            return np.concatenate([
                [p.nu, p.omega_rho, p.phi_rho, p.a_rho, p.gamma_rho_neg, p.gamma_rho_pos],
                p.omega_h, p.phi_h, p.a_h, p.delta_h, p.gamma_h,
            ])

        def unpack(x: np.ndarray, p_ref: SASNPParams) -> SASNPParams:
            idx = 6
            oh = x[idx : idx + N]; idx += N
            ph = x[idx : idx + N]; idx += N
            ah = x[idx : idx + N]; idx += N
            dh = x[idx : idx + N]; idx += N
            gh = x[idx : idx + N]
            return SASNPParams(
                alpha0=p_ref.alpha0, B=p_ref.B, lam=p_ref.lam, C0=p_ref.C0,
                nu=float(x[0]), omega_rho=float(x[1]), phi_rho=float(x[2]), a_rho=float(x[3]),
                gamma_rho_neg=float(x[4]) if self.include_shock_gate else 0.0,
                gamma_rho_pos=float(x[5]) if self.include_shock_gate else 0.0,
                omega_h=oh, phi_h=ph, a_h=ah,
                delta_h=dh if self.include_leverage else np.zeros(N),
                gamma_h=gh if self.include_shock_gate else np.zeros(N),
                shock_vol_params=p_ref.shock_vol_params,
            )

        bounds = [
            (2.5, 50.0), (-2.0, 2.0), (0.0, 0.998), (0.0, 0.40),
            (-0.4, 0.6) if self.include_shock_gate else (0.0, 0.0),
            (-0.4, 0.6) if self.include_shock_gate else (0.0, 0.0),
        ]
        bounds += [(-3.0, 3.0)] * N + [(0.50, 0.999)] * N + [(0.0, 0.30)] * N
        bounds += [(-0.20, 0.30) if self.include_leverage else (0.0, 0.0)] * N
        bounds += [(-0.20, 0.30) if self.include_shock_gate else (0.0, 0.0)] * N

        psi_tot_c, psi_neg_c, psi_pos_c = compute_shock_accelerators(U)
        psi_tot_c = np.ascontiguousarray(psi_tot_c, dtype=np.float64)
        psi_neg_c = np.ascontiguousarray(psi_neg_c, dtype=np.float64)
        psi_pos_c = np.ascontiguousarray(psi_pos_c, dtype=np.float64)
        eig_re_c = np.ascontiguousarray(self.eigvals_W.real, dtype=np.float64)
        eig_im_c = np.ascontiguousarray(self.eigvals_W.imag, dtype=np.float64)
        inc_sg = bool(self.include_shock_gate)
        inc_lv = bool(self.include_leverage)
        rho_max_f = float(self.rho_max)

        for _ in range(max_outer_iter):
            x0 = pack(cur)
            Rc_c = np.ascontiguousarray(R - cur.alpha0[None, :], dtype=np.float64)
            WRc_c = np.ascontiguousarray(Rc_c @ self.W.T, dtype=np.float64)
            Bu_lam_c = np.ascontiguousarray((U + sig2_u * cur.lam[None, :]) @ cur.B.T, dtype=np.float64)
            C0_inv_c = np.ascontiguousarray(np.linalg.inv(cur.C0), dtype=np.float64)
            _, logdet_C0 = np.linalg.slogdet(cur.C0)
            logdet_C0_f = float(logdet_C0)

            def neg_ll(x: np.ndarray) -> float:
                nu = float(x[0])
                const_ll = (
                    special.gammaln(0.5 * (nu + N))
                    - special.gammaln(0.5 * nu)
                    - 0.5 * N * np.log(np.pi * (nu - 2.0))
                )
                idx = 6
                oh = x[idx : idx + N]; idx += N
                ph = x[idx : idx + N]; idx += N
                ah = x[idx : idx + N]; idx += N
                dh = x[idx : idx + N]; idx += N
                gh = x[idx : idx + N]
                ll_val = _sas_np_loglik_kernel(
                    Rc_c, WRc_c, Bu_lam_c,
                    psi_tot_c, psi_neg_c, psi_pos_c,
                    C0_inv_c, logdet_C0_f, eig_re_c, eig_im_c,
                    nu, rho_max_f, float(const_ll),
                    float(x[1]), float(x[2]), float(x[3]),
                    float(x[4]) if inc_sg else 0.0,
                    float(x[5]) if inc_sg else 0.0,
                    oh, ph, ah, dh, gh, inc_sg, inc_lv,
                )
                val = -float(ll_val)
                return val if np.isfinite(val) else 1e12

            res = optimize.minimize(
                neg_ll, x0, method="L-BFGS-B", bounds=bounds,
                options={"maxiter": max_lbfgs_iter, "ftol": 1e-6},
            )
            cur = unpack(res.x, cur)
            filt = self.filter_states(R, U, cur, sig2_u=sig2_u)

            alpha0_new, B_new, lam_new, C0_new = self._fit_linear_block_irls(
                R, U, filt["rho"], filt["h"], filt["w_t"], sig2_u
            )
            cur = SASNPParams(
                alpha0=alpha0_new, B=B_new, lam=lam_new, C0=C0_new,
                nu=cur.nu, omega_rho=cur.omega_rho, phi_rho=cur.phi_rho, a_rho=cur.a_rho,
                gamma_rho_neg=cur.gamma_rho_neg, gamma_rho_pos=cur.gamma_rho_pos,
                omega_h=cur.omega_h, phi_h=cur.phi_h, a_h=cur.a_h,
                delta_h=cur.delta_h, gamma_h=cur.gamma_h,
                shock_vol_params=shock_vol_params,
            )

        final_filt = self.filter_states(R, U, cur, sig2_u=sig2_u)
        self.params_ = cur
        self.loglik_ = float(final_filt["loglik"])
        return cur

    def conditional_moments(
        self,
        rho: float,
        h: np.ndarray,
        sig2_u_t: np.ndarray | None = None,
        params: SASNPParams | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Exact structural variance and SDF risk-premium decomposition."""
        p = params if params is not None else self.params_
        assert p is not None
        I_N = np.eye(self.N)
        M_mat = np.linalg.inv(I_N - rho * self.W)
        sd = np.exp(h)
        Omega_t = np.outer(sd, sd) * p.C0

        if sig2_u_t is None:
            sig2_u_t = np.ones(p.B.shape[1])
        Sigma_u_t = np.diag(sig2_u_t)
        BSuBt = p.B @ Sigma_u_t @ p.B.T

        mu_direct = p.B @ (sig2_u_t * p.lam)
        mu_net = (M_mat - I_N) @ mu_direct
        mu_tot = p.alpha0 + mu_direct + mu_net

        Sigma_tot = M_mat @ (BSuBt + Omega_t) @ M_mat.T
        Sigma_tot = 0.5 * (Sigma_tot + Sigma_tot.T)

        tr_tot = float(np.trace(Sigma_tot))
        tr_direct_shock = float(np.trace(BSuBt))
        tr_net_shock = float(np.trace(M_mat @ BSuBt @ M_mat.T) - tr_direct_shock)
        tr_idio = float(np.trace(Omega_t))
        tr_contagion = float(np.trace(M_mat @ Omega_t @ M_mat.T) - tr_idio)

        nasi = (tr_net_shock + tr_contagion) / max(tr_tot, 1e-12)
        shock_share = (tr_direct_shock + tr_net_shock) / max(tr_tot, 1e-12)

        return {
            "mu": mu_tot,
            "mu_direct": mu_direct,
            "mu_net": mu_net,
            "Sigma": Sigma_tot,
            "M_mat": M_mat,
            "nasi": nasi,
            "shock_share": shock_share,
            "tr_direct_shock": tr_direct_shock,
            "tr_net_shock": tr_net_shock,
            "tr_idio": tr_idio,
            "tr_contagion": tr_contagion,
        }


# ---------------------------------------------------------------------------
# Pillar 2: Expanding-Window Predictive Covariance & Tail-Risk Filter
# ---------------------------------------------------------------------------
def run_expanding_sas_np_predictive(
    R: np.ndarray,
    U: np.ndarray,
    W: np.ndarray,
    start_idx: int = 1000,
    reest_freq: int = 252,
    include_shock_gate: bool = True,
    damped_shock_gate: bool = False,
) -> dict[str, np.ndarray]:
    """
    Strictly causal expanding-window one-step-ahead predictive density & covariance filter
    for SAS-NP (and its shock-gate-free ablation GAS-t Net when include_shock_gate=False).

    When damped_shock_gate=True, applies smooth concave saturation 2*tanh(psi/2) to
    centered shock energies to prevent post-extreme-shock variance overshooting.
    """
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    nu_fc = np.zeros(T_oos)
    madc_fc = np.zeros(T_oos)

    signs = np.array([1.0, 1.0, -1.0, 1.0])[: U.shape[1]]
    signed_u = U * signs[None, :]
    adv_sq = np.where(signed_u > 0.0, U ** 2, 0.0)
    raw_psi_tot = np.log1p(np.mean(U ** 2, axis=1))
    raw_psi_neg = np.log1p(np.mean(adv_sq, axis=1))
    W_c = np.ascontiguousarray(W, dtype=np.float64)

    for blk_start in range(start_idx, T, reest_freq):
        blk_end = min(blk_start + reest_freq, T)
        psi_tot = raw_psi_tot[:blk_end] - np.mean(raw_psi_tot[:blk_start])
        psi_neg = raw_psi_neg[:blk_end] - np.mean(raw_psi_neg[:blk_start])
        if damped_shock_gate:
            psi_tot = 2.0 * np.tanh(0.5 * psi_tot)
            psi_neg = 2.0 * np.tanh(0.5 * psi_neg)
        psi_tot = np.ascontiguousarray(psi_tot, dtype=np.float64)
        psi_neg = np.ascontiguousarray(psi_neg, dtype=np.float64)

        R_tr = R[:blk_start]
        mu_vec = np.mean(R_tr, axis=0)
        h_blk = np.zeros((blk_end, N))

        for i in range(N):
            ri_tr = np.ascontiguousarray(R_tr[:, i] - mu_vec[i], dtype=np.float64)
            ri_all = np.ascontiguousarray(R[:blk_end, i] - mu_vec[i], dtype=np.float64)
            om0 = float(np.log(np.std(ri_tr) + 1e-4))

            def obj_i(x):
                nu_i, om, phi, a, d, g = [float(v) for v in x]
                if nu_i <= 2.3 or phi < 0.6 or phi >= 0.999 or a < 0.0:
                    return 1e12
                c = (
                    special.gammaln(0.5 * (nu_i + 1.0))
                    - special.gammaln(0.5 * nu_i)
                    - 0.5 * np.log(np.pi * (nu_i - 2.0))
                )
                return -(len(ri_tr) * c + _univ_sas_gas_nll(ri_tr, psi_tot[:blk_start], nu_i, om, phi, a, d, g, include_shock_gate))

            bnds = [
                (2.5, 40.0), (-3.0, 3.0), (0.70, 0.998), (0.001, 0.25), (-0.10, 0.20),
                (-0.15, 0.25) if include_shock_gate else (0.0, 0.0),
            ]
            res_i = optimize.minimize(
                obj_i,
                [7.0, om0, 0.97, 0.04, 0.02, 0.02 if include_shock_gate else 0.0],
                method="L-BFGS-B",
                bounds=bnds,
                options={"maxiter": 50},
            )
            nu_i, om, phi, a, d, g = [float(v) for v in res_i.x]
            h_blk[:, i] = _univ_sas_gas_filter(ri_all, psi_tot, nu_i, om, phi, a, d, g, include_shock_gate)

        Z_blk = (R[:blk_end] - mu_vec[None, :]) * np.exp(-h_blk)
        Z_tr = np.ascontiguousarray(Z_blk[:blk_start], dtype=np.float64)
        C0 = np.corrcoef(Z_tr, rowvar=False)
        C0 = np.ascontiguousarray(0.98 * (0.5 * (C0 + C0.T)) + 0.02 * np.eye(N), dtype=np.float64)

        def obj_c(x):
            nu_m, a_c, b_c, g_c = [float(v) for v in x]
            if nu_m <= 2.5 or a_c < 1e-4 or b_c < 0.5 or a_c + b_c >= 0.996:
                return 1e12
            c = (
                special.gammaln(0.5 * (nu_m + N))
                - special.gammaln(0.5 * nu_m)
                - 0.5 * N * np.log(np.pi * (nu_m - 2.0))
            )
            return -(len(Z_tr) * c) + _t_corr_nll(Z_tr, C0, psi_neg[:blk_start], W_c, nu_m, a_c, b_c, g_c, include_shock_gate)

        bnds_c = [
            (3.0, 35.0), (0.002, 0.15), (0.70, 0.985),
            (-0.05, 0.15) if include_shock_gate else (0.0, 0.0),
        ]
        res_c = optimize.minimize(
            obj_c,
            [8.0, 0.03, 0.95, 0.01 if include_shock_gate else 0.0],
            method="L-BFGS-B",
            bounds=bnds_c,
            options={"maxiter": 50},
        )
        nu_m, a_c, b_c, g_c = [float(v) for v in res_c.x]

        Q = C0.copy()
        c_bar = 1.0 - a_c - b_c
        for t in range(blk_end):
            d = np.sqrt(np.maximum(np.diag(Q), 1e-8))
            C = Q / np.outer(d, d)
            C = 0.5 * (C + C.T)
            eigvals_c, eigvecs_c = np.linalg.eigh(C)
            if eigvals_c[0] < 1e-4:
                eigvals_c = np.maximum(eigvals_c, 0.0)
                C = (eigvecs_c * eigvals_c[None, :]) @ eigvecs_c.T
                d2 = np.sqrt(np.maximum(np.diag(C), 1e-12))
                C = C / np.outer(d2, d2)
                C = (1.0 - 1e-4) * C + 1e-4 * np.eye(N)
            if t >= blk_start:
                k = t - start_idx
                sd = np.exp(h_blk[t])
                S = np.outer(sd, sd) * C
                cov_fc[k] = 0.5 * (S + S.T)
                mu_fc[k] = mu_vec
                nu_fc[k] = nu_m
                off = C[~np.eye(N, dtype=bool)]
                madc_fc[k] = float(np.mean(np.abs(off)))
            z = Z_blk[t]
            q = float(z @ np.linalg.solve(C + 1e-6 * np.eye(N), z))
            wt = (nu_m + N) / (nu_m - 2.0 + q)
            sh = g_c * psi_neg[t] if include_shock_gate else 0.0
            Q = c_bar * C0 + a_c * wt * np.outer(z, z) + b_c * Q + sh * W

    return {"mu": mu_fc, "cov": cov_fc, "nu": nu_fc, "madc": madc_fc}


def verify_analytical_scores(seed: int = 42) -> tuple[float, float]:
    """Unit test: verify exact analytical scores with non-trivial C0 against central finite differences."""
    rng = np.random.default_rng(seed)
    N, M = 5, 4
    A = rng.normal(size=(N, N))
    W = 0.5 * (A + A.T)
    np.fill_diagonal(W, 0.0)
    W /= np.max(np.abs(np.linalg.eigvals(W)))

    G = rng.normal(size=(N, N))
    C0 = G @ G.T + 2.0 * np.eye(N)
    d = np.sqrt(np.diag(C0))
    C0 = C0 / np.outer(d, d)

    model = SASNPModel(W=W)
    p = SASNPParams(
        alpha0=rng.normal(scale=0.05, size=N),
        B=rng.normal(scale=0.3, size=(N, M)),
        lam=rng.normal(scale=0.1, size=M),
        C0=C0,
        nu=6.5,
        omega_rho=0.25,
        phi_rho=0.95,
        a_rho=0.05,
        gamma_rho_neg=0.03,
        gamma_rho_pos=0.01,
        omega_h=np.zeros(N),
        phi_h=np.full(N, 0.95),
        a_h=np.full(N, 0.04),
        delta_h=np.full(N, 0.02),
        gamma_h=np.full(N, 0.02),
    )

    R = rng.normal(size=(1, N))
    U = rng.normal(size=(1, M))
    out = model.filter_states(R, U, p)
    ana_rho = out["score_rho"][0]
    ana_h = out["score_h"][0]

    eps = 1e-6
    p_plus = SASNPParams(**{**p.__dict__, "omega_rho": p.omega_rho + eps})
    p_minus = SASNPParams(**{**p.__dict__, "omega_rho": p.omega_rho - eps})
    num_rho = (model.filter_states(R, U, p_plus)["ll_t"][0] - model.filter_states(R, U, p_minus)["ll_t"][0]) / (2 * eps)

    num_h = np.zeros(N)
    for i in range(N):
        oh_p = p.omega_h.copy(); oh_p[i] += eps
        oh_m = p.omega_h.copy(); oh_m[i] -= eps
        pp = SASNPParams(**{**p.__dict__, "omega_h": oh_p})
        pm = SASNPParams(**{**p.__dict__, "omega_h": oh_m})
        num_h[i] = (model.filter_states(R, U, pp)["ll_t"][0] - model.filter_states(R, U, pm)["ll_t"][0]) / (2 * eps)

    return float(abs(ana_rho - num_rho)), float(np.max(np.abs(ana_h - num_h)))


if __name__ == "__main__":
    err_rho, err_h = verify_analytical_scores()
    print(f"Analytical score check (with C0): max |err_rho|={err_rho:.2e}, max |err_h|={err_h:.2e}")
    assert err_rho < 1e-7 and err_h < 1e-7
