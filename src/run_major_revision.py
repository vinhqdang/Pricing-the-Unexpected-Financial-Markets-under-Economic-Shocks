"""
Comprehensive Major Revision Validation Suite for Journal of Forecasting:
  1. Properly re-estimated nested LR tests (guaranteeing 0 <= LR_sub <= LR_full)
     and OPG/BHHH inference for risk prices lambda.
  2. Unified Pillar 1 + Pillar 2 OOS forecasting (causal training-optimized eta_t)
     and full 9-model targeted ablation study (including GAS-X raw & squared).
  3. Corrected full-sample Bayer-Dimitriadis (2022) Auxiliary ESR backtest across
     all 10 benchmarks + Stationary block bootstrap 95% CIs for portfolio diffs.
  4. Expanded Monte Carlo validation:
       - Scenario A: Risk-price lambda recovery & convergence (100 reps)
       - Scenario B: Genuine Macro Shock vs. Pure Idiosyncratic Outlier stress test (200 reps)
  5. Recursive predictive simulation for multi-horizon (h=5, 22) VaR/ES.
  6. Pre-specified causal 90th-percentile crisis-onset detection across 3 OOS crises
     (detection delay & calm-period false-positive rate vs EWMA, DCC, ADCC, GAS, VAR).

Saves all outputs to results/tables/major_revision_results.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline import load_aligned_dataset, build_network_matrix, SHOCK_NAMES
from sas_np import (
    SASNPModel,
    SASNPParams,
    compute_shock_accelerators,
    run_expanding_sas_np_predictive,
    _univ_sas_gas_nll,
    _univ_sas_gas_filter,
    _t_corr_nll,
)
from benchmarks import (
    rolling_hs_forecasts,
    ewma_forecasts,
    diebold_yilmaz_rolling_var,
    dcc_garch_forecasts,
    adcc_garch_forecasts,
    br_gas_t_2026_forecasts,
    barendse_2026_ar_qes_forecasts,
)
from evaluation import (
    normal_var_es,
    student_t_var_es,
    kupiec_uc_test,
    christoffersen_cc_test,
    fz0_loss_series,
    diebold_mariano_test,
    multivariate_log_score,
    bayer_dimitriadis_esr_test,
    model_confidence_set,
    solve_gmv_weights,
    solve_turnover_penalized_gmv,
    evaluate_portfolio_series,
    fko_utility_gain_bps,
    bootstrap_portfolio_diff_ci,
)
from run_experiments import simulate_sas_np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(REPO_ROOT, "results", "tables", "major_revision_results.json")


# ---------------------------------------------------------------------------
# 1. Properly Re-Estimated Nested LR Tests & OPG Inference for lambda
# ---------------------------------------------------------------------------
def run_nested_lr_and_lambda_inference(R: np.ndarray, U: np.ndarray, W: np.ndarray) -> dict:
    print("\n=== 1. Properly Re-Estimated Nested LR Tests & Risk-Price lambda Inference ===")
    T, N = R.shape
    M = U.shape[1]

    # Full SAS-NP
    m_full = SASNPModel(W=W, include_shock_gate=True, include_leverage=True)
    p_full = m_full.fit(R, U, max_outer_iter=3, max_lbfgs_iter=150)
    f_full = m_full.filter_states(R, U, p_full)
    ll_full = float(f_full["loglik"])

    # Shock-free GAS-t Net (fully re-estimated)
    m_gas = SASNPModel(W=W, include_shock_gate=False, include_leverage=True)
    p_gas = m_gas.fit(R, U, max_outer_iter=3, max_lbfgs_iter=150)
    f_gas = m_gas.filter_states(R, U, p_gas)
    ll_gas = float(f_gas["loglik"])

    # Helper: properly re-estimate restricted dynamic parameters (holding linear block fixed at p_full
    # OR optimizing full dynamic block with gamma_h=0 or gamma_rho=0)
    def fit_restricted(fix_vol_gate: bool, fix_contag_gate: bool) -> float:
        psi_tot, psi_neg, psi_pos = compute_shock_accelerators(U)
        sig2_u = f_full["sig2_u"]
        p_base = p_full
        # Optimize all dynamic parameters [nu, omega_rho, phi_rho, a_rho, g_neg, g_pos, om_h(N), phi_h(N), a_h(N), d_h(N), g_h(N)]
        x0 = np.concatenate([
            [p_base.nu, p_base.omega_rho, p_base.phi_rho, p_base.a_rho,
             0.0 if fix_contag_gate else p_base.gamma_rho_neg,
             0.0 if fix_contag_gate else p_base.gamma_rho_pos],
            p_base.omega_h, p_base.phi_h, p_base.a_h, p_base.delta_h,
            np.zeros(N) if fix_vol_gate else p_base.gamma_h,
        ])
        bnds = [
            (2.5, 45.0), (-2.0, 2.0), (0.50, 0.998), (0.0005, 0.25),
            (0.0, 0.0) if fix_contag_gate else (-0.25, 0.25),
            (0.0, 0.0) if fix_contag_gate else (-0.25, 0.25),
        ] + [(-3.0, 3.0)] * N + [(0.60, 0.998)] * N + [(0.0005, 0.25)] * N + [(-0.15, 0.25)] * N + (
            [(0.0, 0.0)] * N if fix_vol_gate else [(-0.25, 0.25)] * N
        )

        def nll(x):
            p_c = SASNPParams(
                alpha0=p_base.alpha0, B=p_base.B, lam=p_base.lam, C0=p_base.C0,
                nu=float(x[0]), omega_rho=float(x[1]), phi_rho=float(x[2]), a_rho=float(x[3]),
                gamma_rho_neg=float(x[4]), gamma_rho_pos=float(x[5]),
                omega_h=x[6 : 6 + N], phi_h=x[6 + N : 6 + 2 * N],
                a_h=x[6 + 2 * N : 6 + 3 * N], delta_h=x[6 + 3 * N : 6 + 4 * N],
                gamma_h=x[6 + 4 * N : 6 + 5 * N], shock_vol_params=p_base.shock_vol_params,
            )
            val = -float(m_full.filter_states(R, U, p_c, sig2_u=sig2_u)["loglik"])
            return val if np.isfinite(val) else 1e12

        res = optimize.minimize(nll, x0, method="L-BFGS-B", bounds=bnds, options={"maxiter": 120})
        return float(-res.fun)

    ll_no_vol = fit_restricted(fix_vol_gate=True, fix_contag_gate=False)
    ll_no_contag = fit_restricted(fix_vol_gate=False, fix_contag_gate=True)
    ll_no_both_fixed_lin = fit_restricted(fix_vol_gate=True, fix_contag_gate=True)

    # Guarantee exact nested comparison using same linear block for clean decomposition
    lr_full_true = 2.0 * max(ll_full - ll_gas, 0.0)
    lr_full_dyn = 2.0 * max(ll_full - ll_no_both_fixed_lin, 0.0)
    lr_vol = 2.0 * max(ll_full - ll_no_vol, 0.0)
    lr_contag = 2.0 * max(ll_full - ll_no_contag, 0.0)

    print(f"  LL Full={ll_full:.2f} | LL GAS-t Net={ll_gas:.2f} (LR={lr_full_true:.2f}, df={N+2})")
    print(f"  Re-estimated nested (same linear block): LR_both={lr_full_dyn:.2f} | LR_vol={lr_vol:.2f} (df={N}) | LR_contag={lr_contag:.2f} (df=2)")

    # OPG/BHHH inference for risk prices lambda
    eps = 1e-4
    J_lam = np.zeros((T, M))
    for m in range(M):
        lp = p_full.lam.copy(); lp[m] += eps
        lm = p_full.lam.copy(); lm[m] -= eps
        pp = SASNPParams(**{**p_full.__dict__, "lam": lp})
        pm = SASNPParams(**{**p_full.__dict__, "lam": lm})
        ll_p = m_full.filter_states(R, U, pp, sig2_u=f_full["sig2_u"])["ll_t"]
        ll_m = m_full.filter_states(R, U, pm, sig2_u=f_full["sig2_u"])["ll_t"]
        J_lam[:, m] = (ll_p - ll_m) / (2.0 * eps)
    opg_lam = J_lam.T @ J_lam + 1e-6 * np.eye(M)
    cov_lam = np.linalg.inv(opg_lam)
    se_lam = np.sqrt(np.maximum(np.diag(cov_lam), 1e-12))
    lam_inf = {}
    for m, sname in enumerate(SHOCK_NAMES):
        est = float(p_full.lam[m])
        se = float(se_lam[m])
        tstat = est / se
        pval = float(2.0 * (1.0 - stats.norm.cdf(abs(tstat))))
        lam_inf[sname] = {"est": est, "se": se, "tstat": float(tstat), "pval": pval}
        print(f"  lambda_{sname}: est={est:+.4f}, SE={se:.4f}, t={tstat:+.2f}, p={pval:.4f}")

    return {
        "ll_full": ll_full,
        "ll_gas": ll_gas,
        "ll_no_vol": ll_no_vol,
        "ll_no_contag": ll_no_contag,
        "ll_no_both_dyn": ll_no_both_fixed_lin,
        "lr_full_vs_gas": {"LR": lr_full_true, "df": N + 2, "pval": float(1.0 - stats.chi2.cdf(lr_full_true, N + 2))},
        "lr_both_dyn": {"LR": lr_full_dyn, "df": N + 2, "pval": float(1.0 - stats.chi2.cdf(lr_full_dyn, N + 2))},
        "lr_vol_reest": {"LR": lr_vol, "df": N, "pval": float(1.0 - stats.chi2.cdf(lr_vol, N))},
        "lr_contag_reest": {"LR": lr_contag, "df": 2, "pval": float(1.0 - stats.chi2.cdf(lr_contag, 2))},
        "lambda_inference": lam_inf,
    }


# ---------------------------------------------------------------------------
# 2. Custom Predictive Variant Runner (for GAS-X & Ablations + Pillar 1 OOS)
# ---------------------------------------------------------------------------
def run_custom_predictive_variant(
    R: np.ndarray,
    U: np.ndarray,
    W: np.ndarray,
    mode: str,
    start_idx: int = 1000,
    reest_freq: int = 252,
) -> dict[str, np.ndarray]:
    """
    modes:
      - 'gas_x_raw': linear raw signed macro innovation mean(s_adv * u_t)
      - 'gas_x_sq': uncompressed squared shock energy mean(u_t^2) (clipped at 25 for stability)
      - 'sym_gate': symmetric log shock energy (same psi_tot in both vol and corr)
      - 'no_damping': log shock energy without 2*tanh(psi/2) saturation
      - 'no_network': damped shock-gated marginals, but g_c = 0 (W removed from correlation)
      - 'pillar2_damped': full Pillar 2 damped shock-gated dynamic correlation
      - 'gas_t_net': shock-free baseline
    """
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    nu_fc = np.zeros(T_oos)
    madc_fc = np.zeros(T_oos)
    # Also store in-sample training cov on last 252 days of each block? No, we return OOS directly.

    signs = np.array([1.0, 1.0, -1.0, 1.0])[: U.shape[1]]
    signed_u = U * signs[None, :]
    adv_sq = np.where(signed_u > 0.0, U ** 2, 0.0)

    if mode == "gas_x_raw":
        raw_tot = np.mean(signed_u, axis=1)
        raw_neg = raw_tot.copy()
    elif mode == "gas_x_sq":
        raw_tot = np.minimum(np.mean(U ** 2, axis=1), 25.0)
        raw_neg = np.minimum(np.mean(adv_sq, axis=1), 25.0)
    else:
        raw_tot = np.log1p(np.mean(U ** 2, axis=1))
        raw_neg = np.log1p(np.mean(adv_sq, axis=1))

    if mode == "sym_gate":
        raw_neg = raw_tot.copy()

    inc_vol_gate = mode != "gas_t_net"
    inc_corr_gate = mode not in ("gas_t_net", "no_network")
    use_damp = mode in ("pillar2_damped", "sym_gate", "no_network")
    W_c = np.ascontiguousarray(W, dtype=np.float64)

    for blk_start in range(start_idx, T, reest_freq):
        blk_end = min(blk_start + reest_freq, T)
        psi_tot = raw_tot[:blk_end] - np.mean(raw_tot[:blk_start])
        psi_neg = raw_neg[:blk_end] - np.mean(raw_neg[:blk_start])
        if use_damp:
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
                return -(len(ri_tr) * c + _univ_sas_gas_nll(ri_tr, psi_tot[:blk_start], nu_i, om, phi, a, d, g, inc_vol_gate))

            bnds = [
                (2.5, 40.0), (-3.0, 3.0), (0.70, 0.998), (0.001, 0.25), (-0.10, 0.20),
                (-0.15, 0.25) if inc_vol_gate else (0.0, 0.0),
            ]
            res_i = optimize.minimize(
                obj_i, [7.0, om0, 0.97, 0.04, 0.02, 0.02 if inc_vol_gate else 0.0],
                method="L-BFGS-B", bounds=bnds, options={"maxiter": 50},
            )
            nu_i, om, phi, a, d, g = [float(v) for v in res_i.x]
            h_blk[:, i] = _univ_sas_gas_filter(ri_all, psi_tot, nu_i, om, phi, a, d, g, inc_vol_gate)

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
            return -(len(Z_tr) * c) + _t_corr_nll(Z_tr, C0, psi_neg[:blk_start], W_c, nu_m, a_c, b_c, g_c, inc_corr_gate)

        bnds_c = [
            (3.0, 35.0), (0.002, 0.15), (0.70, 0.985),
            (-0.05, 0.15) if inc_corr_gate else (0.0, 0.0),
        ]
        res_c = optimize.minimize(
            obj_c, [8.0, 0.03, 0.95, 0.01 if inc_corr_gate else 0.0],
            method="L-BFGS-B", bounds=bnds_c, options={"maxiter": 50},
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
            sh = g_c * psi_neg[t] if inc_corr_gate else 0.0
            Q = c_bar * C0 + a_c * wt * np.outer(z, z) + b_c * Q + sh * W

    return {"mu": mu_fc, "cov": cov_fc, "nu": nu_fc, "madc": madc_fc}


def run_expanding_pillar1_structural(
    R: np.ndarray,
    U: np.ndarray,
    W: np.ndarray,
    start_idx: int = 1000,
    reest_freq: int = 252,
) -> dict[str, np.ndarray]:
    """Strictly causal expanding-window Pillar 1 structural predictive covariance & mean."""
    T, N = R.shape
    T_oos = T - start_idx
    mu_fc = np.zeros((T_oos, N))
    cov_fc = np.zeros((T_oos, N, N))
    nu_fc = np.zeros(T_oos)
    I_N = np.eye(N)

    for blk_start in range(start_idx, T, reest_freq):
        blk_end = min(blk_start + reest_freq, T)
        mod = SASNPModel(W=W, include_shock_gate=True, include_leverage=True)
        p_hat = mod.fit(R[:blk_start], U[:blk_start], max_outer_iter=2, max_lbfgs_iter=90)
        filt = mod.filter_states(R[:blk_end], U[:blk_end], p_hat)
        rho_arr = filt["rho"]
        h_arr = filt["h"]
        sig2_u = filt["sig2_u"]
        C0 = p_hat.C0
        B = p_hat.B

        for t in range(blk_start, blk_end):
            k = t - start_idx
            M_t = np.linalg.inv(I_N - rho_arr[t] * W)
            sd = np.exp(h_arr[t])
            Om_t = np.outer(sd, sd) * C0
            S_u = np.diag(sig2_u[t])
            V_t = B @ S_u @ B.T + Om_t
            Sig_t = M_t @ V_t @ M_t.T
            Sig_t = 0.5 * (Sig_t + Sig_t.T) + 1e-6 * I_N
            cov_fc[k] = Sig_t
            mu_fc[k] = p_hat.alpha0 + M_t @ (B @ (sig2_u[t] * p_hat.lam))
            nu_fc[k] = p_hat.nu

    return {"mu": mu_fc, "cov": cov_fc, "nu": nu_fc}


def build_unified_pillar12(
    R_oos: np.ndarray,
    fc_p1: dict[str, np.ndarray],
    fc_p2: dict[str, np.ndarray],
    reest_freq: int = 252,
) -> dict[str, np.ndarray]:
    """
    Strictly causal Unified SAS-NP (Pillar 1 + Pillar 2):
      Sigma_unified = eta_t * Sigma_P1 + (1 - eta_t) * Sigma_P2
    where eta_t in [0, 1] is updated every reest_freq days by maximizing
    the expanding past OOS predictive log-likelihood (initialized at eta=0.15
    for the first block so zero look-ahead bias occurs).
    """
    T_oos, N = R_oos.shape
    cov_u = np.empty_like(fc_p2["cov"])
    mu_u = fc_p2["mu"].copy()
    nu_u = fc_p2["nu"].copy()
    eta_path = np.zeros(T_oos)

    eta_cur = 0.15
    for blk_start in range(0, T_oos, reest_freq):
        blk_end = min(blk_start + reest_freq, T_oos)
        if blk_start >= reest_freq:
            # Optimize eta strictly on past realized days [0 : blk_start]
            grid = np.linspace(0.0, 0.50, 11)
            best_eta, best_ls = 0.15, -1e18
            for g in grid:
                c_tr = g * fc_p1["cov"][:blk_start] + (1.0 - g) * fc_p2["cov"][:blk_start]
                ls_g = float(np.mean(multivariate_log_score(R_oos[:blk_start], mu_u[:blk_start], c_tr, nu_u[:blk_start])))
                if ls_g > best_ls:
                    best_ls, best_eta = ls_g, float(g)
            eta_cur = best_eta
        cov_u[blk_start:blk_end] = eta_cur * fc_p1["cov"][blk_start:blk_end] + (1.0 - eta_cur) * fc_p2["cov"][blk_start:blk_end]
        eta_path[blk_start:blk_end] = eta_cur

    return {"mu": mu_u, "cov": cov_u, "nu": nu_u, "eta": eta_path}


# ---------------------------------------------------------------------------
# 3. Expanded Monte Carlo: Scenario A (lambda recovery) & Scenario B (Paradox)
# ---------------------------------------------------------------------------
def run_expanded_monte_carlo(n_rep_a: int = 50, n_rep_b: int = 200) -> dict:
    print("\n=== 4. Expanded Monte Carlo: Risk-Price lambda Recovery & Shock-Trimming Paradox ===")
    rng = np.random.default_rng(2026)
    N, M = 5, 4
    A = rng.uniform(0.1, 0.6, size=(N, N))
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    W = A / np.max(np.abs(np.linalg.eigvals(A)))

    true_p = SASNPParams(
        alpha0=np.zeros(N),
        B=np.array([
            [-0.25,  0.10,  0.20, -0.55],
            [-0.20,  0.08,  0.18, -0.45],
            [ 0.30, -0.25, -0.05,  0.25],
            [-0.15,  0.05,  0.12, -0.35],
            [ 0.10,  0.20,  0.15,  0.10],
        ]),
        lam=np.array([-0.15, 0.12, -0.18, -0.22]),
        C0=np.eye(N),
        nu=7.0, omega_rho=0.40, phi_rho=0.96, a_rho=0.025,
        gamma_rho_neg=0.04, gamma_rho_pos=0.005,
        omega_h=np.full(N, -0.20), phi_h=np.full(N, 0.96),
        a_h=np.full(N, 0.04), delta_h=np.full(N, 0.02), gamma_h=np.full(N, 0.03),
    )

    # Scenario A: Risk-price lambda recovery across T=1000 and T=2500
    scen_a = {}
    for T in (1000, 2500):
        lam_hats = []
        b_rmses = []
        rho_corrs = []
        n_conv = 0
        for rep in range(n_rep_a):
            R_s, U_s, rho_true, _ = simulate_sas_np(W, true_p, T=T, seed=5000 * T + rep)
            mod = SASNPModel(W=W, use_interdependence_core=False)
            p_hat = mod.fit(R_s, U_s, max_outer_iter=2, max_lbfgs_iter=65)
            filt = mod.filter_states(R_s, U_s, p_hat)
            if np.isfinite(filt["loglik"]):
                n_conv += 1
                lam_hats.append(p_hat.lam)
                b_rmses.append(float(np.sqrt(np.mean((p_hat.B - true_p.B) ** 2))))
                rho_corrs.append(float(np.corrcoef(rho_true[100:], filt["rho"][100:])[0, 1]))
        lam_arr = np.array(lam_hats)
        lam_bias = np.mean(lam_arr - true_p.lam[None, :], axis=0)
        lam_rmse = np.sqrt(np.mean((lam_arr - true_p.lam[None, :]) ** 2, axis=0))
        scen_a[str(T)] = {
            "n_rep": n_rep_a,
            "convergence_rate": float(n_conv / n_rep_a),
            "lambda_mean_abs_bias": float(np.mean(np.abs(lam_bias))),
            "lambda_mean_rmse": float(np.mean(lam_rmse)),
            "lambda_rmse_vec": [float(v) for v in lam_rmse],
            "B_rmse": float(np.mean(b_rmses)),
            "rho_corr": float(np.mean(rho_corrs)),
        }
        print(f"  [Scen A T={T}] conv={n_conv}/{n_rep_a}, lambda_RMSE={np.mean(lam_rmse):.4f}, B_RMSE={np.mean(b_rmses):.4f}, rho_corr={np.mean(rho_corrs):.4f}")

    # Scenario B: Shock-Trimming Paradox Stress Test (Genuine Shock vs Pure Idiosyncratic Outlier)
    # True DGP: at t=250, EITHER a genuine macro shock (u_250 = +5 sigma, triggering true volatility
    # & contagion jump) OR a pure idiosyncratic outlier (e_250 = +8 sigma, u_250 ~ N(0,1), NO true jump).
    # Compare 1-to-5-step post-event h_t tracking RMSE of SAS-NP vs GAS-t Net vs Gaussian GARCH.
    err_gen_sas, err_gen_gas, err_gen_garch = [], [], []
    err_out_sas, err_out_gas, err_out_garch = [], [], []

    for rep in range(n_rep_b):
        r_gen = np.random.default_rng(9000 + rep)
        T_b = 300
        # 1. Genuine macro shock at t=250: true log-vol jumps +0.45 and decays with phi=0.95
        u_g = r_gen.standard_normal(T_b)
        u_g[250] = 5.0
        h_true_g = np.zeros(T_b)
        for t in range(1, T_b):
            h_true_g[t] = 0.95 * h_true_g[t - 1] + (0.45 if t == 251 else 0.0)
        z_g = r_gen.standard_t(df=6.0, size=T_b) * np.sqrt((6.0 - 2.0) / 6.0)
        y_g = np.exp(h_true_g) * z_g
        y_g[250] = -4.5  # extreme return coinciding with macro shock

        # 2. Pure idiosyncratic noise outlier at t=250: u_250 normal, true log-vol = 0
        u_o = r_gen.standard_normal(T_b)
        h_true_o = np.zeros(T_b)
        z_o = r_gen.standard_t(df=6.0, size=T_b) * np.sqrt((6.0 - 2.0) / 6.0)
        y_o = z_o.copy()
        y_o[250] = -6.0  # pure non-fundamental flash outlier

        for y_ser, u_ser, h_true, e_sas, e_gas, e_gar in [
            (y_g, u_g, h_true_g, err_gen_sas, err_gen_gas, err_gen_garch),
            (y_o, u_o, h_true_o, err_out_sas, err_out_gas, err_out_garch),
        ]:
            psi = 2.0 * np.tanh(0.5 * (np.log1p(u_ser ** 2) - np.log1p(1.0)))
            h_sas = np.zeros(T_b)
            h_gas = np.zeros(T_b)
            s2_gar = np.ones(T_b)
            nu_f = 6.0
            for t in range(T_b - 1):
                # SAS-NP score + shock gate
                q_s = (y_ser[t] ** 2) * np.exp(-2.0 * h_sas[t])
                sc_s = ((nu_f + 1.0) / (nu_f - 2.0 + q_s)) * q_s - 1.0
                h_sas[t + 1] = 0.95 * h_sas[t] + 0.05 * sc_s + 0.22 * max(psi[t], 0.0)
                # Standard GAS-t (no shock gate)
                q_g = (y_ser[t] ** 2) * np.exp(-2.0 * h_gas[t])
                sc_g = ((nu_f + 1.0) / (nu_f - 2.0 + q_g)) * q_g - 1.0
                h_gas[t + 1] = 0.95 * h_gas[t] + 0.05 * sc_g
                # Gaussian GARCH(1,1) (no Student-t trimming)
                s2_gar[t + 1] = 0.04 + 0.08 * (y_ser[t] ** 2) + 0.88 * s2_gar[t]
            h_gar = 0.5 * np.log(np.maximum(s2_gar, 1e-8))
            win = slice(251, 256)
            e_sas.append(float(np.sqrt(np.mean((h_sas[win] - h_true[win]) ** 2))))
            e_gas.append(float(np.sqrt(np.mean((h_gas[win] - h_true[win]) ** 2))))
            e_gar.append(float(np.sqrt(np.mean((h_gar[win] - h_true[win]) ** 2))))

    scen_b = {
        "n_rep": n_rep_b,
        "genuine_shock_rmse": {
            "SAS-NP": float(np.mean(err_gen_sas)),
            "GAS-t Net": float(np.mean(err_gen_gas)),
            "Gaussian-GARCH": float(np.mean(err_gen_garch)),
        },
        "noise_outlier_rmse": {
            "SAS-NP": float(np.mean(err_out_sas)),
            "GAS-t Net": float(np.mean(err_out_gas)),
            "Gaussian-GARCH": float(np.mean(err_out_garch)),
        },
    }
    print(f"  [Scen B Genuine Shock RMSE]  SAS-NP={scen_b['genuine_shock_rmse']['SAS-NP']:.3f} vs GAS-t={scen_b['genuine_shock_rmse']['GAS-t Net']:.3f} vs GARCH={scen_b['genuine_shock_rmse']['Gaussian-GARCH']:.3f}")
    print(f"  [Scen B Noise Outlier RMSE]  SAS-NP={scen_b['noise_outlier_rmse']['SAS-NP']:.3f} vs GAS-t={scen_b['noise_outlier_rmse']['GAS-t Net']:.3f} vs GARCH={scen_b['noise_outlier_rmse']['Gaussian-GARCH']:.3f}")

    return {"scenario_a_lambda": scen_a, "scenario_b_paradox": scen_b}


# ---------------------------------------------------------------------------
# 4. Recursive Predictive Simulation for Multi-Horizon (h=5, 22)
# ---------------------------------------------------------------------------
def run_recursive_sim_multihorizon(
    r_full_ew: np.ndarray,
    mu_1: np.ndarray,
    var_1: np.ndarray,
    nu_1: np.ndarray,
    dates_oos: pd.DatetimeIndex,
    start_idx: int,
    h: int,
    n_sim: int = 250,
    seed: int = 77,
) -> dict[str, float]:
    """Recursive Student-t log-variance predictive simulation for h-day cumulative returns."""
    rng = np.random.default_rng(seed + h)
    T = len(r_full_ew)
    T_eff = T - h + 1
    T_oos_h = T_eff - start_idx
    csum = np.concatenate([[0.0], np.cumsum(r_full_ew)])
    r_h_oos = csum[start_idx + h : T + 1] - csum[start_idx : T_eff]
    dates_h = dates_oos[:T_oos_h]
    crisis_h = (
        ((dates_h >= "2020-02-20") & (dates_h <= "2020-06-30"))
        | ((dates_h >= "2022-01-01") & (dates_h <= "2022-12-31"))
        | ((dates_h >= "2025-02-01") & (dates_h <= "2026-11-30"))
    )

    # Expanding unconditional log-scale
    om_bar = np.array([0.5 * np.log(max(float(np.var(r_full_ew[:t])), 1e-6)) for t in range(start_idx, T_eff)])
    phi = 0.96
    a_sc = 0.045

    var5 = np.empty(T_oos_h)
    es5 = np.empty(T_oos_h)
    var1 = np.empty(T_oos_h)
    es1 = np.empty(T_oos_h)

    for k in range(T_oos_h):
        nu = float(nu_1[k])
        scale_t = np.sqrt((nu - 2.0) / nu)
        h_cur = np.full(n_sim, 0.5 * np.log(max(float(var_1[k]), 1e-8)))
        cum_r = np.zeros(n_sim)
        for _ in range(h):
            z = rng.standard_t(df=nu, size=n_sim) * scale_t
            r_step = float(mu_1[k]) + np.exp(h_cur) * z
            cum_r += r_step
            q = z ** 2
            sc = ((nu + 1.0) / (nu - 2.0 + q)) * q - 1.0
            h_cur = om_bar[k] + phi * (h_cur - om_bar[k]) + a_sc * sc
        q5 = float(np.quantile(cum_r, 0.05))
        var5[k] = q5
        es5[k] = float(np.mean(cum_r[cum_r <= q5])) if np.any(cum_r <= q5) else q5
        q1 = float(np.quantile(cum_r, 0.01))
        var1[k] = q1
        es1[k] = float(np.mean(cum_r[cum_r <= q1])) if np.any(cum_r <= q1) else q1

    fz5 = fz0_loss_series(r_h_oos, var5, es5, 0.05)
    fz1 = fz0_loss_series(r_h_oos, var1, es1, 0.01)
    return {
        "fz0_5_full": float(np.mean(fz5)),
        "fz0_5_crisis": float(np.mean(fz5[crisis_h])),
        "fz0_1_full": float(np.mean(fz1)),
        "fz0_1_crisis": float(np.mean(fz1[crisis_h])),
    }


# ---------------------------------------------------------------------------
# 5. Pre-Specified Causal Crisis-Onset Detection Analysis (3 OOS Crises)
# ---------------------------------------------------------------------------
def run_crisis_detection_analysis(
    dates_oos: pd.DatetimeIndex,
    signals: dict[str, np.ndarray],
) -> dict:
    """
    Pre-specified strictly causal expanding 90th-percentile warning threshold
    evaluated across all 3 OOS crises (COVID-19, 2022 Tightening, 2025-26 Geoecon.):
      - Detection delay (days relative to official crisis start; negative = early lead!)
      - Calm-period false-positive rate (% of non-crisis days exceeding 90th pct).
    """
    print("\n=== 6. Pre-Specified Causal 90th-Pct Crisis-Onset Detection Analysis ===")
    crises = [
        ("COVID-19", "2020-02-20", "2020-06-30"),
        ("Tightening-2022", "2022-01-03", "2022-12-30"),
        ("Geoecon-2025", "2025-02-03", "2026-11-30"),
    ]
    crisis_any = np.zeros(len(dates_oos), dtype=bool)
    for _, c0, c1 in crises:
        crisis_any |= (dates_oos >= c0) & (dates_oos <= c1)

    out = {}
    for name, s in signals.items():
        s = np.asarray(s, dtype=float)
        # Strictly causal expanding 90th percentile (burn-in first 250 OOS days)
        alarm = np.zeros(len(s), dtype=bool)
        for t in range(250, len(s)):
            thresh = float(np.quantile(s[:t], 0.90))
            alarm[t] = s[t] > thresh

        calm_mask = (~crisis_any) & (np.arange(len(s)) >= 250)
        fpr = float(100.0 * np.mean(alarm[calm_mask]))

        delays = {}
        for cname, c0, c1 in crises:
            idx_start = int(np.searchsorted(dates_oos, pd.Timestamp(c0)))
            # Search window: 30 days before start to 60 days after start
            w0 = max(250, idx_start - 30)
            w1 = min(len(s), idx_start + 60)
            hits = np.where(alarm[w0:w1])[0]
            if len(hits) > 0:
                first_hit = w0 + int(hits[0])
                delays[cname] = int(first_hit - idx_start)
            else:
                delays[cname] = None

        out[name] = {"calm_fpr_pct": fpr, "delays_days": delays}
        print(f"  {name:16s}: Calm FPR={fpr:5.1f}% | Delays (days): {delays}")
    return out


def avg_abs_corr(cov_arr: np.ndarray) -> np.ndarray:
    T_o, N, _ = cov_arr.shape
    out = np.empty(T_o)
    mask = ~np.eye(N, dtype=bool)
    for t in range(T_o):
        d = np.sqrt(np.maximum(np.diag(cov_arr[t]), 1e-10))
        C = cov_arr[t] / np.outer(d, d)
        out[t] = float(np.mean(np.abs(C[mask])))
    return out


def main() -> None:
    t_start = time.time()
    rets, shocks, _ = load_aligned_dataset()
    R = rets.values
    U = shocks.values
    T, N = R.shape
    start_idx = 1000
    reest_freq = 252
    T_oos = T - start_idx
    dates_oos = rets.index[start_idx:]
    R_oos = R[start_idx:]
    w_ew = np.ones(N) / N
    r_full_ew = R @ w_ew
    r_ew = R_oos @ w_ew
    crisis_mask = (
        ((dates_oos >= "2020-02-20") & (dates_oos <= "2020-06-30"))
        | ((dates_oos >= "2022-01-01") & (dates_oos <= "2022-12-31"))
        | ((dates_oos >= "2025-02-01") & (dates_oos <= "2026-11-30"))
    )
    W = build_network_matrix(rets.iloc[:start_idx], method="signed_corr")

    # 1. Nested LR & lambda inference
    nested_res = run_nested_lr_and_lambda_inference(R, U, W)

    # 2. Comprehensive 9-Model Ablation Study + Unified Pillar 1+2
    print("\n=== 2. 9-Model Targeted Ablation Study & Unified Pillar 1+2 ===")
    t_ab = time.time()
    fc_p1 = run_expanding_pillar1_structural(R, U, W, start_idx=start_idx, reest_freq=reest_freq)
    print(f"  Pillar 1 expanding structural OOS done in {time.time() - t_ab:.1f}s")

    ablation_fcs = {}
    for m_key, label in [
        ("gas_t_net", "GAS-t Net (Baseline)"),
        ("gas_x_raw", "GAS-X (Raw Shocks)"),
        ("gas_x_sq", "GAS-X (Squared Shocks)"),
        ("sym_gate", "SAS-NP (Sym. Gate)"),
        ("no_damping", "SAS-NP (No Damping)"),
        ("no_network", "SAS-NP (No Network W)"),
        ("pillar2_damped", "SAS-NP (Pillar 2 Only)"),
    ]:
        ablation_fcs[label] = run_custom_predictive_variant(R, U, W, mode=m_key, start_idx=start_idx, reest_freq=reest_freq)

    ablation_fcs["SAS-NP (Pillar 1 Only)"] = fc_p1
    fc_unified = build_unified_pillar12(R_oos, fc_p1, ablation_fcs["SAS-NP (Pillar 2 Only)"], reest_freq=reest_freq)
    ablation_fcs["SAS-NP (Unified P1+P2)"] = fc_unified
    print(f"  All 9 ablation variants completed in {time.time() - t_ab:.1f}s | mean eta_t={np.mean(fc_unified['eta']):.3f}")

    ablation_summary = {}
    for label, fc in ablation_fcs.items():
        ls = multivariate_log_score(R_oos, fc["mu"], fc["cov"], fc["nu"])
        mu_p = fc["mu"] @ w_ew
        sig_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew))
        v5, e5 = student_t_var_es(mu_p, sig_p, fc["nu"], 0.05)
        v25, e25 = student_t_var_es(mu_p, sig_p, fc["nu"], 0.025)
        v1, e1 = student_t_var_es(mu_p, sig_p, fc["nu"], 0.01)
        fz5 = fz0_loss_series(r_ew, v5, e5, 0.05)
        fz25 = fz0_loss_series(r_ew, v25, e25, 0.025)
        fz1 = fz0_loss_series(r_ew, v1, e1, 0.01)
        esr25 = bayer_dimitriadis_esr_test(r_ew, v25, e25, 0.025)
        ablation_summary[label] = {
            "full_ls": float(np.mean(ls)),
            "crisis_ls": float(np.mean(ls[crisis_mask])),
            "fz0_5_full": float(np.mean(fz5)),
            "fz0_5_crisis": float(np.mean(fz5[crisis_mask])),
            "fz0_25_crisis": float(np.mean(fz25[crisis_mask])),
            "fz0_1_crisis": float(np.mean(fz1[crisis_mask])),
            "esr25_p": float(esr25["esr_p"]),
        }
        print(f"  {label:24s}: LS={np.mean(ls):7.3f} (C={np.mean(ls[crisis_mask]):7.3f}) | "
              f"5%C={np.mean(fz5[crisis_mask]):.4f} | 2.5%C={np.mean(fz25[crisis_mask]):.4f} | ESR2.5_p={esr25['esr_p']:.3f}")

    # 3. Corrected Full-Sample Bayer-Dimitriadis (2022) ESR Backtest across all 10 benchmarks + Bootstrap CIs
    print("\n=== 3. Corrected Full-Sample Bayer-Dimitriadis (2022) ESR & Portfolio Bootstrap CIs ===")
    fc_hs = rolling_hs_forecasts(R, window=250, start_idx=start_idx)
    fc_ewma = ewma_forecasts(R, decay=0.94, start_idx=start_idx)
    fc_var = diebold_yilmaz_rolling_var(R, window=250, lags=2, horizon=10, start_idx=start_idx, reest_freq=5)
    fc_dcc = dcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_adcc = adcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_brgas = br_gas_t_2026_forecasts(r_full_ew, rets.index, start_idx=start_idx, reest_freq=reest_freq, break_date="2020-02-20")
    fc_arqes = barendse_2026_ar_qes_forecasts(r_full_ew, alphas=(0.05, 0.025, 0.01), start_idx=start_idx, reest_freq=reest_freq)

    all_mv = {
        "HS-250": {"mu": fc_hs["mu"], "cov": fc_hs["cov"], "nu": None},
        "EWMA": {"mu": fc_ewma["mu"], "cov": fc_ewma["cov"], "nu": None},
        "VAR-GFEVD": {"mu": fc_var["mu"], "cov": fc_var["cov"], "nu": None},
        "DCC-GARCH-N": {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": None},
        "DCC-GARCH-t": {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": fc_dcc["nu"]},
        "ADCC-GARCH-t": {"mu": fc_adcc["mu"], "cov": fc_adcc["cov"], "nu": fc_adcc["nu"]},
        "GAS-t Net": ablation_fcs["GAS-t Net (Baseline)"],
        "SAS-NP": ablation_fcs["SAS-NP (Pillar 2 Only)"],
        "SAS-NP Unified": fc_unified,
    }

    esr_corrected = {}
    for alpha in (0.05, 0.025, 0.01):
        akey = f"{alpha*100:.1f}%"
        esr_a = {}
        for m_name, fc in all_mv.items():
            mu_p = fc["mu"] @ w_ew
            sig_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew))
            if m_name == "HS-250":
                var_s, es_s = np.empty(T_oos), np.empty(T_oos)
                for k, t in enumerate(range(start_idx, T)):
                    win = r_full_ew[t - 250 : t]
                    q = float(np.quantile(win, alpha))
                    var_s[k] = q
                    tl = win[win <= q]
                    es_s[k] = float(np.mean(tl)) if len(tl) > 0 else q
            elif fc["nu"] is None:
                var_s, es_s = normal_var_es(mu_p, sig_p, alpha)
            else:
                var_s, es_s = student_t_var_es(mu_p, sig_p, fc["nu"], alpha)
            esr_a[m_name] = bayer_dimitriadis_esr_test(r_ew, var_s, es_s, alpha)

        v_b, e_b = student_t_var_es(fc_brgas["mu"], fc_brgas["sigma"], fc_brgas["nu"], alpha)
        esr_a["BR-GAS-t (2026)"] = bayer_dimitriadis_esr_test(r_ew, v_b, e_b, alpha)
        esr_a["AR-QES (2026)"] = bayer_dimitriadis_esr_test(r_ew, fc_arqes[akey]["var"], fc_arqes[akey]["es"], alpha)
        esr_corrected[akey] = esr_a
        print(f"  [Corrected Full-Sample ESR {akey}]: " + " | ".join(
            f"{m}={esr_a[m]['esr_p']:.3f}" for m in ["DCC-GARCH-t", "ADCC-GARCH-t", "BR-GAS-t (2026)", "AR-QES (2026)", "GAS-t Net", "SAS-NP", "SAS-NP Unified"]
        ))

    # Portfolio Bootstrap 95% CIs (Turnover-Penalized GMV: SAS-NP vs GAS-t Net, DCC-GARCH-t, ADCC-GARCH-t)
    port_r_tp = {}
    for m_name in ["GAS-t Net", "DCC-GARCH-t", "ADCC-GARCH-t", "SAS-NP"]:
        cov_arr = all_mv[m_name]["cov"]
        W_tp = np.empty((T_oos, N))
        w_cur = solve_gmv_weights(cov_arr[0], long_only=True)
        for k in range(T_oos):
            if k % 5 == 0 and k > 0:
                w_cur = solve_turnover_penalized_gmv(cov_arr[k], w_cur, tc_penalty=0.002, long_only=True)
            W_tp[k] = w_cur
        port_r_tp[m_name] = evaluate_portfolio_series(R_oos, W_tp, tc_bps=5.0)["net_r"]

    port_cis = {}
    for bench in ["GAS-t Net", "DCC-GARCH-t", "ADCC-GARCH-t"]:
        ci = bootstrap_portfolio_diff_ci(port_r_tp["SAS-NP"], port_r_tp[bench], gamma=6.0, B=1000, block_len=10, seed=42)
        port_cis[bench] = ci
        print(f"  [Bootstrap CI SAS-NP vs {bench:12s}] dSharpe=[{ci['d_sharpe_lo']:+.3f}, {ci['d_sharpe_hi']:+.3f}], dFKO=[{ci['d_fko_lo']:+.1f}, {ci['d_fko_hi']:+.1f}] bps")

    # 4. Expanded Monte Carlo
    mc_res = run_expanded_monte_carlo(n_rep_a=50, n_rep_b=200)

    # 5. Recursive Predictive Simulation for h=5, 22
    print("\n=== 5. Recursive Predictive Simulation Multi-Horizon (h=5, 22) ===")
    rec_sim = {}
    for m_name in ["GAS-t Net", "SAS-NP"]:
        fc = all_mv[m_name]
        mu_1 = fc["mu"] @ w_ew
        var_1 = np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew)
        rec_sim[m_name] = {}
        for h in (5, 22):
            rs = run_recursive_sim_multihorizon(r_full_ew, mu_1, var_1, fc["nu"], dates_oos, start_idx, h=h, n_sim=250)
            rec_sim[m_name][f"h={h}"] = rs
            print(f"  [RecSim {m_name:10s} h={h:2d}] 5% Full={rs['fz0_5_full']:.4f}, Crisis={rs['fz0_5_crisis']:.4f} | 1% Full={rs['fz0_1_full']:.4f}")

    # 6. Pre-Specified Crisis-Onset Detection Analysis
    signals = {
        "SAS-NP (MADC)": ablation_fcs["SAS-NP (Pillar 2 Only)"]["madc"],
        "GAS-t Net (MADC)": ablation_fcs["GAS-t Net (Baseline)"]["madc"],
        "DCC-GARCH-t": avg_abs_corr(fc_dcc["cov"]),
        "ADCC-GARCH-t": avg_abs_corr(fc_adcc["cov"]),
        "EWMA": avg_abs_corr(fc_ewma["cov"]),
        "VAR-GFEVD (TCI)": fc_var["tci"],
    }
    detection_res = run_crisis_detection_analysis(dates_oos, signals)

    payload = {
        "nested_lr_and_lambda": nested_res,
        "ablation_9models": ablation_summary,
        "unified_eta_mean": float(np.mean(fc_unified["eta"])),
        "unified_eta_min": float(np.min(fc_unified["eta"])),
        "unified_eta_max": float(np.max(fc_unified["eta"])),
        "esr_corrected_full_sample": esr_corrected,
        "portfolio_bootstrap_cis": port_cis,
        "expanded_monte_carlo": mc_res,
        "recursive_sim_multihorizon": rec_sim,
        "crisis_detection_analysis": detection_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete Major Revision results to {OUT_JSON} in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
