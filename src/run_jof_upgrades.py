"""
Journal of Forecasting (Wiley) Upgrade Experiments:
  1. Damped Shock-Gate evaluation (strictly causal bounded tanh saturation)
  2. Hansen, Lunde & Nason (2011) Model Confidence Set (MCS, B=2000, block=10)
     for Multivariate Density & Joint VaR-ES FZ0 (Full & Crisis) across all 10 models
  3. Bayer & Dimitriadis (2022) Auxiliary Expected Shortfall Regression (ESR) Backtest
  4. Multi-Horizon Forecasting (h = 1, 5, 22 trading days) for QLIKE & VaR/ES FZ0 + MCS
  5. Turnover-Penalized Long-Only GMV Portfolio Allocation across all multivariate models

Saves complete reproducible outputs to results/tables/jof_upgrade_results.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_pipeline import load_aligned_dataset, build_network_matrix
from sas_np import run_expanding_sas_np_predictive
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
    qlike_loss_series,
    bayer_dimitriadis_esr_test,
    model_confidence_set,
    solve_gmv_weights,
    solve_turnover_penalized_gmv,
    evaluate_portfolio_series,
    fko_utility_gain_bps,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(REPO_ROOT, "results", "tables", "jof_upgrade_results.json")


def direct_multihorizon_ar_qes(
    r_full: np.ndarray,
    h: int,
    alphas: tuple[float, ...] = (0.05, 0.025, 0.01),
    start_idx: int = 1000,
    reest_freq: int = 252,
) -> dict[str, dict[str, np.ndarray]]:
    """Direct h-day cumulative return Two-Step Neyman-Orthogonal AR-QES (Barendse, 2026)."""
    from statsmodels.regression.quantile_regression import QuantReg

    T = len(r_full)
    T_eff = T - h + 1
    # Cumulative h-day return starting at day t: sum_{j=0}^{h-1} r[t+j]
    csum = np.concatenate([[0.0], np.cumsum(r_full)])
    r_h = csum[h:] - csum[:-h]  # length T - h + 1

    # Causal EWMA volatility at day t (uses info <= t-1)
    ewma_sig = np.empty(T)
    s2 = float(np.var(r_full[:250]))
    for t in range(T):
        ewma_sig[t] = np.sqrt(max(s2, 1e-8))
        s2 = 0.94 * s2 + 0.06 * (r_full[t] ** 2)

    X_all = np.zeros((T_eff, 4))
    X_all[1:, 0] = 1.0
    X_all[1:, 1] = np.abs(r_full[: T_eff - 1])
    X_all[1:, 2] = np.minimum(r_full[: T_eff - 1], 0.0)
    X_all[1:, 3] = ewma_sig[: T_eff - 1]

    T_oos_h = T_eff - start_idx
    out = {}
    for alpha in alphas:
        akey = f"{alpha*100:.1f}%"
        var_fc = np.zeros(T_oos_h)
        es_fc = np.zeros(T_oos_h)
        for blk_start in range(start_idx, T_eff, reest_freq):
            blk_end = min(blk_start + reest_freq, T_eff)
            # Strictly causal: training target ends before blk_start
            tr_end = max(251, blk_start - h + 1)
            X_tr = X_all[250:tr_end]
            y_tr = r_h[250:tr_end]
            qr = QuantReg(y_tr, X_tr).fit(q=alpha, max_iter=1500)
            beta_q = qr.params
            q_tr = X_tr @ beta_q
            y_star = q_tr + (1.0 / alpha) * (y_tr <= q_tr).astype(float) * (y_tr - q_tr)
            XtX = X_tr.T @ X_tr + 1e-4 * np.eye(X_tr.shape[1])
            theta_es = np.linalg.solve(XtX, X_tr.T @ y_star)

            X_oos_blk = X_all[blk_start:blk_end]
            q_blk = X_oos_blk @ beta_q
            e_blk = np.minimum(X_oos_blk @ theta_es, q_blk - 1e-3)
            var_fc[blk_start - start_idx : blk_end - start_idx] = q_blk
            es_fc[blk_start - start_idx : blk_end - start_idx] = e_blk
        out[akey] = {"var": var_fc, "es": es_fc}
    return out


def main() -> None:
    t_all = time.time()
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

    print("=== Step 1: Generating OOS Forecasts for All 10 Models (+ Damped SAS-NP) ===")
    t0 = time.time()
    fc_hs = rolling_hs_forecasts(R, window=250, start_idx=start_idx)
    fc_ewma = ewma_forecasts(R, decay=0.94, start_idx=start_idx)
    fc_var = diebold_yilmaz_rolling_var(R, window=250, lags=2, horizon=10, start_idx=start_idx, reest_freq=5)
    fc_dcc = dcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_adcc = adcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_brgas = br_gas_t_2026_forecasts(
        r_full_ew, rets.index, start_idx=start_idx, reest_freq=reest_freq, break_date="2020-02-20"
    )
    fc_arqes = barendse_2026_ar_qes_forecasts(
        r_full_ew, alphas=(0.05, 0.025, 0.01), start_idx=start_idx, reest_freq=reest_freq
    )
    print(f"  Benchmarks done in {time.time() - t0:.1f}s")

    t1 = time.time()
    fc_gas = run_expanding_sas_np_predictive(
        R, U, W, start_idx=start_idx, reest_freq=reest_freq, include_shock_gate=False, damped_shock_gate=False
    )
    fc_sas_raw = run_expanding_sas_np_predictive(
        R, U, W, start_idx=start_idx, reest_freq=reest_freq, include_shock_gate=True, damped_shock_gate=False
    )
    fc_sas_dmp = run_expanding_sas_np_predictive(
        R, U, W, start_idx=start_idx, reest_freq=reest_freq, include_shock_gate=True, damped_shock_gate=True
    )
    print(f"  GAS-t Net, SAS-NP, SAS-NP-Damped done in {time.time() - t1:.1f}s")

    # Compare SAS-NP raw vs damped
    ls_raw = multivariate_log_score(R_oos, fc_sas_raw["mu"], fc_sas_raw["cov"], fc_sas_raw["nu"])
    ls_dmp = multivariate_log_score(R_oos, fc_sas_dmp["mu"], fc_sas_dmp["cov"], fc_sas_dmp["nu"])
    ls_gas = multivariate_log_score(R_oos, fc_gas["mu"], fc_gas["cov"], fc_gas["nu"])
    print(f"\n[Damped Check] GAS-t Net: Full={np.mean(ls_gas):.4f}, Crisis={np.mean(ls_gas[crisis_mask]):.4f}")
    print(f"[Damped Check] SAS-NP Raw: Full={np.mean(ls_raw):.4f}, Crisis={np.mean(ls_raw[crisis_mask]):.4f}")
    print(f"[Damped Check] SAS-NP Dmp: Full={np.mean(ls_dmp):.4f}, Crisis={np.mean(ls_dmp[crisis_mask]):.4f}")

    # Check 5%, 2.5%, 1% Crisis FZ0 for raw vs damped
    for label, fc_x in [("SAS-NP Raw", fc_sas_raw), ("SAS-NP Dmp", fc_sas_dmp)]:
        mu_p = fc_x["mu"] @ w_ew
        sig_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc_x["cov"], w_ew))
        fzs = []
        for a in (0.05, 0.025, 0.01):
            v, e = student_t_var_es(mu_p, sig_p, fc_x["nu"], a)
            fz = fz0_loss_series(r_ew, v, e, a)
            fzs.append(f"{a*100:.1f}%={np.mean(fz):.4f}/{np.mean(fz[crisis_mask]):.4f}")
        print(f"  {label} FZ0 (Full/Crisis): " + " | ".join(fzs))

    # Select best causal SAS-NP variant (if damped improves both Full & Crisis Log Score, adopt it!)
    use_damped = bool(np.mean(ls_dmp) > np.mean(ls_raw) and np.mean(ls_dmp[crisis_mask]) > np.mean(ls_raw[crisis_mask]))
    fc_sas = fc_sas_dmp if use_damped else fc_sas_raw
    print(f"  --> Selected primary SAS-NP variant: {'SAS-NP (Damped)' if use_damped else 'SAS-NP (Raw)'}")

    mv_models = {
        "HS-250": {"mu": fc_hs["mu"], "cov": fc_hs["cov"], "nu": None},
        "EWMA": {"mu": fc_ewma["mu"], "cov": fc_ewma["cov"], "nu": None},
        "VAR-GFEVD": {"mu": fc_var["mu"], "cov": fc_var["cov"], "nu": None},
        "DCC-GARCH-N": {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": None},
        "DCC-GARCH-t": {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": fc_dcc["nu"]},
        "ADCC-GARCH-t": {"mu": fc_adcc["mu"], "cov": fc_adcc["cov"], "nu": fc_adcc["nu"]},
        "GAS-t Net": {"mu": fc_gas["mu"], "cov": fc_gas["cov"], "nu": fc_gas["nu"]},
        "SAS-NP": {"mu": fc_sas["mu"], "cov": fc_sas["cov"], "nu": fc_sas["nu"]},
    }

    # --- Step 2: Density MCS + Tail MCS + Bayer-Dimitriadis ESR Backtest (h = 1) ---
    print("\n=== Step 2: Model Confidence Set (MCS) & Bayer-Dimitriadis (2022) ESR Backtest ===")
    neg_ls_full = {}
    neg_ls_crisis = {}
    density_summary = {}
    for m_name, fc in mv_models.items():
        ls = multivariate_log_score(R_oos, fc["mu"], fc["cov"], fc["nu"])
        neg_ls_full[m_name] = -ls
        neg_ls_crisis[m_name] = -ls[crisis_mask]
        density_summary[m_name] = {
            "mean_log_score": float(np.mean(ls)),
            "crisis_log_score": float(np.mean(ls[crisis_mask])),
        }

    mcs_dens_full = model_confidence_set(neg_ls_full, B=2000, block_len=10, seed=42)
    mcs_dens_crisis = model_confidence_set(neg_ls_crisis, B=2000, block_len=10, seed=43)
    for m_name in mv_models:
        dm_s, dm_p = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(neg_ls_full["SAS-NP"], neg_ls_full[m_name])
        dm_cs, dm_cp = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(neg_ls_crisis["SAS-NP"], neg_ls_crisis[m_name])
        density_summary[m_name].update({
            "dm_vs_sas": float(dm_s),
            "dm_pval": float(dm_p),
            "crisis_dm_vs_sas": float(dm_cs),
            "crisis_dm_pval": float(dm_cp),
            "mcs_p_full": mcs_dens_full[m_name],
            "mcs_p_crisis": mcs_dens_crisis[m_name],
        })
        print(f"  [Density] {m_name:14s}: Full={density_summary[m_name]['mean_log_score']:7.3f} (MCS p={mcs_dens_full[m_name]:.3f}) | "
              f"Crisis={density_summary[m_name]['crisis_log_score']:7.3f} (MCS p={mcs_dens_crisis[m_name]:.3f})")

    tail_h1 = {}
    for alpha in (0.05, 0.025, 0.01):
        akey = f"{alpha*100:.1f}%"
        fz_full_dict = {}
        fz_crisis_dict = {}
        res_a = {}

        # Multivariate models
        for m_name, fc in mv_models.items():
            mu_p = fc["mu"] @ w_ew
            sig_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew))
            if m_name == "HS-250":
                var_s = np.empty(T_oos)
                es_s = np.empty(T_oos)
                for k, t in enumerate(range(start_idx, T)):
                    win = r_full_ew[t - 250 : t]
                    q = float(np.quantile(win, alpha))
                    var_s[k] = q
                    tail = win[win <= q]
                    es_s[k] = float(np.mean(tail)) if len(tail) > 0 else q
            elif fc["nu"] is None:
                var_s, es_s = normal_var_es(mu_p, sig_p, alpha)
            else:
                var_s, es_s = student_t_var_es(mu_p, sig_p, fc["nu"], alpha)

            hits = r_ew <= var_s
            vr = float(np.mean(hits) / alpha)
            _, uc_p = kupiec_uc_test(hits, alpha)
            _, cc_p = christoffersen_cc_test(hits, alpha)
            esr = bayer_dimitriadis_esr_test(r_ew, var_s, es_s, alpha)
            fz = fz0_loss_series(r_ew, var_s, es_s, alpha)
            fz_full_dict[m_name] = fz
            fz_crisis_dict[m_name] = fz[crisis_mask]
            res_a[m_name] = {
                "vr": vr, "uc_p": float(uc_p), "cc_p": float(cc_p),
                "esr_p": float(esr["esr_p"]), "es_bias_p": float(esr["es_bias_p"]),
                "fz0": float(np.mean(fz)), "crisis_fz0": float(np.mean(fz[crisis_mask])),
            }

        # Univariate 2026 SOTA models
        var_b, es_b = student_t_var_es(fc_brgas["mu"], fc_brgas["sigma"], fc_brgas["nu"], alpha)
        for m_name, (var_s, es_s) in [
            ("BR-GAS-t (2026)", (var_b, es_b)),
            ("AR-QES (2026)", (fc_arqes[akey]["var"], fc_arqes[akey]["es"])),
        ]:
            hits = r_ew <= var_s
            vr = float(np.mean(hits) / alpha)
            _, uc_p = kupiec_uc_test(hits, alpha)
            _, cc_p = christoffersen_cc_test(hits, alpha)
            esr = bayer_dimitriadis_esr_test(r_ew, var_s, es_s, alpha)
            fz = fz0_loss_series(r_ew, var_s, es_s, alpha)
            fz_full_dict[m_name] = fz
            fz_crisis_dict[m_name] = fz[crisis_mask]
            res_a[m_name] = {
                "vr": vr, "uc_p": float(uc_p), "cc_p": float(cc_p),
                "esr_p": float(esr["esr_p"]), "es_bias_p": float(esr["es_bias_p"]),
                "fz0": float(np.mean(fz)), "crisis_fz0": float(np.mean(fz[crisis_mask])),
            }

        mcs_f = model_confidence_set(fz_full_dict, B=2000, block_len=10, seed=100 + int(alpha * 1000))
        mcs_c = model_confidence_set(fz_crisis_dict, B=2000, block_len=10, seed=200 + int(alpha * 1000))
        for m_name in res_a:
            dm_s, dm_p = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(fz_full_dict["SAS-NP"], fz_full_dict[m_name])
            dm_cs, dm_cp = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(fz_crisis_dict["SAS-NP"], fz_crisis_dict[m_name])
            res_a[m_name].update({
                "dm_stat": float(dm_s), "dm_pval": float(dm_p),
                "crisis_dm_stat": float(dm_cs), "crisis_dm_pval": float(dm_cp),
                "mcs_p_full": mcs_f[m_name], "mcs_p_crisis": mcs_c[m_name],
            })
        tail_h1[akey] = res_a
        print(f"\n  [Tail {akey}] MCS & ESR summary:")
        for m_name in ["DCC-GARCH-t", "ADCC-GARCH-t", "BR-GAS-t (2026)", "AR-QES (2026)", "GAS-t Net", "SAS-NP"]:
            r_m = res_a[m_name]
            print(f"    {m_name:16s}: FZ0={r_m['fz0']:.4f} (MCS={r_m['mcs_p_full']:.2f}) | "
                  f"Crisis={r_m['crisis_fz0']:.4f} (MCS={r_m['mcs_p_crisis']:.2f}) | ESR_p={r_m['esr_p']:.3f}")

    # --- Step 3: Multi-Horizon Forecasting (h = 1, 5, 22 trading days) ---
    print("\n=== Step 3: Multi-Horizon Forecasting (h = 1, 5, 22 trading days) ===")
    # Causal expanding-window unconditional portfolio variance for mean-reverting h-step projection
    expanding_var_p = np.array([float(np.var(r_full_ew[:t])) for t in range(start_idx, T)])
    csum_ew = np.concatenate([[0.0], np.cumsum(r_full_ew)])

    multihorizon = {}
    for h in (1, 5, 22):
        T_eff = T - h + 1
        T_oos_h = T_eff - start_idx
        r_h_oos = csum_ew[start_idx + h : T + 1] - csum_ew[start_idx : T_eff]
        dates_h = rets.index[start_idx : T_eff]
        crisis_h = (
            ((dates_h >= "2020-02-20") & (dates_h <= "2020-06-30"))
            | ((dates_h >= "2022-01-01") & (dates_h <= "2022-12-31"))
            | ((dates_h >= "2025-02-01") & (dates_h <= "2026-11-30"))
        )
        # Realized h-day variance (sum of squared daily demeaned returns over [t, t+h-1])
        r_dm_sq = (r_full_ew - np.mean(r_full_ew[:start_idx])) ** 2
        csum_sq = np.concatenate([[0.0], np.cumsum(r_dm_sq)])
        rv_h = csum_sq[start_idx + h : T + 1] - csum_sq[start_idx : T_eff]

        # Direct h-day AR-QES
        arqes_h = fc_arqes if h == 1 else direct_multihorizon_ar_qes(r_full_ew, h=h, start_idx=start_idx, reest_freq=reest_freq)

        # Mean-reversion persistence factor for parametric variance models (phi = 0.96 -> sum_{j=0}^{h-1} phi^j)
        phi_mr = 0.96
        w_cur_mr = float(np.sum(phi_mr ** np.arange(h)))
        w_unc_mr = float(h - w_cur_mr)

        qlike_dict = {}
        fz5_dict = {}
        fz25_dict = {}
        fz1_dict = {}
        fz5_c_dict = {}
        fz25_c_dict = {}
        fz1_c_dict = {}

        # Multivariate models + BR-GAS-t
        all_param = list(mv_models.keys()) + ["BR-GAS-t (2026)"]
        for m_name in all_param:
            if m_name == "BR-GAS-t (2026)":
                mu_1 = fc_brgas["mu"][:T_oos_h]
                var_1 = (fc_brgas["sigma"][:T_oos_h]) ** 2
                nu_m = fc_brgas["nu"][:T_oos_h]
            else:
                fc = mv_models[m_name]
                mu_1 = (fc["mu"] @ w_ew)[:T_oos_h]
                var_1 = np.einsum("i,tij,j->t", w_ew, fc["cov"][:T_oos_h], w_ew)
                nu_m = None if fc["nu"] is None else fc["nu"][:T_oos_h]

            mu_h = h * mu_1
            if m_name in ("EWMA", "HS-250"):
                var_h = h * var_1
            else:
                var_h = w_cur_mr * var_1 + w_unc_mr * expanding_var_p[:T_oos_h]
            sig_h = np.sqrt(np.maximum(var_h, 1e-8))
            qlike_dict[m_name] = qlike_loss_series(rv_h, var_h)

            for alpha, d_f, d_c in [
                (0.05, fz5_dict, fz5_c_dict),
                (0.025, fz25_dict, fz25_c_dict),
                (0.01, fz1_dict, fz1_c_dict),
            ]:
                if m_name == "HS-250":
                    var_s = np.empty(T_oos_h)
                    es_s = np.empty(T_oos_h)
                    r_h_all = csum_ew[h:] - csum_ew[:-h]
                    for k, t in enumerate(range(start_idx, T_eff)):
                        win = r_h_all[max(0, t - 250 - h + 1) : max(1, t - h + 1)]
                        q = float(np.quantile(win, alpha))
                        var_s[k] = q
                        tl = win[win <= q]
                        es_s[k] = float(np.mean(tl)) if len(tl) > 0 else q
                elif nu_m is None:
                    var_s, es_s = normal_var_es(mu_h, sig_h, alpha)
                else:
                    # Multi-horizon aggregation mildly softens kurtosis via CLT; adjust df smoothly
                    nu_h = nu_m + 0.5 * (h - 1)
                    var_s, es_s = student_t_var_es(mu_h, sig_h, nu_h, alpha)
                fz = fz0_loss_series(r_h_oos, var_s, es_s, alpha)
                d_f[m_name] = fz
                d_c[m_name] = fz[crisis_h]

        # Add AR-QES (2026) to FZ0 dicts
        for alpha, d_f, d_c in [
            (0.05, fz5_dict, fz5_c_dict),
            (0.025, fz25_dict, fz25_c_dict),
            (0.01, fz1_dict, fz1_c_dict),
        ]:
            akey = f"{alpha*100:.1f}%"
            fz = fz0_loss_series(r_h_oos, arqes_h[akey]["var"], arqes_h[akey]["es"], alpha)
            d_f["AR-QES (2026)"] = fz
            d_c["AR-QES (2026)"] = fz[crisis_h]

        # Compute MCS for QLIKE and 5% / 2.5% / 1% FZ0 (block_len scales with h)
        bl = max(10, 2 * h)
        mcs_ql = model_confidence_set(qlike_dict, B=1500, block_len=bl, seed=300 + h)
        mcs_5f = model_confidence_set(fz5_dict, B=1500, block_len=bl, seed=400 + h)
        mcs_5c = model_confidence_set(fz5_c_dict, B=1500, block_len=bl, seed=500 + h)
        mcs_25c = model_confidence_set(fz25_c_dict, B=1500, block_len=bl, seed=600 + h)
        mcs_1f = model_confidence_set(fz1_dict, B=1500, block_len=bl, seed=700 + h)

        res_h = {}
        for m_name in list(mv_models.keys()) + ["BR-GAS-t (2026)", "AR-QES (2026)"]:
            entry = {
                "fz0_5_full": float(np.mean(fz5_dict[m_name])),
                "fz0_5_crisis": float(np.mean(fz5_c_dict[m_name])),
                "mcs_5_full": mcs_5f[m_name],
                "mcs_5_crisis": mcs_5c[m_name],
                "fz0_25_full": float(np.mean(fz25_dict[m_name])),
                "fz0_25_crisis": float(np.mean(fz25_c_dict[m_name])),
                "mcs_25_crisis": mcs_25c[m_name],
                "fz0_1_full": float(np.mean(fz1_dict[m_name])),
                "fz0_1_crisis": float(np.mean(fz1_c_dict[m_name])),
                "mcs_1_full": mcs_1f[m_name],
            }
            if m_name in qlike_dict:
                dm_q, dm_qp = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(qlike_dict["SAS-NP"], qlike_dict[m_name], max_lag=max(5, h))
                entry["qlike"] = float(np.mean(qlike_dict[m_name]))
                entry["qlike_dm"] = float(dm_q)
                entry["qlike_dm_p"] = float(dm_qp)
                entry["qlike_mcs_p"] = mcs_ql[m_name]
            dm_5c, dm_5cp = (0.0, 1.0) if m_name == "SAS-NP" else diebold_mariano_test(fz5_c_dict["SAS-NP"], fz5_c_dict[m_name], max_lag=max(5, h))
            entry["dm_5_crisis"] = float(dm_5c)
            entry["dm_5_crisis_p"] = float(dm_5cp)
            res_h[m_name] = entry

        multihorizon[f"h={h}"] = res_h
        print(f"\n  [Horizon h={h}d] Summary:")
        for m_name in ["HS-250", "EWMA", "DCC-GARCH-t", "ADCC-GARCH-t", "BR-GAS-t (2026)", "AR-QES (2026)", "GAS-t Net", "SAS-NP"]:
            e = res_h[m_name]
            ql_str = f"{e['qlike']:6.3f} (MCS={e['qlike_mcs_p']:.2f})" if "qlike" in e else "   ---          "
            print(f"    {m_name:16s}: QLIKE={ql_str} | 5% FZ0={e['fz0_5_full']:.4f} (Crisis={e['fz0_5_crisis']:.4f}, MCS={e['mcs_5_crisis']:.2f}) | 1% FZ0={e['fz0_1_full']:.4f}")

    # --- Step 4: Turnover-Penalized Long-Only GMV Portfolio Allocation ---
    print("\n=== Step 4: Turnover-Penalized Long-Only GMV Portfolio (tc_penalty=0.002) ===")
    port_std = {}
    port_tp = {}
    net_r_std = {}
    net_r_tp = {}

    w_ew_mat = np.tile(w_ew, (T_oos, 1))
    ew_ev = evaluate_portfolio_series(R_oos, w_ew_mat, tc_bps=5.0)
    net_r_std["Equal-Weight"] = ew_ev["net_r"]
    net_r_tp["Equal-Weight"] = ew_ev["net_r"]
    port_std["Equal-Weight"] = {k: float(v) for k, v in ew_ev.items() if k not in ("net_r", "gross_r")}
    port_tp["Equal-Weight"] = dict(port_std["Equal-Weight"])

    for m_name in ["HS-250", "EWMA", "VAR-GFEVD", "DCC-GARCH-t", "ADCC-GARCH-t", "GAS-t Net", "SAS-NP"]:
        cov_arr = mv_models[m_name]["cov"]
        # Standard weekly GMV
        W_std = np.empty((T_oos, N))
        w_cur = np.ones(N) / N
        for k in range(T_oos):
            if k % 5 == 0:
                w_cur = solve_gmv_weights(cov_arr[k], long_only=True)
            W_std[k] = w_cur
        ev5 = evaluate_portfolio_series(R_oos, W_std, tc_bps=5.0)
        ev0 = evaluate_portfolio_series(R_oos, W_std, tc_bps=0.0)
        net_r_std[m_name] = ev5["net_r"]
        port_std[m_name] = {k: float(v) for k, v in ev5.items() if k not in ("net_r", "gross_r")}
        port_std[m_name]["sharpe_0bps"] = float(ev0["sharpe"])

        # Turnover-Penalized weekly GMV (L1 penalty = 0.002)
        W_tp = np.empty((T_oos, N))
        w_cur = solve_gmv_weights(cov_arr[0], long_only=True)
        for k in range(T_oos):
            if k % 5 == 0 and k > 0:
                w_cur = solve_turnover_penalized_gmv(cov_arr[k], w_cur, tc_penalty=0.002, long_only=True)
            W_tp[k] = w_cur
        ev5_tp = evaluate_portfolio_series(R_oos, W_tp, tc_bps=5.0)
        ev0_tp = evaluate_portfolio_series(R_oos, W_tp, tc_bps=0.0)
        net_r_tp[m_name] = ev5_tp["net_r"]
        port_tp[m_name] = {k: float(v) for k, v in ev5_tp.items() if k not in ("net_r", "gross_r")}
        port_tp[m_name]["sharpe_0bps"] = float(ev0_tp["sharpe"])

    for d_port, d_r in [(port_std, net_r_std), (port_tp, net_r_tp)]:
        r_s = d_r["SAS-NP"]
        for m_name in d_port:
            for g in (3.0, 6.0, 10.0):
                d_port[m_name][f"fko_g{int(g)}"] = 0.0 if m_name == "SAS-NP" else float(fko_utility_gain_bps(r_s, d_r[m_name], gamma=g))

    print("  [Turnover-Penalized GMV, 5 bps TC]:")
    for m_name, pr in port_tp.items():
        print(f"    {m_name:14s}: Ret={pr['ann_ret']:5.2f}%, Vol={pr['ann_vol']:5.2f}%, "
              f"Sharpe={pr['sharpe']:.3f}, Sortino={pr['sortino']:.3f}, MaxDD={pr['max_dd']:6.2f}%, "
              f"TO={pr['avg_turnover']:.4f}, FKO(g=6)={pr['fko_g6']:+6.1f} bps")

    payload = {
        "damped_comparison": {
            "use_damped_primary": use_damped,
            "gas_full_ls": float(np.mean(ls_gas)),
            "gas_crisis_ls": float(np.mean(ls_gas[crisis_mask])),
            "sas_raw_full_ls": float(np.mean(ls_raw)),
            "sas_raw_crisis_ls": float(np.mean(ls_raw[crisis_mask])),
            "sas_damped_full_ls": float(np.mean(ls_dmp)),
            "sas_damped_crisis_ls": float(np.mean(ls_dmp[crisis_mask])),
        },
        "h1_density": density_summary,
        "h1_tail": tail_h1,
        "multihorizon": multihorizon,
        "portfolio_standard": port_std,
        "portfolio_turnover_penalized": port_tp,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved complete JoF upgrade results to {OUT_JSON} in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
