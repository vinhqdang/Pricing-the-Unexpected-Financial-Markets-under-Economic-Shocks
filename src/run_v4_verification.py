"""
Final V4 Consistency & Joint MCS Verification Script:
  1. Single canonical run on Primary 8-Asset Universe producing exact, bit-consistent
     Full/Crisis Log Scores, 5%/2.5%/1% FZ0 losses, ES-Cal p-values, and Joint MCS p-values
     across ALL main competitors AND strongest ablations (Unified No Shock Gates,
     Conventional GAS+DCC Combo, Unified No Network W=0, Unified FZ0-Opt).
  2. Six-Asset Out-of-Universe Validation (XLF, XLE, XLK, XLV, DBC, FXE) including
     Unified (No Shock Gates) and Conventional GAS-t + DCC-t Combo in a joint 7-model MCS.
Saves to results/tables/v4_canonical_results.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmarks import (
    adcc_garch_forecasts,
    dcc_garch_forecasts,
    diebold_yilmaz_rolling_var,
    ewma_forecasts,
    rolling_hs_forecasts,
)
from data_pipeline import build_network_matrix, load_aligned_dataset
from evaluation import (
    bayer_dimitriadis_esr_test,
    diebold_mariano_test,
    evaluate_portfolio_series,
    fz0_loss_series,
    model_confidence_set,
    multivariate_log_score,
    normal_var_es,
    solve_gmv_weights,
    solve_turnover_penalized_gmv,
    student_t_var_es,
)
from run_final_polish import build_causal_combo, run_expanding_p1_custom
from run_major_revision import run_custom_predictive_variant

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "tables" / "v4_canonical_results.json"


def eval_universe(
    R: np.ndarray,
    U: np.ndarray,
    dates: pd.DatetimeIndex,
    W: np.ndarray,
    include_classical: bool = True,
    start_idx: int = 1000,
    reest_freq: int = 252,
) -> dict:
    T, N = R.shape
    R_oos = R[start_idx:]
    dates_oos = dates[start_idx:]
    w_ew = np.ones(N) / N
    r_ew = R_oos @ w_ew
    crisis_mask = (
        ((dates_oos >= "2020-02-20") & (dates_oos <= "2020-06-30"))
        | ((dates_oos >= "2022-01-01") & (dates_oos <= "2022-12-31"))
        | ((dates_oos >= "2025-02-01") & (dates_oos <= "2026-11-30"))
    )

    fc_dcc = dcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_adcc = adcc_garch_forecasts(R, start_idx=start_idx, reest_freq=reest_freq)
    fc_gas = run_custom_predictive_variant(R, U, W, mode="gas_t_net", start_idx=start_idx, reest_freq=reest_freq)
    fc_p2 = run_custom_predictive_variant(R, U, W, mode="pillar2_damped", start_idx=start_idx, reest_freq=reest_freq)
    fc_p1 = run_expanding_p1_custom(R, U, W, include_shock_gate=True, start_idx=start_idx, reest_freq=reest_freq)
    fc_p1_nogate = run_expanding_p1_custom(R, U, W, include_shock_gate=False, start_idx=start_idx, reest_freq=reest_freq)

    fc_uni_ls = build_causal_combo(R_oos, fc_p1, fc_p2, objective="log_score", reest_freq=reest_freq)
    fc_uni_fz0 = build_causal_combo(R_oos, fc_p1, fc_p2, objective="fz0_5", w_ew=w_ew, reest_freq=reest_freq)
    fc_uni_nogate = build_causal_combo(R_oos, fc_p1_nogate, fc_gas, objective="log_score", reest_freq=reest_freq)
    fc_gas_dcc = build_causal_combo(
        R_oos,
        {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": fc_dcc["nu"]},
        fc_gas,
        objective="log_score",
        reest_freq=reest_freq,
    )

    models: dict[str, dict] = {}
    if include_classical:
        fc_hs = rolling_hs_forecasts(R, window=250, start_idx=start_idx)
        fc_ewma = ewma_forecasts(R, decay=0.94, start_idx=start_idx)
        fc_var = diebold_yilmaz_rolling_var(R, window=250, lags=2, horizon=10, start_idx=start_idx, reest_freq=5)
        models["HS-250"] = {"mu": fc_hs["mu"], "cov": fc_hs["cov"], "nu": None}
        models["EWMA"] = {"mu": fc_ewma["mu"], "cov": fc_ewma["cov"], "nu": None}
        models["VAR-GFEVD"] = {"mu": fc_var["mu"], "cov": fc_var["cov"], "nu": None}
        models["DCC-GARCH-N"] = {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": None}

    models["DCC-GARCH-t"] = {"mu": fc_dcc["mu"], "cov": fc_dcc["cov"], "nu": fc_dcc["nu"]}
    models["ADCC-GARCH-t"] = {"mu": fc_adcc["mu"], "cov": fc_adcc["cov"], "nu": fc_adcc["nu"]}
    models["GAS-t Net"] = fc_gas
    models["SAS-NP (P2)"] = fc_p2
    models["Unified (No Shock Gates)"] = fc_uni_nogate
    models["Conventional GAS+DCC"] = fc_gas_dcc
    models["SAS-NP (Unified, FZ0-Opt)"] = fc_uni_fz0
    models["SAS-NP (Unified, LS-Opt)"] = fc_uni_ls

    loss_ls_full, loss_ls_crisis = {}, {}
    loss_fz5_cr, loss_fz25_cr = {}, {}
    res = {}

    for name, fc in models.items():
        ls = multivariate_log_score(R_oos, fc["mu"], fc["cov"], fc["nu"])
        loss_ls_full[name] = -ls
        loss_ls_crisis[name] = -ls[crisis_mask]

        mu_p = fc["mu"] @ w_ew
        sig_p = np.sqrt(np.einsum("i,tij,j->t", w_ew, fc["cov"], w_ew))
        if fc["nu"] is None:
            v5, e5 = normal_var_es(mu_p, sig_p, 0.05)
            v25, e25 = normal_var_es(mu_p, sig_p, 0.025)
            v1, e1 = normal_var_es(mu_p, sig_p, 0.01)
        else:
            v5, e5 = student_t_var_es(mu_p, sig_p, fc["nu"], 0.05)
            v25, e25 = student_t_var_es(mu_p, sig_p, fc["nu"], 0.025)
            v1, e1 = student_t_var_es(mu_p, sig_p, fc["nu"], 0.01)

        fz5 = fz0_loss_series(r_ew, v5, e5, 0.05)
        fz25 = fz0_loss_series(r_ew, v25, e25, 0.025)
        fz1 = fz0_loss_series(r_ew, v1, e1, 0.01)
        loss_fz5_cr[name] = fz5[crisis_mask]
        loss_fz25_cr[name] = fz25[crisis_mask]
        es25 = bayer_dimitriadis_esr_test(r_ew, v25, e25, 0.025)

        # TP-GMV for out-of-universe table
        tp_sharpe, tp_maxdd = None, None
        if not include_classical:
            W_tp = np.empty((len(R_oos), N))
            w_cur = solve_gmv_weights(fc["cov"][0], long_only=True)
            for k in range(len(R_oos)):
                if k % 5 == 0 and k > 0:
                    w_cur = solve_turnover_penalized_gmv(fc["cov"][k], w_cur, tc_penalty=0.002, long_only=True)
                W_tp[k] = w_cur
            ptp = evaluate_portfolio_series(R_oos, W_tp, tc_bps=5.0)
            tp_sharpe = float(ptp["sharpe"])
            tp_maxdd = float(ptp["max_dd"])

        res[name] = {
            "mean_eta": float(np.mean(fc["eta"])) if "eta" in fc else None,
            "full_ls": float(np.mean(ls)),
            "crisis_ls": float(np.mean(ls[crisis_mask])),
            "fz0_5_full": float(np.mean(fz5)),
            "fz0_5_crisis": float(np.mean(fz5[crisis_mask])),
            "fz0_25_full": float(np.mean(fz25)),
            "fz0_25_crisis": float(np.mean(fz25[crisis_mask])),
            "fz0_1_full": float(np.mean(fz1)),
            "fz0_1_crisis": float(np.mean(fz1[crisis_mask])),
            "es_cal_25_p": float(es25["esr_p"]),
            "tp_sharpe": tp_sharpe,
            "tp_max_dd": tp_maxdd,
        }

    mcs_ls_f = model_confidence_set(loss_ls_full, B=2000, block_len=10, seed=42)
    mcs_ls_c = model_confidence_set(loss_ls_crisis, B=2000, block_len=10, seed=42)
    mcs_fz5_c = model_confidence_set(loss_fz5_cr, B=2000, block_len=10, seed=42)
    mcs_fz25_c = model_confidence_set(loss_fz25_cr, B=2000, block_len=10, seed=42)

    for name in models:
        res[name]["mcs_ls_full_p"] = float(mcs_ls_f[name])
        res[name]["mcs_ls_crisis_p"] = float(mcs_ls_c[name])
        res[name]["mcs_fz5_crisis_p"] = float(mcs_fz5_c[name])
        res[name]["mcs_fz25_crisis_p"] = float(mcs_fz25_c[name])
        dm_s, dm_p = diebold_mariano_test(loss_ls_full["SAS-NP (Unified, LS-Opt)"], loss_ls_full[name]) if name != "SAS-NP (Unified, LS-Opt)" else (0.0, 1.0)
        res[name]["dm_vs_uni_ls_stat"] = float(dm_s)
        res[name]["dm_vs_uni_ls_p"] = float(dm_p)

    return res


def main() -> None:
    t0 = time.time()
    rets, shocks, _ = load_aligned_dataset()
    W = build_network_matrix(rets.iloc[:1000], method="signed_corr")

    print("=== 1. Primary 8-Asset Canonical Joint MCS (Including Strongest Ablations) ===")
    prim = eval_universe(rets.values, shocks.values, rets.index, W, include_classical=True)
    for name, m in prim.items():
        print(f"  {name:27s} | LS={m['full_ls']:7.3f} (MCS={m['mcs_ls_full_p']:.2f}) | CrLS={m['crisis_ls']:7.3f} (MCS={m['mcs_ls_crisis_p']:.2f}) | 5%C={m['fz0_5_crisis']:.4f} ({m['mcs_fz5_crisis_p']:.2f}) | 2.5%C={m['fz0_25_crisis']:.4f} | 1%F={m['fz0_1_full']:.4f} | ES={m['es_cal_25_p']:.3f}")

    print("\n=== 2. Six-Asset Out-of-Universe Validation (Including Strongest Ablations) ===")
    tickers = ["XLF", "XLE", "XLK", "XLV", "DBC", "FXE"]
    px = yf.download(tickers, start="2008-04-01", end="2026-12-01", progress=False)["Close"][tickers].dropna()
    rets_ind = 100.0 * np.log(px / px.shift(1)).dropna()
    raw_irx_path = ROOT / "data" / "raw" / "irx.csv"
    if raw_irx_path.exists():
        irx = pd.read_csv(raw_irx_path, index_col=0, parse_dates=True).iloc[:, 0]
        rf_ser = irx.shift(1).reindex(shocks.index).ffill().fillna(0.0) / 252.0
    else:
        rf_ser = pd.Series(0.0, index=shocks.index)
    common_idx = rets_ind.index.intersection(shocks.index).intersection(rf_ser.index)
    rets_ind = rets_ind.loc[common_idx].sub(rf_ser.loc[common_idx], axis=0)
    U_ind = shocks.loc[common_idx].values
    W_ind = build_network_matrix(rets_ind.iloc[:1000], method="signed_corr")

    indep = eval_universe(rets_ind.values, U_ind, rets_ind.index, W_ind, include_classical=False)
    for name, m in indep.items():
        print(f"  {name:27s} | LS={m['full_ls']:7.3f} (MCS={m['mcs_ls_full_p']:.2f}) | CrLS={m['crisis_ls']:7.3f} (MCS={m['mcs_ls_crisis_p']:.2f}) | 5%C={m['fz0_5_crisis']:.4f} | ES={m['es_cal_25_p']:.3f} | SR={m['tp_sharpe']:.3f} | DD={m['tp_max_dd']:.2f}%")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"primary_joint_mcs": prim, "independent_6asset_joint_mcs": indep}, f, indent=2)
    print(f"\nSaved canonical V4 results to {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
