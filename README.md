# Shock-Adaptive Score-Driven Network Models for Financial Risk Forecasting

Replication package for *"Shock-Adaptive Score-Driven Network Models for Financial Risk Forecasting"* (Quang-Vinh Dang, British University Vietnam, `vinh.dq4@buv.edu.vn`).

## 1. Data Sources
All daily market data are publicly available via Yahoo Finance (`yfinance`) spanning April 11, 2007 through November 30, 2026 (4,689 aligned trading days after the 250-day expanding-window burn-in):
- **Primary 8-Asset Universe**: `SPY` (U.S. Equities), `EFA` (Developed International Equities), `EEM` (Emerging Market Equities), `TLT` (Long-Term U.S. Treasuries), `LQD` (IG Corporate Credit), `HYG` (HY Corporate Credit), `GLD` (Gold), `UUP` (U.S. Dollar).
- **Disjoint Macro-Financial Innovation Proxies**: `SHY` (Short-Rate / MP), `TIP` and `IEF` (Breakeven Inflation), `USO` (Energy / Oil), `^VIX` (Implied Uncertainty).
- **Risk-Free Rate**: 13-week U.S. Treasury bill yield (`^IRX`, lagged by 1 day and converted to daily rate).
- **Independent 6-Asset Out-of-Universe Validation Set**: `XLF` (Financials), `XLE` (Energy), `XLK` (Technology), `XLV` (Healthcare), `DBC` (Broad Commodities), `FXE` (Euro FX).

## 2. Environment Setup
Tested on Python 3.12 (Ubuntu 24.04):
```bash
pip install numpy scipy pandas matplotlib numba yfinance python-docx
```

## 3. Reproducing All Tables and Figures
Run from the repository root:
```bash
# 1. Download and align primary market & macro-financial innovation dataset
python3 src/data_pipeline.py

# 2. Core full-sample structural estimation, Monte Carlo, and primary OOS benchmarks
python3 src/run_experiments.py

# 3. 2026 SOTA benchmarks (ADCC-GARCH-t, BR-GAS-t, AR-QES), multi-horizon & TP-GMV
python3 src/run_jof_upgrades.py

# 4. Nested LR diagnostics, risk-price OPG inference, 9-model ablation, crisis evaluation
python3 src/run_major_revision.py
python3 src/run_major_revision_part2.py

# 5. Expanded 13-model ablation, 5,000-path recursive simulation, Lyapunov check,
#    joint pricing-block OPG SEs, and 6-asset out-of-universe validation
python3 src/run_final_polish.py
python3 src/run_block5_and_lyapunov.py
python3 src/run_v4_verification.py

# 6. Regenerate all publication figures (Figures 1-10)
python3 src/generate_extra_figures.py
python3 src/generate_jof_figure.py

# 7. Build Wiley Journal of Forecasting LaTeX & DOCX submission package
python3 src/build_jof_submission.py
```

## 4. Repository Structure
- `src/sas_np.py` — Pillar 1 structural network model, analytical scores, Pillar 2 damped shock-gated robust dynamic correlation filter (with five-step PSD shrinkage $C_t^* = (1-\delta)C_t + \delta I_N$), and expanding-window estimation.
- `src/benchmarks.py` — `HS-250`, `EWMA`, `VAR-GFEVD`, `DCC-GARCH-N/t`, `ADCC-GARCH-t`, `BR-GAS-t (2026)`, and `AR-QES (2026)`.
- `src/evaluation.py` — Multivariate log score, FZ0 loss, QLIKE, Hansen–Lunde–Nason (2011) MCS, pseudo-outcome ES calibration test, GMV & $L_1$ turnover-penalized GMV, and Politis–Romano (1994) stationary block bootstrap CIs.
- `results/tables/` — Exact JSON outputs backing every table in the manuscript.
- `results/figures/` — All 10 vector PDF and 300 DPI PNG figures.
- `manuscript/` — Main LaTeX source, bibliography, and Wiley `manuscript/jof/` submission files.
