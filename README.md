# Pricing the Unexpected: Shock-Adaptive Score-Driven Network Pricing across Global Financial Markets

Replication repository and manuscript for:

> **Pricing the Unexpected: Shock-Adaptive Score-Driven Network Pricing across Global Financial Markets**  
> Prepared for the *Journal of Applied Economics* (Taylor & Francis) Article Collection *"Pricing the Unexpected: Financial Markets under Economic Shocks"* (Section: Finance and Banking Economics).

## Overview

This repository implements **Shock-Adaptive Score-Driven Network Pricing (SAS-NP)**, a unified structural econometric and conditional asset-pricing framework that links:

1. **Strictly Causal Structural Economic Shocks ($u_t$)**: Expanding-window $\mathrm{VAR}(2)$ Cholesky forecast errors extracted from disjoint market-implied instruments covering monetary policy surprises (`MP`), breakeven inflation surprises (`INF`), energy/geopolitical shocks (`EN`), and macro-financial uncertainty shocks (`UNC`).
2. **Leontief Cross-Market Contagion Multiplier & SDF Risk Pricing**: Separates permanent structural interdependence ($C_0$) from time-varying crisis contagion ($\rho_t W$) via $M(\rho_t) = (I_N - \rho_t W)^{-1}$, yielding an exact additive decomposition of direct versus network-amplified structural shock exposures and countercyclical risk premia.
3. **Dual-Channel Shock-Gated Score-Driven Filtering**: Resolves the heavy-tailed Student-$t$ score-trimming paradox by pairing exact $O(N)$ analytical likelihood scores with concave-compressed exogenous shock energy accelerators, alongside a shock-adaptive predictive covariance filter for out-of-sample Value-at-Risk (VaR), Expected Shortfall (ES), and portfolio allocation.

## Repository Structure

```text
├── data/
│   └── raw/
│       └── market_data.csv        # Synchronous daily dataset (2007-04-11 to 2026-11-30)
├── src/
│   ├── data_pipeline.py           # Data acquisition, excess returns & causal VAR(2) shock extraction
│   ├── sas_np.py                  # SAS-NP structural model, Numba JIT kernels & predictive filter
│   ├── benchmarks.py              # HS-250, EWMA, Diebold-Yilmaz Rolling VAR-GFEVD, DCC-GARCH(1,1)
│   ├── evaluation.py              # Kupiec UC, Christoffersen CC, FZ0 VaR-ES loss, DM tests, GMV & FKO utility
│   └── run_experiments.py         # End-to-end replication script (MC, full-sample, OOS, robustness, figures)
├── results/
│   ├── tables/
│   │   └── experiment_results.json
│   └── figures/
│       ├── fig1_contagion_dynamics.pdf
│       ├── fig2_shock_pricing_decomposition.pdf
│       ├── fig3_portfolio_performance.pdf
│       └── fig4_covid_event_study.pdf
├── manuscript/
│   ├── main.tex                   # Submission-ready LaTeX manuscript
│   ├── references.bib             # BibTeX bibliography
│   └── main.pdf                   # Compiled manuscript PDF
└── requirements.txt
```

## Replication Instructions

```bash
pip install -r requirements.txt
PYTHONPATH=src python3 src/run_experiments.py
```

To recompile the manuscript PDF:

```bash
cd manuscript
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## License

This project is licensed under the GNU General Public License v3.0 — see [LICENSE](LICENSE) for details.
