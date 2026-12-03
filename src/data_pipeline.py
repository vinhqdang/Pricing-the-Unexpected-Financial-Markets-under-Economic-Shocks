"""
Data acquisition and strictly causal structural economic shock extraction pipeline.

Asset Universe (N = 8 global cross-asset markets, daily excess returns in %):
  - SPY : U.S. Equities (S&P 500)
  - EFA : Developed International Equities (MSCI EAFE)
  - EEM : Emerging Market Equities (MSCI Emerging Markets)
  - TLT : Long-Term Sovereign Bonds (20+ Year U.S. Treasuries)
  - LQD : Investment-Grade Corporate Bonds
  - HYG : High-Yield Corporate Credit
  - GLD : Gold (Safe-Haven Precious Metal)
  - UUP : U.S. Dollar Index (FX Safe Haven)

Exogenous / Market-Implied Economic Shock Proxies (M = 4, disjoint instruments):
  - MP  : Monetary Policy Rate Surprise (-100 * dlog(SHY), positive = hawkish tightening)
  - INF : Inflation Expectation Surprise (100 * (dlog(TIP) - dlog(IEF)), positive = higher expected inflation)
  - UNC : Macro-Financial Uncertainty Shock (100 * dlog(VIX), positive = heightened uncertainty)
  - EN  : Energy / Geopolitical Supply Shock (100 * dlog(USO), WTI crude oil)

All shocks are extracted strictly causally via expanding-window VAR(2) forecast errors
orthogonalized via Cholesky decomposition and standardized to unit conditional variance.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf


ASSET_TICKERS = ["SPY", "EFA", "EEM", "TLT", "LQD", "HYG", "GLD", "UUP"]
ASSET_LABELS = {
    "SPY": "US Equity",
    "EFA": "Dev. Equity",
    "EEM": "EM Equity",
    "TLT": "Sov. Bond",
    "LQD": "IG Credit",
    "HYG": "HY Credit",
    "GLD": "Gold",
    "UUP": "US Dollar",
}
SHOCK_INSTRUMENTS = ["SHY", "TIP", "IEF", "USO", "^VIX", "^IRX"]
SHOCK_NAMES = ["MP", "INF", "EN", "UNC"]
SHOCK_LABELS = {
    "MP": "Monetary Policy",
    "INF": "Inflation Exp.",
    "EN": "Energy/Geopol.",
    "UNC": "Uncertainty",
}


def download_market_data(
    start: str = "2007-04-01",
    end: str = "2026-12-01",
    cache_path: str | Path = "data/raw/market_data.csv",
    force: bool = False,
) -> pd.DataFrame:
    """Download or load cached daily adjusted close prices and rates."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    tickers = ASSET_TICKERS + SHOCK_INSTRUMENTS
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw.copy()

    prices = prices[tickers].dropna()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_path)
    return prices


def build_returns_and_raw_shocks(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct daily percentage excess returns for N=8 assets and raw macro-financial
    state changes for M=4 shock instruments.
    """
    # Daily risk-free rate in percentage points from 13-week Treasury bill (^IRX, annualized %)
    rf_daily = (prices["^IRX"].shift(1).clip(lower=0.0) / 252.0)

    # Log returns in percentage points
    log_rets = 100.0 * np.log(prices[ASSET_TICKERS] / prices[ASSET_TICKERS].shift(1))
    excess_rets = log_rets.sub(rf_daily, axis=0)

    # Raw daily state innovations (disjoint instruments)
    raw_z = pd.DataFrame(index=prices.index)
    # Hawkish monetary policy surprise: drop in short-term Treasury ETF price = rise in short rates
    raw_z["MP"] = -100.0 * np.log(prices["SHY"] / prices["SHY"].shift(1))
    # Market-implied breakeven inflation shift: TIPS outperformance over nominal intermediate Treasury
    raw_z["INF"] = 100.0 * (
        np.log(prices["TIP"] / prices["TIP"].shift(1))
        - np.log(prices["IEF"] / prices["IEF"].shift(1))
    )
    # Energy / geopolitical supply shock proxy: WTI crude oil ETF log return
    raw_z["EN"] = 100.0 * np.log(prices["USO"] / prices["USO"].shift(1))
    # Macro-financial uncertainty / risk aversion shock: log change in CBOE VIX
    raw_z["UNC"] = 100.0 * np.log(prices["^VIX"] / prices["^VIX"].shift(1))

    valid = excess_rets.notna().all(axis=1) & raw_z.notna().all(axis=1)
    return excess_rets.loc[valid], raw_z.loc[valid]


def extract_causal_structural_shocks(
    raw_z: pd.DataFrame,
    lags: int = 2,
    burn_in: int = 250,
    reest_freq: int = 21,
    cholesky_order: list[str] | None = None,
) -> pd.DataFrame:
    """
    Strictly causal (zero look-ahead) extraction of orthogonalized unexpected economic shocks.

    Uses an expanding-window VAR(lags) re-estimated every `reest_freq` trading days.
    One-step-ahead forecast errors e_t = z_t - E_{t-1}[z_t] are orthogonalized via the
    Cholesky factor L_{t-1} of the expanding-window residual covariance matrix:
        u_t = L_{t-1}^{-1} e_t
    so that E_{t-1}[u_t] = 0 and Cov_{t-1}(u_t) = I_M.
    """
    order = cholesky_order if cholesky_order is not None else SHOCK_NAMES
    Z = raw_z[order].values
    T, M = Z.shape

    U = np.full((T, M), np.nan)
    beta_hat = None
    L_inv = None

    for t in range(burn_in, T):
        if beta_hat is None or (t - burn_in) % reest_freq == 0:
            # Build VAR(lags) design matrix strictly using observations <= t - 1
            Y_train = Z[lags:t]
            X_cols = [np.ones((t - lags, 1))]
            for lag in range(1, lags + 1):
                X_cols.append(Z[lags - lag : t - lag])
            X_train = np.hstack(X_cols)

            # Ridge-stabilized OLS (tiny ridge 1e-6 for numerical stability)
            XtX = X_train.T @ X_train + 1e-6 * np.eye(X_train.shape[1])
            beta_hat = np.linalg.solve(XtX, X_train.T @ Y_train)
            resid = Y_train - X_train @ beta_hat
            cov = (resid.T @ resid) / max(len(resid) - X_train.shape[1], 1)
            cov = 0.5 * (cov + cov.T) + 1e-8 * np.eye(M)
            L = np.linalg.cholesky(cov)
            L_inv = np.linalg.inv(L)

        # Strictly out-of-sample one-step-ahead forecast error at date t
        x_t = np.concatenate([[1.0]] + [Z[t - lag] for lag in range(1, lags + 1)])
        err_t = Z[t] - x_t @ beta_hat
        U[t] = L_inv @ err_t

    shocks = pd.DataFrame(U, index=raw_z.index, columns=order)
    # Reorder back to standard SHOCK_NAMES if alternative ordering was used
    shocks = shocks[SHOCK_NAMES].dropna()
    return shocks


def build_network_matrix(
    returns_train: pd.DataFrame,
    method: str = "signed_corr",
    shrinkage: float = 0.10,
) -> np.ndarray:
    """
    Construct the cross-market structural exposure matrix W from training-window returns ONLY
    (zero look-ahead bias), with zero diagonal and unit spectral radius rho(W) = 1.

    Supported methods:
      - 'signed_corr': Shrunk signed correlation matrix (preserves flight-to-safety negative links)
      - 'signed_pcorr': Shrunk signed partial correlation matrix
      - 'unsigned_corr': Non-negative correlation links only
      - 'equal': Uniform off-diagonal 1/(N-1)
    """
    N = returns_train.shape[1]
    if method == "equal":
        W = np.ones((N, N)) - np.eye(N)
        W /= (N - 1.0)
        return W

    R = returns_train.values
    corr = np.corrcoef(R, rowvar=False)
    corr = (1.0 - shrinkage) * corr + shrinkage * np.eye(N)

    if method == "signed_corr":
        W = corr.copy()
        np.fill_diagonal(W, 0.0)
    elif method == "unsigned_corr":
        W = np.maximum(corr, 0.0)
        np.fill_diagonal(W, 0.0)
    elif method == "signed_pcorr":
        prec = np.linalg.inv(corr)
        d = np.sqrt(np.diag(prec))
        pcorr = -prec / np.outer(d, d)
        np.fill_diagonal(pcorr, 0.0)
        W = pcorr
    else:
        raise ValueError(f"Unknown network matrix method: {method}")

    # Normalize by spectral radius so max |eigenvalue(W)| = 1
    eigvals = np.linalg.eigvals(W)
    spec_radius = float(np.max(np.abs(eigvals)))
    if spec_radius > 1e-12:
        W = W / spec_radius
    return W


def load_aligned_dataset(
    cache_path: str | Path = "data/raw/market_data.csv",
    burn_in: int = 250,
    cholesky_order: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    End-to-end loader returning aligned (excess_returns, causal_shocks, raw_z)
    over the common post-burn-in sample.
    """
    prices = download_market_data(cache_path=cache_path)
    excess_rets, raw_z = build_returns_and_raw_shocks(prices)
    shocks = extract_causal_structural_shocks(
        raw_z, lags=2, burn_in=burn_in, reest_freq=21, cholesky_order=cholesky_order
    )
    common_idx = excess_rets.index.intersection(shocks.index)
    return excess_rets.loc[common_idx], shocks.loc[common_idx], raw_z.loc[common_idx]


if __name__ == "__main__":
    rets, shocks, raw_z = load_aligned_dataset()
    print(f"Aligned dataset: T={len(rets)}, N={rets.shape[1]}, M={shocks.shape[1]}")
    print(f"Sample period: {rets.index[0].date()} to {rets.index[-1].date()}")
    print("\nExcess Returns Summary (daily %):")
    print(rets.describe().T[["mean", "std", "min", "max"]].round(4))
    print("\nCausal Structural Shocks Summary (standardized):")
    print(shocks.describe().T[["mean", "std", "min", "max"]].round(4))
    print("\nShock Correlation Matrix (should be near identity):")
    print(shocks.corr().round(3))
