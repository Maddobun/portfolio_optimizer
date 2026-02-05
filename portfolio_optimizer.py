#!/usr/bin/env python3
"""Command-line tool for maximizing portfolio Sharpe ratio with PyPortfolioOpt."""

import argparse
import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple, cast

import numpy as np
import pandas as pd
import yfinance as yf
from pypfopt import EfficientFrontier, expected_returns, risk_models
from pypfopt.risk_models import CovarianceShrinkage

try:
    from sklearn.covariance import MinCovDet, EllipticEnvelope
    HAS_SKLEARN_COV = True
except ImportError:
    HAS_SKLEARN_COV = False

try:
    import riskfolio as rp
    HAS_RISKFOLIO = True
except ImportError:
    HAS_RISKFOLIO = False

try:
    from universe_screener import (
        SUPPORTED_UNIVERSES,
        ScreenerConfig,
        ScoringWeights,
        screen_universe,
        format_screener_results,
    )
    HAS_SCREENER = True
except ImportError:
    HAS_SCREENER = False
    SUPPORTED_UNIVERSES = ()

TRADING_DAYS_PER_YEAR = 252
SUPPORTED_METHODS = ("max-sharpe", "min-variance", "risk-parity")
SUPPORTED_COV_METHODS = ("sample", "ledoit_wolf", "oracle_approximating", "mcd", "huber")

# Yahoo Finance ticker for 13-week (3-month) Treasury Bill rate
TBILL_3M_TICKER = "^IRX"


def fetch_treasury_bill_rate(
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> float:
    """
    Fetch the current 3-Month U.S. Treasury Bill rate from Yahoo Finance.
    
    Uses ^IRX (13-Week Treasury Bill) which reports the annualized discount rate.
    Returns the most recent available rate as a decimal (e.g., 0.045 for 4.5%).
    
    Args:
        start: Start date for historical data (optional, for averaging)
        end: End date for historical data (optional)
    
    Returns:
        Annualized risk-free rate as a decimal
    """
    try:
        # ^IRX reports rates as percentage points (e.g., 4.5 means 4.5%)
        # Suppress FutureWarning about auto_adjust default change
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            tbill = yf.download(
                TBILL_3M_TICKER,
                start=None if start is None else start.strftime("%Y-%m-%d"),
                end=None if end is None else end.strftime("%Y-%m-%d"),
                interval="1d",
                progress=False,
            )
        
        if tbill.empty:
            warnings.warn(
                f"Could not fetch Treasury Bill rate from {TBILL_3M_TICKER}. "
                "Using default rate of 0.02 (2%)."
            )
            return 0.02
        
        # Handle MultiIndex columns from yfinance
        if isinstance(tbill.columns, pd.MultiIndex):
            close_col = ("Close", TBILL_3M_TICKER)
            if close_col in tbill.columns:
                rates = tbill[close_col].dropna()
            else:
                rates = tbill["Close"].iloc[:, 0].dropna() if "Close" in tbill.columns.get_level_values(0) else tbill.iloc[:, 0].dropna()
        else:
            rates = tbill["Close"].dropna() if "Close" in tbill.columns else tbill.iloc[:, 0].dropna()
        
        if rates.empty:
            warnings.warn(
                "Treasury Bill data is empty. Using default rate of 0.02 (2%)."
            )
            return 0.02
        
        # Use the most recent rate and convert from percentage to decimal
        latest_rate = float(rates.iloc[-1]) / 100.0
        
        # Sanity check - T-bill rates should be between -1% and 20%
        if not (-0.01 <= latest_rate <= 0.20):
            warnings.warn(
                f"Treasury Bill rate {latest_rate:.2%} seems unusual. "
                "Using default rate of 0.02 (2%)."
            )
            return 0.02
        
        return latest_rate
        
    except Exception as e:
        warnings.warn(
            f"Error fetching Treasury Bill rate: {e}. "
            "Using default rate of 0.02 (2%)."
        )
        return 0.02


def _compute_covariance(
    prices: pd.DataFrame,
    frequency: int,
    method: str = "sample",
) -> pd.DataFrame:
    """
    Compute covariance matrix using various estimation methods.
    
    Args:
        prices: DataFrame of asset prices
        frequency: Annualization factor (252 for daily data)
        method: Estimation method - one of:
            - 'sample': Standard sample covariance
            - 'ledoit_wolf': Ledoit-Wolf shrinkage (toward diagonal)
            - 'oracle_approximating': Oracle Approximating Shrinkage
            - 'mcd': Minimum Covariance Determinant (robust to outliers)
            - 'huber': Huber's M-estimator via EllipticEnvelope
    
    Returns:
        Annualized covariance matrix as a DataFrame
    """
    if method == "ledoit_wolf":
        return CovarianceShrinkage(prices, frequency=frequency).ledoit_wolf()
    elif method == "oracle_approximating":
        return CovarianceShrinkage(prices, frequency=frequency).oracle_approximating()
    elif method == "mcd":
        if not HAS_SKLEARN_COV:
            raise RuntimeError(
                "scikit-learn is required for MCD covariance estimation. "
                "Install via: pip install scikit-learn"
            )
        returns = prices.pct_change().dropna()
        # MCD is robust to up to ~25% outliers with support_fraction=0.75
        mcd = MinCovDet(support_fraction=0.75, random_state=42)
        mcd.fit(returns)
        # Annualize the covariance matrix
        cov_matrix = pd.DataFrame(
            mcd.covariance_ * frequency,
            index=prices.columns,
            columns=prices.columns,
        )
        return cov_matrix
    elif method == "huber":
        if not HAS_SKLEARN_COV:
            raise RuntimeError(
                "scikit-learn is required for Huber covariance estimation. "
                "Install via: pip install scikit-learn"
            )
        returns = prices.pct_change().dropna()
        # EllipticEnvelope uses a robust covariance estimate
        # Contamination controls expected fraction of outliers
        huber = EllipticEnvelope(contamination=0.1, support_fraction=0.9, random_state=42)
        huber.fit(returns)
        # Annualize the covariance matrix
        cov_matrix = pd.DataFrame(
            huber.covariance_ * frequency,
            index=prices.columns,
            columns=prices.columns,
        )
        return cov_matrix
    else:
        # Default: sample covariance
        return risk_models.sample_cov(prices, frequency=frequency)


@dataclass(frozen=True)
class OptimizationResult:
    weights: Dict[str, float]
    expected_return: float  # Forward-looking (weighted sum of individual returns)
    volatility: float
    sharpe: float  # Forward-looking Sharpe (consistent with expected_return/volatility)
    sortino: Optional[float] = None  # Sortino ratio from backtest (downside deviation)
    backtest_cagr: Optional[float] = None  # Actual historical portfolio CAGR
    backtest_years: Optional[float] = None  # Years of backtest data
    backtest_sharpe: Optional[float] = None  # Sharpe from actual portfolio returns


def _compute_portfolio_backtest(
    prices: pd.DataFrame,
    weights: Dict[str, float],
    risk_free_rate: float = 0.02,
) -> Tuple[float, float, float, float]:
    """
    Compute actual historical portfolio performance metrics.
    
    Returns:
        Tuple of (CAGR, years, sharpe, sortino)
    """
    import numpy as np
    
    tickers = list(weights.keys())
    weights_arr = np.array([weights.get(t, 0) for t in prices.columns])
    
    # Daily returns
    returns = prices.pct_change().dropna()
    
    # Portfolio daily returns (weighted sum, simulates daily rebalancing)
    portfolio_returns = (returns * weights_arr).sum(axis=1)
    
    # Cumulative return
    portfolio_cum = (1 + portfolio_returns).cumprod()
    
    years = len(portfolio_returns) / TRADING_DAYS_PER_YEAR
    if years > 0 and portfolio_cum.iloc[-1] > 0:
        cagr = portfolio_cum.iloc[-1] ** (1 / years) - 1
    else:
        cagr = 0.0
    
    # Annualized metrics
    daily_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_returns = portfolio_returns - daily_rf
    
    # Sharpe ratio (annualized)
    ann_return = portfolio_returns.mean() * TRADING_DAYS_PER_YEAR
    ann_vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0
    
    # Sortino ratio (annualized) - uses downside deviation
    downside_returns = portfolio_returns[portfolio_returns < daily_rf] - daily_rf
    if len(downside_returns) > 0:
        downside_std = np.sqrt((downside_returns ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR)
        sortino = (ann_return - risk_free_rate) / downside_std if downside_std > 0 else 0.0
    else:
        sortino = 0.0
    
    return cagr, years, sharpe, sortino


def _coerce_datetime(date_str: Optional[str]) -> Optional[pd.Timestamp]:
    if not date_str:
        return None
    ts = pd.to_datetime(date_str, utc=False, errors="coerce")
    if pd.isna(ts):
        raise ValueError(f"Unable to parse date: {date_str}")
    return ts.normalize()


def fetch_price_history(
    tickers: Iterable[str],
    *,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    interval: str = "1d",
    align_data: bool = True,
) -> pd.DataFrame:
    normalized_tickers: List[str] = [ticker.upper() for ticker in tickers if ticker.strip()]
    if not normalized_tickers:
        raise ValueError("At least one ticker must be provided.")

    price_frame = yf.download(  # type: ignore[call-arg]
        normalized_tickers,
        start=None if start is None else start.strftime("%Y-%m-%d"),
        end=None if end is None else end.strftime("%Y-%m-%d"),
        interval=interval,
        progress=False,
        group_by="ticker",
        auto_adjust=False,
    )
    price_frame = pd.DataFrame(price_frame)

    if price_frame.empty:
        raise RuntimeError("No price history returned; check tickers or date range.")

    if isinstance(price_frame.columns, pd.MultiIndex):
        level_one = price_frame.columns.levels[1]
        column_key = None
        for candidate in ("Adj Close", "Close"):
            if candidate in level_one:
                column_key = candidate
                break
        if column_key is None:
            raise RuntimeError("Price history missing both 'Adj Close' and 'Close' columns.")
        prices = price_frame.xs(column_key, axis=1, level=1)
    else:
        column_key = None
        for candidate in ("Adj Close", "Close"):
            if candidate in price_frame.columns:
                column_key = candidate
                break
        if column_key is None:
            raise RuntimeError("Price history missing both 'Adj Close' and 'Close' columns.")
        prices = price_frame[[column_key]]
        prices.columns = [normalized_tickers[0]]

    prices = prices.sort_index()
    
    # Only keep columns for tickers we actually requested
    valid_columns = [col for col in prices.columns if col in normalized_tickers]
    prices = prices[valid_columns]
    
    # Drop columns that are entirely NaN (ticker not found)
    prices = prices.dropna(axis=1, how="all")
    
    # Track tickers with no data
    missing_tickers = set(normalized_tickers) - set(prices.columns)
    if missing_tickers:
        warnings.warn(f"No data available for tickers: {', '.join(sorted(missing_tickers))}")
    
    first_valid_map = {
        ticker: prices[ticker].first_valid_index()
        for ticker in prices.columns
    }
    
    # Skip alignment if not requested (for history filtering)
    if not align_data:
        available_tickers = [t for t in normalized_tickers if t in prices.columns]
        return pd.DataFrame(prices.loc[:, available_tickers])
    
    prices = prices.ffill().dropna()

    if prices.empty:
        raise RuntimeError("Price history contains only missing values after cleaning.")

    aligned_start = prices.index[0]
    shrink_segments: List[str] = []
    for ticker, first_valid in first_valid_map.items():
        if first_valid is None:
            continue
        if aligned_start > first_valid:
            delta_days = (aligned_start - first_valid) / pd.Timedelta(days=1)
            shrink_segments.append(f"{ticker} ({int(delta_days)} days)")

    if shrink_segments:
        warning_msg = (
            f"Price history aligned to {aligned_start.date()} to match series starts; "
            f"trimmed: {', '.join(shrink_segments)}"
        )
        warnings.warn(warning_msg)

    # Return only the columns we have data for, in the original order
    available_tickers = [t for t in normalized_tickers if t in prices.columns]
    return pd.DataFrame(prices.loc[:, available_tickers])


def _load_tickers_from_file(path: str) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle]
    except OSError as exc:
        raise ValueError(f"Unable to read tickers file '{path}': {exc}") from exc

    tickers = [line for line in lines if line and not line.startswith("#")]
    if not tickers:
        raise ValueError(f"Tickers file '{path}' does not contain any symbols.")

    deduped: List[str] = []
    seen: Set[str] = set()
    for symbol in tickers:
        upper_symbol = symbol.upper()
        if upper_symbol in seen:
            continue
        seen.add(upper_symbol)
        deduped.append(symbol)

    return deduped


def _merge_tickers(primary: Iterable[str], secondary: Iterable[str]) -> List[str]:
    merged: List[str] = []
    seen: Set[str] = set()
    for source in (primary, secondary):
        for symbol in source:
            if not symbol:
                continue
            upper_symbol = symbol.upper()
            if upper_symbol in seen:
                continue
            seen.add(upper_symbol)
            merged.append(symbol)
    return merged


def _resample_efficient_frontier(
    prices: pd.DataFrame,
    frequency: int,
    risk_free_rate: float,
    n_simulations: int = 1000,
    cov_method: str = "ledoit_wolf",
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
    objective: str = "max_sharpe",
) -> OptimizationResult:
    """
    Resampled Efficient Frontier (Michaud method).
    
    Generates multiple bootstrap samples of returns, optimizes each,
    and averages the weights for a more robust allocation.
    
    Args:
        prices: DataFrame of adjusted close prices
        frequency: Trading days per year (252)
        risk_free_rate: Annual risk-free rate
        n_simulations: Number of bootstrap samples (default: 1000)
        cov_method: Covariance method for final performance calculation
        weight_bounds: (min, max) weight per asset
        objective: "max_sharpe" or "min_variance"
    """
    import numpy as np
    
    returns = prices.pct_change().dropna()
    n_obs, n_assets = returns.shape
    tickers = prices.columns.tolist()
    
    # Store weights from each simulation
    all_weights = []
    
    for _ in range(n_simulations):
        # Bootstrap: sample with replacement
        sample_indices = np.random.choice(n_obs, size=n_obs, replace=True)
        sample_returns = returns.iloc[sample_indices]
        
        # Reconstruct prices from sampled returns (for pypfopt)
        sample_prices = (1 + sample_returns).cumprod()
        sample_prices = sample_prices * 100  # Arbitrary starting price
        
        # Estimate parameters from bootstrap sample
        mu = expected_returns.mean_historical_return(sample_prices, frequency=frequency)
        sigma = CovarianceShrinkage(sample_prices, frequency=frequency).ledoit_wolf()
        
        # Optimize with solver fallback
        for solver in ("OSQP", "SCS"):
            try:
                ef = EfficientFrontier(mu, sigma, weight_bounds=weight_bounds, solver=solver)
                if objective == "min_variance":
                    ef.min_volatility()
                else:
                    ef.max_sharpe(risk_free_rate=risk_free_rate)
                weights = ef.clean_weights(rounding=None)
                all_weights.append([weights.get(t, 0.0) for t in tickers])
                break  # Success, move to next simulation
            except Exception:
                continue  # Try next solver
    
    if len(all_weights) < n_simulations * 0.5:
        raise RuntimeError(
            f"Too many optimization failures ({n_simulations - len(all_weights)}/{n_simulations}). "
            "Try using --cov-method ledoit_wolf or reducing the number of tickers."
        )
    
    # Average weights across simulations
    avg_weights = np.mean(all_weights, axis=0)
    avg_weights = avg_weights / avg_weights.sum()  # Normalize to sum to 1
    
    # Clean small weights
    clean_weights = {t: round(w, 6) if w > 1e-4 else 0.0 
                     for t, w in zip(tickers, avg_weights)}
    # Re-normalize after cleaning
    total = sum(clean_weights.values())
    clean_weights = {t: round(w/total, 6) for t, w in clean_weights.items() if w > 0}
    
    # Calculate expected performance using full dataset estimates
    sigma_full = _compute_covariance(prices, frequency, cov_method)
    mu_full = expected_returns.mean_historical_return(prices, frequency=frequency)
    
    weights_array = pd.Series(clean_weights).reindex(tickers).fillna(0)
    exp_return = float(weights_array.dot(mu_full))
    volatility = float(np.sqrt(weights_array.dot(sigma_full).dot(weights_array)))
    sharpe = (exp_return - risk_free_rate) / volatility if volatility > 0 else 0.0
    
    return OptimizationResult(clean_weights, exp_return, volatility, sharpe)


def _optimize_max_sharpe(
    prices: pd.DataFrame,
    frequency: int,
    risk_free_rate: float,
    cov_method: str = "sample",
    returns_method: str = "capm",
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
    l2_reg: float = 0.0,
    resample: int = 0,
) -> OptimizationResult:
    """Maximize Sharpe ratio using mean-variance optimization.
    
    Args:
        prices: DataFrame of adjusted close prices
        frequency: Trading days per year (252)
        risk_free_rate: Annual risk-free rate
        cov_method: "sample" (raw), "ledoit_wolf", "oracle_approximating", "shrunk_covariance"
        returns_method: "capm" (CAPM equilibrium), "mean" (simple mean), "ema" (exponentially weighted)
        weight_bounds: (min, max) weight per asset, e.g. (0, 0.3) for max 30%
        l2_reg: L2 regularization gamma (0 = no regularization, higher = more diversified)
        resample: Number of Monte Carlo simulations (0 = disabled, 1000+ recommended)
    """
    # Use resampled efficient frontier if requested
    if resample > 0:
        return _resample_efficient_frontier(
            prices, frequency, risk_free_rate,
            n_simulations=resample,
            cov_method=cov_method,
            weight_bounds=weight_bounds,
            objective="max_sharpe",
        )
    
    # Expected returns estimation
    if returns_method == "capm":
        mu = expected_returns.capm_return(prices, frequency=frequency, risk_free_rate=risk_free_rate)
    elif returns_method == "ema":
        mu = expected_returns.ema_historical_return(prices, frequency=frequency, span=500)
    else:
        mu = expected_returns.mean_historical_return(prices, frequency=frequency)
    
    # Covariance matrix estimation
    sigma = _compute_covariance(prices, frequency, cov_method)

    # Try OSQP first (faster), fall back to SCS if it fails
    for solver in ("OSQP", "SCS", "ECOS"):
        try:
            ef = EfficientFrontier(mu, sigma, weight_bounds=weight_bounds, solver=solver)
            
            # Apply L2 regularization if specified
            if l2_reg > 0:
                ef.add_objective(lambda w: l2_reg * (w @ w))
            
            ef.max_sharpe(risk_free_rate=risk_free_rate)
            clean_weights = ef.clean_weights(rounding=6)
            exp_return, volatility, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)
            return OptimizationResult(
                clean_weights,
                cast(float, exp_return),
                cast(float, volatility),
                cast(float, sharpe),
            )
        except Exception:
            continue
    
    # If all solvers failed, raise with helpful message
    raise RuntimeError(
        "All solvers (OSQP, SCS, ECOS) failed. This may happen with highly correlated assets "
        "or ill-conditioned covariance matrices. Try reducing the number of tickers or using "
        "--cov-method ledoit_wolf for a more stable covariance estimate."
    )


def _optimize_min_variance(
    prices: pd.DataFrame,
    frequency: int,
    risk_free_rate: float,
    cov_method: str = "sample",
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
    l2_reg: float = 0.0,
    resample: int = 0,
) -> OptimizationResult:
    """Find the global minimum variance portfolio."""
    # Use resampled efficient frontier if requested
    if resample > 0:
        return _resample_efficient_frontier(
            prices, frequency, risk_free_rate,
            n_simulations=resample,
            cov_method=cov_method,
            weight_bounds=weight_bounds,
            objective="min_variance",
        )
    
    mu = expected_returns.mean_historical_return(prices, frequency=frequency)
    
    # Covariance matrix estimation
    sigma = _compute_covariance(prices, frequency, cov_method)

    # Try OSQP first (faster), fall back to SCS if it fails
    for solver in ("OSQP", "SCS", "ECOS"):
        try:
            ef = EfficientFrontier(mu, sigma, weight_bounds=weight_bounds, solver=solver)
            
            # Apply L2 regularization if specified
            if l2_reg > 0:
                ef.add_objective(lambda w: l2_reg * (w @ w))
            
            ef.min_volatility()
            clean_weights = ef.clean_weights(rounding=6)
            exp_return, volatility, sharpe = ef.portfolio_performance(risk_free_rate=risk_free_rate)
            return OptimizationResult(
                clean_weights,
                cast(float, exp_return),
                cast(float, volatility),
                cast(float, sharpe),
            )
        except Exception:
            continue
    
    # If all solvers failed, raise with helpful message
    raise RuntimeError(
        "All solvers (OSQP, SCS, ECOS) failed. This may happen with highly correlated assets "
        "or ill-conditioned covariance matrices. Try --cov-method ledoit_wolf for stability."
    )


def _optimize_risk_parity(
    prices: pd.DataFrame,
    frequency: int,
    risk_free_rate: float,
) -> OptimizationResult:
    """Allocate so each asset contributes equally to portfolio risk."""
    if not HAS_RISKFOLIO:
        raise RuntimeError(
            "riskfolio-lib is required for risk-parity optimization; "
            "install via: pip install riskfolio-lib"
        )

    returns = prices.pct_change().dropna()

    port = rp.Portfolio(returns=returns)
    port.assets_stats(method_mu="hist", method_cov="hist")
    weights_df = port.rp_optimization(
        model="Classic",
        rm="MV",
        hist=True,
    )

    if weights_df is None or weights_df.empty:
        raise RuntimeError("Risk parity optimization failed to produce weights.")

    weights_series = weights_df.squeeze()
    clean_weights = {ticker: round(float(w), 6) for ticker, w in weights_series.items()}

    # Compute portfolio metrics for reporting
    mu = expected_returns.mean_historical_return(prices, frequency=frequency)
    sigma = risk_models.sample_cov(prices, frequency=frequency)

    weights_array = pd.Series(clean_weights)
    exp_return = float(weights_array.dot(mu))
    volatility = float((weights_array.dot(sigma).dot(weights_array)) ** 0.5)
    sharpe = (exp_return - risk_free_rate) / volatility if volatility > 0 else 0.0

    return OptimizationResult(clean_weights, exp_return, volatility, sharpe)


def optimize_portfolio(
    tickers: Iterable[str],
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
    interval: str = "1d",
    frequency: int = TRADING_DAYS_PER_YEAR,
    risk_free_rate: float = 0.02,
    method: str = "max-sharpe",
    min_history_years: Optional[float] = None,
    cov_method: str = "sample",
    returns_method: str = "capm",
    max_weight: Optional[float] = None,
    min_weight: float = 0.0,
    l2_reg: float = 0.0,
    resample: int = 0,
) -> OptimizationResult:
    """
    Optimize portfolio allocation.
    
    Args:
        tickers: List of ticker symbols
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
        interval: Price interval (default: 1d)
        frequency: Trading days per year (default: 252)
        risk_free_rate: Annual risk-free rate (default: 0.02)
        method: Optimization method (max-sharpe, min-variance, risk-parity)
        min_history_years: Minimum years of history required per ticker
        cov_method: Covariance estimation method:
            - "sample": Raw sample covariance (default, but unstable)
            - "ledoit_wolf": Ledoit-Wolf shrinkage (recommended for stability)
            - "oracle_approximating": Oracle approximating shrinkage
        returns_method: Expected returns estimation:
            - "capm": CAPM equilibrium returns (default, uses market beta)
            - "mean": Simple historical mean
            - "ema": Exponentially weighted (more weight to recent data)
        max_weight: Maximum weight per asset (e.g., 0.3 for 30% max)
        min_weight: Minimum weight per asset (default: 0)
        l2_reg: L2 regularization (higher = more diversification, default: 0)
        resample: Monte Carlo simulations for resampled frontier (0=disabled, 1000+ recommended)
    """
    start_ts = _coerce_datetime(start)
    end_ts = _coerce_datetime(end)

    if start_ts and end_ts and start_ts >= end_ts:
        raise ValueError("Start date must be earlier than end date.")

    # Weight bounds
    weight_bounds = (min_weight, max_weight if max_weight else 1.0)

    # If filtering by history, fetch max available data first (go back 30 years)
    if min_history_years is not None:
        fetch_start = pd.Timestamp("1990-01-01")  # Fetch all available history
    elif start_ts is None:
        fetch_start = (pd.Timestamp.today() - pd.DateOffset(years=3)).normalize()
    else:
        fetch_start = start_ts

    prices = fetch_price_history(
        tickers, start=fetch_start, end=end_ts, interval=interval,
        align_data=(min_history_years is None)  # Don't align if filtering by history
    )

    # Filter tickers by minimum history length (count actual non-NaN data points)
    if min_history_years is not None:
        min_history_days = int(min_history_years * TRADING_DAYS_PER_YEAR)
        tickers_to_keep = []
        tickers_filtered = []
        
        for ticker in prices.columns:
            # Count actual data points (non-NaN) for this ticker
            ticker_data_points = prices[ticker].notna().sum()
            if ticker_data_points >= min_history_days:
                tickers_to_keep.append(ticker)
            else:
                years_available = ticker_data_points / TRADING_DAYS_PER_YEAR
                tickers_filtered.append(f"{ticker} ({years_available:.1f}y)")
        
        if tickers_filtered:
            warnings.warn(
                f"Filtered out {len(tickers_filtered)} tickers with < {min_history_years} years "
                f"of history: {', '.join(tickers_filtered[:10])}"
                + (f" and {len(tickers_filtered) - 10} more" if len(tickers_filtered) > 10 else "")
            )
        
        if not tickers_to_keep:
            raise RuntimeError(
                f"No tickers have {min_history_years} years of price history."
            )
        
        prices = prices[tickers_to_keep]
        
        # Re-align after filtering (drop rows with any NaN)
        prices = prices.ffill().dropna()
        
        # Now trim to requested date range if specified
        if start_ts is not None:
            prices = prices[prices.index >= start_ts]

    if prices.shape[0] < 2:
        raise RuntimeError("Not enough price observations to compute returns.")

    method_key = method.lower()
    if method_key == "max-sharpe":
        result = _optimize_max_sharpe(
            prices, frequency, risk_free_rate, 
            cov_method=cov_method, returns_method=returns_method,
            weight_bounds=weight_bounds, l2_reg=l2_reg, resample=resample
        )
    elif method_key == "min-variance":
        result = _optimize_min_variance(
            prices, frequency, risk_free_rate,
            cov_method=cov_method, weight_bounds=weight_bounds, l2_reg=l2_reg,
            resample=resample
        )
    elif method_key == "risk-parity":
        result = _optimize_risk_parity(prices, frequency, risk_free_rate)
    else:
        raise ValueError(
            f"Unsupported optimization method '{method}'. "
            f"Supported: {', '.join(SUPPORTED_METHODS)}"
        )
    
    # Calculate backtest metrics
    backtest_cagr, backtest_years, backtest_sharpe, backtest_sortino = _compute_portfolio_backtest(
        prices, result.weights, risk_free_rate
    )
    
    # Use forward-looking expected return/vol but recalculate Sharpe consistently
    forward_sharpe = (result.expected_return - risk_free_rate) / result.volatility if result.volatility > 0 else 0.0
    
    return OptimizationResult(
        weights=result.weights,
        expected_return=result.expected_return,
        volatility=result.volatility,
        sharpe=forward_sharpe,  # Use forward-looking sharpe (consistent with expected_return/vol)
        sortino=backtest_sortino,  # Sortino from backtest (requires actual returns)
        backtest_cagr=backtest_cagr,
        backtest_years=backtest_years,
        backtest_sharpe=backtest_sharpe,  # Sharpe from actual portfolio returns
    )


def _fetch_ticker_names(tickers: List[str]) -> Dict[str, str]:
    """Fetch human-readable names for tickers from yfinance."""
    names: Dict[str, str] = {}
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).info
            name = info.get("longName") or info.get("shortName") or ""
            if name:
                names[ticker] = name
        except Exception:
            pass
    return names


def _format_result(result: OptimizationResult, ticker_names: Optional[Dict[str, str]] = None) -> str:
    if ticker_names is None:
        ticker_names = {}
    
    # Format allocations with names
    alloc_lines = []
    for ticker, weight in result.weights.items():
        if abs(weight) > 1e-6:
            name = ticker_names.get(ticker, "")
            if name:
                # Truncate long names
                name_display = name[:35] + "..." if len(name) > 38 else name
                alloc_lines.append(f"  {ticker:<6} {weight:>7.2%}  {name_display}")
            else:
                alloc_lines.append(f"  {ticker:<6} {weight:>7.2%}")
    
    allocations = "\n".join(alloc_lines)
    
    metrics = [
        f"Expected annual return: {result.expected_return:.2%}",
        f"Annual volatility: {result.volatility:.2%}",
        f"Sharpe ratio: {result.sharpe:.2f}",
    ]
    
    # Add Sortino ratio if available
    if result.sortino is not None:
        metrics.append(f"Sortino ratio: {result.sortino:.2f}")
    
    # Add backtest metrics if available
    if result.backtest_cagr is not None:
        metrics.append(f"Backtest CAGR ({result.backtest_years:.1f}y): {result.backtest_cagr:.2%}")
    if result.backtest_sharpe is not None:
        metrics.append(f"Backtest Sharpe: {result.backtest_sharpe:.2f}")
    
    return f"Optimal allocation:\n{allocations}\n\n" + "\n".join(metrics)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Optimize portfolio allocation. Supports manual ticker input or automatic selection via universe screening.",
    )
    parser.add_argument(
        "tickers",
        nargs="*",
        help="Ticker symbols to include in the portfolio (e.g. AAPL MSFT GOOG)",
    )
    parser.add_argument(
        "--tickers-file",
        help="Path to a text file with one ticker per line (lines starting with # are ignored).",
    )

    # Universe screening arguments
    universe_group = parser.add_argument_group("universe screening")
    universe_group.add_argument(
        "--universe",
        nargs="+",
        choices=SUPPORTED_UNIVERSES if HAS_SCREENER else [],
        help=(
            "Auto-select top tickers from universe(s). Online: sp500, sp100, nasdaq100, "
            "dowjones, tsx60, crypto, crypto100. Curated: etf, bond, gold."
        ),
    )
    universe_group.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Number of top tickers to select from universe (default: 20).",
    )
    universe_group.add_argument(
        "--momentum-weight",
        type=float,
        default=0.4,
        help="Combined weight for momentum factors (default: 0.4).",
    )
    universe_group.add_argument(
        "--volatility-weight",
        type=float,
        default=-0.2,
        help="Weight for volatility factor, negative=lower is better (default: -0.2).",
    )
    universe_group.add_argument(
        "--sharpe-weight",
        type=float,
        default=0.2,
        help="Weight for Sharpe ratio factor (default: 0.2).",
    )
    universe_group.add_argument(
        "--sortino-weight",
        type=float,
        default=0.2,
        help="Weight for Sortino ratio factor (default: 0.2).",
    )
    universe_group.add_argument(
        "--show-scores",
        action="store_true",
        help="Display factor scores for screened tickers.",
    )

    parser.add_argument(
        "--start",
        help="Start date for price history (YYYY-MM-DD). Defaults to three years ago.",
    )
    parser.add_argument(
        "--end",
        help="End date for price history (YYYY-MM-DD). Defaults to today.",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        choices=("1d", "1wk", "1mo"),
        help="Sampling interval for historical prices.",
    )
    parser.add_argument(
        "--frequency",
        type=int,
        default=TRADING_DAYS_PER_YEAR,
        help="Number of return periods per year (defaults to 252 for daily data).",
    )
    parser.add_argument(
        "--risk-free-rate",
        type=str,
        default="0.02",
        help=(
            "Annual risk-free rate for Sharpe ratio calculation. "
            "Use 'tbill' or 'auto' to fetch current 3-Month U.S. Treasury Bill rate, "
            "or specify a decimal value (default: 0.02)."
        ),
    )
    parser.add_argument(
        "--min-history-years",
        type=float,
        default=None,
        help="Filter out tickers with less than N years of price history (e.g., 10).",
    )
    parser.add_argument(
        "--method",
        default="max-sharpe",
        choices=SUPPORTED_METHODS,
        help="Optimization method: max-sharpe, min-variance (global minimum variance), or risk-parity.",
    )
    parser.add_argument(
        "--cov-method",
        default="sample",
        choices=SUPPORTED_COV_METHODS,
        help=(
            "Covariance estimation method: 'sample' (standard), 'ledoit_wolf' (shrinkage), "
            "'oracle_approximating' (OAS shrinkage), 'mcd' (Minimum Covariance Determinant, "
            "robust to outliers), 'huber' (Huber's M-estimator via EllipticEnvelope)."
        ),
    )
    parser.add_argument(
        "--returns-method",
        default="capm",
        choices=("capm", "mean", "ema"),
        help="Expected returns estimation: 'capm' (CAPM equilibrium, default), 'mean' (simple historical), or 'ema' (exponential, recent-weighted).",
    )
    parser.add_argument(
        "--max-weight",
        type=float,
        default=None,
        help="Maximum weight per asset (e.g., 0.3 for 30%%). Prevents over-concentration.",
    )
    parser.add_argument(
        "--min-weight",
        type=float,
        default=0.0,
        help="Minimum weight per asset (default: 0). Set >0 to require all assets in portfolio.",
    )
    parser.add_argument(
        "--l2-reg",
        type=float,
        default=0.0,
        help="L2 regularization gamma. Higher values encourage more diversification (default: 0).",
    )
    parser.add_argument(
        "--resample",
        type=int,
        default=0,
        help="Monte Carlo simulations for resampled efficient frontier (Michaud method). "
             "0=disabled, 1000+ recommended. Produces more stable, diversified portfolios.",
    )

    args = parser.parse_args()

    # Parse risk-free-rate: support 'tbill'/'auto' for dynamic fetch or numeric value
    rf_rate_arg = args.risk_free_rate.lower().strip()
    if rf_rate_arg in ("tbill", "auto", "treasury"):
        print("Fetching current 3-Month U.S. Treasury Bill rate...", flush=True)
        risk_free_rate = fetch_treasury_bill_rate()
        print(f"Using risk-free rate: {risk_free_rate:.2%} (3-Month T-Bill)\n", flush=True)
    else:
        try:
            risk_free_rate = float(rf_rate_arg)
        except ValueError:
            parser.error(
                f"Invalid risk-free-rate '{args.risk_free_rate}'. "
                "Use 'tbill' for auto-fetch or a numeric value like 0.02."
            )

    try:
        # Collect tickers from various sources
        file_tickers: List[str] = []
        if args.tickers_file:
            file_tickers = _load_tickers_from_file(args.tickers_file)

        screened_tickers: List[str] = []
        scores_df = None

        # Universe screening
        if args.universe:
            if not HAS_SCREENER:
                raise RuntimeError(
                    "Universe screening requires universe_screener.py module."
                )

            # Distribute momentum weight between 12m and 6m
            mom_total = args.momentum_weight
            weights = ScoringWeights(
                momentum_12m=mom_total * 0.6,
                momentum_6m=mom_total * 0.4,
                volatility=args.volatility_weight,
                sharpe=args.sharpe_weight,
                sortino=args.sortino_weight,
            )

            config = ScreenerConfig(
                universes=args.universe,
                weights=weights,
                top_n=args.top_n,
                risk_free_rate=risk_free_rate,
            )

            scores_df, screened_tickers = screen_universe(config)

            if args.show_scores:
                print(format_screener_results(scores_df, args.top_n))
                print()

        # Merge all ticker sources: CLI args + file + screened
        combined_tickers = _merge_tickers(
            _merge_tickers(args.tickers, file_tickers),
            screened_tickers,
        )

        if not combined_tickers:
            raise ValueError(
                "Provide tickers via CLI, --tickers-file, or --universe."
            )

        result = optimize_portfolio(
            combined_tickers,
            start=args.start,
            end=args.end,
            interval=args.interval,
            frequency=args.frequency,
            risk_free_rate=risk_free_rate,
            method=args.method,
            min_history_years=args.min_history_years,
            cov_method=args.cov_method,
            returns_method=args.returns_method,
            max_weight=args.max_weight,
            min_weight=args.min_weight,
            l2_reg=args.l2_reg,
            resample=args.resample,
        )
    except Exception as exc:  # pylint: disable=broad-except
        parser.error(str(exc))

    # Fetch ticker names for display
    tickers_with_weight = [t for t, w in result.weights.items() if abs(w) > 1e-6]
    ticker_names = _fetch_ticker_names(tickers_with_weight)
    
    print(_format_result(result, ticker_names))


if __name__ == "__main__":
    main()
