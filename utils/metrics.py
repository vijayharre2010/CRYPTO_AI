import numpy as np
import pandas as pd

def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 8760) -> float:
    """
    Annualized Sharpe ratio for trading performance.
    periods_per_year=8760 for hourly data.
    """
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    excess_mean = returns.mean() - risk_free_rate
    return excess_mean / returns.std() * np.sqrt(periods_per_year)

def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 8760) -> float:
    """
    Annualized Sortino ratio (downside risk only).
    """
    downside_returns = returns[returns < 0]
    if len(downside_returns) < 2 or downside_returns.std() == 0:
        return 0.0
    excess_mean = returns.mean() - risk_free_rate
    return excess_mean / downside_returns.std() * np.sqrt(periods_per_year)

def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum drawdown as percentage.
    """
    cum_returns = (1 + returns).cumprod()
    running_max = cum_returns.expanding(min_periods=1).max()
    drawdown = (cum_returns - running_max) / running_max
    return drawdown.min()

def calmar_ratio(returns: pd.Series, periods_per_year: int = 8760) -> float:
    """
    Calmar ratio: annual return / max drawdown.
    """
    total_return = ((1 + returns).prod() - 1)
    ann_return = (1 + total_return) ** (periods_per_year / len(returns)) - 1 if len(returns) > 0 else 0
    mdd = abs(max_drawdown(returns))
    return ann_return / mdd if mdd != 0 else np.inf