"""cyclical.py

Utilities for:
- Loading commodity CSVs (Date + price)
- Calendar monthly and ISO-week seasonality statistics
- Simple cyclical trading strategy backtests (monthly or weekly)

Design goals:
- Robust to common CSV schemas (Date, Close/Adj Close)
- Clear, educational logic
- No neural nets for now (per request)

Credits:
  Creators: Ryan Childs (ryanchilds10@gmail.com) · James Quandt (archdukequandt@gmail.com) · James Belhund (jamesbelhund@gmail.com)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Literal

import numpy as np
import pandas as pd


@dataclass
class LoadConfig:
    date_col: str = "Date"
    price_col: str = "Adj Close"   # fallback to Close if missing
    allow_fallback_close: bool = True


def _guess_columns(df: pd.DataFrame, cfg: LoadConfig) -> LoadConfig:
    cols = set(df.columns)
    date_col = cfg.date_col if cfg.date_col in cols else None

    # Common alternatives
    if date_col is None:
        for c in ["date", "DATE", "Timestamp", "time", "DateTime"]:
            if c in cols:
                date_col = c
                break

    price_col = cfg.price_col if cfg.price_col in cols else None
    if price_col is None and cfg.allow_fallback_close:
        for c in ["Close", "close", "Adj Close", "AdjClose", "PX_LAST", "Last"]:
            if c in cols:
                price_col = c
                break

    if date_col is None:
        raise ValueError(f"Could not find a date column. Available columns: {list(df.columns)}")
    if price_col is None:
        raise ValueError(f"Could not find a price column. Available columns: {list(df.columns)}")

    return LoadConfig(date_col=date_col, price_col=price_col, allow_fallback_close=cfg.allow_fallback_close)


def load_price_csv(path: str | Path, cfg: Optional[LoadConfig] = None) -> pd.DataFrame:
    """Load a CSV and return a cleaned DataFrame with:
    date, price, year, month, month_name, iso_year, iso_week
    """
    cfg = cfg or LoadConfig()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")

    df = pd.read_csv(path)
    cfg2 = _guess_columns(df, cfg)

    df[cfg2.date_col] = pd.to_datetime(df[cfg2.date_col], errors="coerce")
    df = df.dropna(subset=[cfg2.date_col]).sort_values(cfg2.date_col).drop_duplicates(subset=[cfg2.date_col])

    df[cfg2.price_col] = pd.to_numeric(df[cfg2.price_col], errors="coerce")
    df = df.dropna(subset=[cfg2.price_col]).reset_index(drop=True)

    out = pd.DataFrame({
        "date": df[cfg2.date_col].astype("datetime64[ns]"),
        "price": df[cfg2.price_col].astype(float),
    })

    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["month_name"] = out["date"].dt.strftime("%b")

    iso = out["date"].dt.isocalendar()
    out["iso_year"] = iso["year"].astype(int)
    out["iso_week"] = iso["week"].astype(int)

    return out


def monthly_returns_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly return = last trading day / first trading day - 1 for each calendar month."""
    d = df[["date", "price"]].copy()
    d["ym"] = d["date"].dt.to_period("M")

    first = d.groupby("ym").first().rename(columns={"date": "start_date", "price": "start_price"})
    last = d.groupby("ym").last().rename(columns={"date": "end_date", "price": "end_price"})

    m = first.join(last[["end_date", "end_price"]], how="inner").reset_index()
    m["return"] = m["end_price"] / m["start_price"] - 1.0
    m["year"] = pd.to_datetime(m["start_date"]).dt.year
    m["month"] = pd.to_datetime(m["start_date"]).dt.month
    m["month_name"] = pd.to_datetime(m["start_date"]).dt.strftime("%b")
    m["up"] = (m["return"] > 0).astype(int)
    return m[["year", "month", "month_name", "start_date", "end_date", "start_price", "end_price", "return", "up"]]


def weekly_returns_calendar_iso(df: pd.DataFrame) -> pd.DataFrame:
    """Weekly return using ISO weeks: last trading day / first trading day - 1 per (iso_year, iso_week)."""
    d = df[["date", "price", "iso_year", "iso_week"]].copy()
    d["iso_year_week"] = d["iso_year"].astype(str) + "-W" + d["iso_week"].astype(str).str.zfill(2)

    first = d.groupby("iso_year_week").first().rename(columns={"date": "start_date", "price": "start_price"})
    last = d.groupby("iso_year_week").last().rename(columns={"date": "end_date", "price": "end_price"})

    w = first.join(last[["end_date", "end_price"]], how="inner").reset_index()
    w["return"] = w["end_price"] / w["start_price"] - 1.0

    sd = pd.to_datetime(w["start_date"])
    w["iso_year"] = sd.dt.isocalendar().year.astype(int)
    w["iso_week"] = sd.dt.isocalendar().week.astype(int)
    w["up"] = (w["return"] > 0).astype(int)
    return w[["iso_year", "iso_week", "start_date", "end_date", "start_price", "end_price", "return", "up"]]


def seasonality_summary(
    period_df: pd.DataFrame,
    key_col: str,
    return_col: str = "return",
    up_col: str = "up",
    min_obs: int = 1,
) -> pd.DataFrame:
    """Aggregate returns by key_col (month or iso_week)."""
    g = (
        period_df.groupby(key_col)
        .agg(
            n=(return_col, "count"),
            avg_return=(return_col, "mean"),
            med_return=(return_col, "median"),
            up_rate=(up_col, "mean"),
            std_return=(return_col, "std"),
        )
        .reset_index()
    )
    g = g[g["n"] >= min_obs].sort_values(key_col).reset_index(drop=True)
    return g


def monthly_return_series(df: pd.DataFrame) -> pd.Series:
    """Return a monthly return series indexed by Year-Month period string (e.g., '2020-01')."""
    m = monthly_returns_calendar(df).copy()
    m["ym"] = pd.to_datetime(m["start_date"]).dt.to_period("M").astype(str)
    s = m.set_index("ym")["return"].astype(float)
    s.name = "monthly_return"
    return s


def yearly_return_series(df: pd.DataFrame) -> pd.Series:
    """Return a yearly return series indexed by year integer."""
    d = df[["date", "price"]].copy()
    d["y"] = d["date"].dt.to_period("Y").astype(str)
    first = d.groupby("y").first()["price"]
    last = d.groupby("y").last()["price"]
    yret = (last / first - 1.0).dropna()
    yret.index = yret.index.str.slice(0,4).astype(int)
    yret.name = "yearly_return"
    return yret


def monthly_return_series_for_month(df: pd.DataFrame, month: int) -> pd.Series:
    """Return a series of returns for a specific calendar month across years, indexed by year."""
    m = monthly_returns_calendar(df)
    m = m[m["month"] == int(month)].copy()
    s = m.set_index("year")["return"].astype(float).sort_index()
    s.name = f"month_{int(month)}_return"
    return s

StrategyMode = Literal["long_only", "long_short"]
RuleMode = Literal["in_sample", "walk_forward_by_year"]


def _positions_from_avg(avg_returns: pd.Series, strategy_mode: StrategyMode, threshold: float) -> pd.Series:
    if strategy_mode == "long_only":
        pos = (avg_returns > threshold).astype(int)
    else:
        pos = np.where(avg_returns > threshold, 1, np.where(avg_returns < -threshold, -1, 0))
    return pd.Series(pos, index=avg_returns.index, dtype=int)


def backtest_cyclical(
    period_returns: pd.DataFrame,
    key_col: str,
    year_col: str,
    strategy_mode: StrategyMode = "long_only",
    rule_mode: RuleMode = "walk_forward_by_year",
    threshold: float = 0.0,
    min_obs: int = 5,
):
    """Backtest a simple cyclical strategy on monthly or weekly period returns."""
    pr = period_returns[[year_col, key_col, "return"]].copy().dropna()
    pr = pr.sort_values([year_col, key_col]).reset_index(drop=True)

    rows = []

    if rule_mode == "in_sample":
        avg = (
            seasonality_summary(pr.assign(up=(pr["return"] > 0).astype(int)), key_col=key_col, min_obs=min_obs)
            .set_index(key_col)["avg_return"]
        )
        pos_map = _positions_from_avg(avg, strategy_mode=strategy_mode, threshold=threshold)

        for _, r in pr.iterrows():
            key = int(r[key_col])
            pos = int(pos_map.get(key, 0))
            strat_ret = pos * float(r["return"])
            rows.append((int(r[year_col]), key, float(r["return"]), pos, strat_ret))

    else:
        years = sorted(pr[year_col].unique().tolist())
        for y in years:
            hist = pr[pr[year_col] < y].copy()
            cur = pr[pr[year_col] == y]

            if len(hist) == 0:
                for _, r in cur.iterrows():
                    rows.append((int(r[year_col]), int(r[key_col]), float(r["return"]), 0, 0.0))
                continue

            hist = hist.assign(up=(hist["return"] > 0).astype(int))
            avg = seasonality_summary(hist, key_col=key_col, min_obs=min_obs).set_index(key_col)["avg_return"]
            pos_map = _positions_from_avg(avg, strategy_mode=strategy_mode, threshold=threshold)

            for _, r in cur.iterrows():
                key = int(r[key_col])
                pos = int(pos_map.get(key, 0))
                strat_ret = pos * float(r["return"])
                rows.append((int(r[year_col]), key, float(r["return"]), pos, strat_ret))

    equity = pd.DataFrame(rows, columns=[year_col, key_col, "period_return", "position", "strat_return"])
    equity["equity"] = (1.0 + equity["strat_return"]).cumprod()

    year_rows = []
    for y, g in equity.groupby(year_col):
        year_ret = (1.0 + g["strat_return"]).prod() - 1.0
        n = len(g)
        traded = g[g["position"] != 0]
        hit = np.nan
        if len(traded) > 0:
            hit = (np.sign(traded["strat_return"]) == np.sign(traded["period_return"])).mean()
        year_rows.append((int(y), float(year_ret), int(n), float(hit) if hit == hit else np.nan))

    year_df = pd.DataFrame(year_rows, columns=[year_col, "year_return", "n_periods", "hit_rate"]).sort_values(year_col)
    return equity, year_df


def performance_metrics(equity_df: pd.DataFrame) -> Dict[str, float]:
    """Basic backtest metrics.

    Supports both single-asset and portfolio frames.
    Required columns:
      - equity: cumulative equity (start=1.0)
      - strat_return: per-period strategy return

    For time span, prefers a 'year' column if present; otherwise falls back to the first column.
    """
    if len(equity_df) == 0:
        return {}

    if "equity" not in equity_df.columns or "strat_return" not in equity_df.columns:
        raise ValueError("equity_df must contain columns: 'equity' and 'strat_return'")

    eq = equity_df["equity"].astype(float).values
    total_return = float(eq[-1] - 1.0)

    # Prefer explicit 'year' column for span
    if "year" in equity_df.columns:
        y0 = int(pd.to_numeric(equity_df["year"].iloc[0], errors="coerce"))
        y1 = int(pd.to_numeric(equity_df["year"].iloc[-1], errors="coerce"))
    else:
        # Backward compatible behavior (not recommended)
        y0 = int(pd.to_numeric(equity_df.iloc[0, 0], errors="coerce"))
        y1 = int(pd.to_numeric(equity_df.iloc[-1, 0], errors="coerce"))

    years = max(1.0, (y1 - y0 + 1))
    cagr = float((eq[-1]) ** (1.0 / years) - 1.0)

    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    max_dd = float(dd.min())

    r = equity_df["strat_return"].astype(float).values
    vol = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0

    return {
        "total_return": total_return,
        "cagr_approx": cagr,
        "max_drawdown": max_dd,
        "period_vol": vol,
    }


# ---------------- Multi-asset / enhanced signal logic ----------------

PeriodMode = Literal["monthly", "weekly_iso"]
WeightMode = Literal["normalize_by_active", "equal_weight_all"]


def build_period_returns(df: pd.DataFrame, period_mode: PeriodMode) -> pd.DataFrame:
    """Build a standardized period-returns table with columns:

    - period_id (string): 'YYYY-MM' for monthly, 'YYYY-Www' for weekly ISO
    - year_col: 'year' or 'iso_year'
    - key_col: 'month' or 'iso_week'
    - return: period return

    This is used for multi-asset backtests and portfolio alignment.
    """
    if period_mode == "monthly":
        m = monthly_returns_calendar(df).copy()
        m["period_id"] = pd.to_datetime(m["start_date"]).dt.to_period("M").astype(str)  # YYYY-MM
        return m[["period_id", "year", "month", "return"]].rename(columns={"month": "key"})

    if period_mode == "weekly_iso":
        w = weekly_returns_calendar_iso(df).copy()
        w["period_id"] = w["iso_year"].astype(str) + "-W" + w["iso_week"].astype(str).str.zfill(2)
        return w[["period_id", "iso_year", "iso_week", "return"]].rename(columns={"iso_year": "year", "iso_week": "key"})

    raise ValueError(f"Unknown period_mode: {period_mode}")


def _signal_positions_from_stats(
    stats_df: pd.DataFrame,
    avg_ret_threshold: float,
    up_rate_threshold: float,
    strategy_mode: StrategyMode,
) -> pd.Series:
    """Convert bucket stats (avg_return, up_rate) into positions by bucket key.

    Long condition:
      avg_return >= avg_ret_threshold OR up_rate >= up_rate_threshold

    Short condition (for long_short only):
      avg_return <= -avg_ret_threshold OR up_rate <= (1 - up_rate_threshold)

    Positions:
      long_only: 1 if long condition else 0
      long_short: 1 if long condition else -1 if short condition else 0
    """
    s = stats_df.set_index("key")[["avg_return", "up_rate"]].copy()
    long_cond = (s["avg_return"] >= avg_ret_threshold) | (s["up_rate"] >= up_rate_threshold)

    if strategy_mode == "long_only":
        return long_cond.astype(int)

    short_cond = (s["avg_return"] <= -avg_ret_threshold) | (s["up_rate"] <= (1.0 - up_rate_threshold))

    # Resolve potential conflicts: if both true, use avg_return sign
    pos = np.where(long_cond & ~short_cond, 1,
          np.where(short_cond & ~long_cond, -1,
          np.where(long_cond & short_cond, np.sign(s["avg_return"]).astype(int), 0)))
    return pd.Series(pos, index=s.index, dtype=int)


def backtest_cyclical_single(
    period_returns: pd.DataFrame,
    key_col: str,
    year_col: str,
    strategy_mode: StrategyMode = "long_only",
    rule_mode: RuleMode = "walk_forward_by_year",
    avg_ret_threshold: float = 0.0,
    up_rate_threshold: float = 0.55,
    min_obs: int = 5,
):
    """Backtest a cyclical strategy for ONE asset using enhanced rules.

    The signal is based on bucket-level statistics:
      - avg_return threshold
      - up_rate threshold (skew)

    For walk-forward by year:
      for each year y, bucket stats are computed from years < y.
    """
    pr = period_returns[[year_col, key_col, "return"]].copy().dropna()
    pr = pr.sort_values([year_col, key_col]).reset_index(drop=True)

    rows = []

    def _stats_for(hist_df: pd.DataFrame) -> pd.DataFrame:
        h = hist_df.copy()
        h["up"] = (h["return"] > 0).astype(int)
        g = (
            h.groupby(key_col)
            .agg(
                key=(key_col, "first"),
                n=("return", "count"),
                avg_return=("return", "mean"),
                up_rate=("up", "mean"),
            )
            .reset_index(drop=True)
        )
        g = g[g["n"] >= min_obs].copy()
        return g.rename(columns={"key": "key"})

    if rule_mode == "in_sample":
        stats = _stats_for(pr)
        pos_map = _signal_positions_from_stats(stats, avg_ret_threshold, up_rate_threshold, strategy_mode)

        for _, r in pr.iterrows():
            key = int(r[key_col])
            pos = int(pos_map.get(key, 0))
            strat_ret = pos * float(r["return"])
            rows.append((int(r[year_col]), key, float(r["return"]), pos, strat_ret))

    else:
        years = sorted(pr[year_col].unique().tolist())
        for y in years:
            hist = pr[pr[year_col] < y].copy()
            cur = pr[pr[year_col] == y].copy()

            if len(hist) == 0:
                for _, r in cur.iterrows():
                    rows.append((int(r[year_col]), int(r[key_col]), float(r["return"]), 0, 0.0))
                continue

            stats = _stats_for(hist)
            pos_map = _signal_positions_from_stats(stats, avg_ret_threshold, up_rate_threshold, strategy_mode)

            for _, r in cur.iterrows():
                key = int(r[key_col])
                pos = int(pos_map.get(key, 0))
                strat_ret = pos * float(r["return"])
                rows.append((int(r[year_col]), key, float(r["return"]), pos, strat_ret))

    equity = pd.DataFrame(rows, columns=[year_col, key_col, "period_return", "position", "strat_return"])
    equity["equity"] = (1.0 + equity["strat_return"]).cumprod()

    # Yearly summary
    year_rows = []
    for y, g in equity.groupby(year_col):
        year_ret = (1.0 + g["strat_return"]).prod() - 1.0
        traded = g[g["position"] != 0]
        hit = np.nan
        if len(traded) > 0:
            hit = (np.sign(traded["strat_return"]) == np.sign(traded["period_return"])).mean()
        year_rows.append((int(y), float(year_ret), int(len(g)), float(hit) if hit == hit else np.nan))

    year_df = pd.DataFrame(year_rows, columns=[year_col, "year_return", "n_periods", "hit_rate"]).sort_values(year_col)
    return equity, year_df


def backtest_cyclical_multiasset(
    period_returns_by_asset: Dict[str, pd.DataFrame],
    period_mode: PeriodMode,
    strategy_mode: StrategyMode = "long_only",
    rule_mode: RuleMode = "walk_forward_by_year",
    avg_ret_threshold: float = 0.0,
    up_rate_threshold: float = 0.55,
    min_obs: int = 5,
    weight_mode: WeightMode = "normalize_by_active",
):
    """Backtest an enhanced cyclical strategy across MULTIPLE assets.

    Each asset gets its own bucket stats (avg_return, up_rate) and positions.
    Portfolio return per period is computed by combining asset returns with weights:
      - normalize_by_active: weights = position / sum(abs(position)) among assets with data
      - equal_weight_all: weights = position / N_assets  (missing returns treated as 0 contribution)

    Returns:
      portfolio_df: indexed by period_id with portfolio_return and equity
      details_df: long-form table with per-asset returns, positions, weights, and contributions per period_id
      year_df: year-by-year portfolio returns
    """
    # Build unified panel: period_id rows, assets columns
    assets = sorted(period_returns_by_asset.keys())
    # Standardize period table: ['period_id','year','key','return']
    tables = []
    for a in assets:
        t = period_returns_by_asset[a].copy()
        t = t.rename(columns={"return": "asset_return"})
        t["asset"] = a
        tables.append(t[["period_id", "year", "key", "asset_return", "asset"]])
    all_rows = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["period_id","year","key","asset_return","asset"])

    # Generate positions per asset per year using walk-forward logic
    rows = []
    years = sorted(all_rows["year"].dropna().unique().tolist())

    def _stats_for(hist: pd.DataFrame) -> pd.DataFrame:
        h = hist.copy()
        h["up"] = (h["asset_return"] > 0).astype(int)
        g = (
            h.groupby("key")
            .agg(
                key=("key", "first"),
                n=("asset_return", "count"),
                avg_return=("asset_return", "mean"),
                up_rate=("up", "mean"),
            )
            .reset_index(drop=True)
        )
        g = g[g["n"] >= min_obs].copy()
        g = g.rename(columns={"key": "key"})
        return g

    if rule_mode == "in_sample":
        for a in assets:
            df_a = all_rows[all_rows["asset"] == a].copy()
            stats = _stats_for(df_a)
            pos_map = _signal_positions_from_stats(stats, avg_ret_threshold, up_rate_threshold, strategy_mode)

            for _, r in df_a.iterrows():
                key = int(r["key"])
                pos = int(pos_map.get(key, 0))
                rows.append((r["period_id"], int(r["year"]), key, a, float(r["asset_return"]), pos))
    else:
        for y in years:
            for a in assets:
                df_a = all_rows[all_rows["asset"] == a].copy()
                hist = df_a[df_a["year"] < y].copy()
                cur = df_a[df_a["year"] == y].copy()

                if len(cur) == 0:
                    continue
                if len(hist) == 0:
                    for _, r in cur.iterrows():
                        rows.append((r["period_id"], int(r["year"]), int(r["key"]), a, float(r["asset_return"]), 0))
                    continue

                stats = _stats_for(hist)
                pos_map = _signal_positions_from_stats(stats, avg_ret_threshold, up_rate_threshold, strategy_mode)
                for _, r in cur.iterrows():
                    key = int(r["key"])
                    pos = int(pos_map.get(key, 0))
                    rows.append((r["period_id"], int(r["year"]), key, a, float(r["asset_return"]), pos))

    details = pd.DataFrame(rows, columns=["period_id", "year", "key", "asset", "asset_return", "position"])

    # Compute weights and contributions per period_id
    def _weight_contrib(g: pd.DataFrame) -> pd.DataFrame:
        g = g.copy()
        if weight_mode == "equal_weight_all":
            denom = float(len(assets)) if len(assets) else 1.0
            g["weight"] = g["position"].astype(float) / denom
        else:
            denom = float(np.sum(np.abs(g["position"].astype(float).values)))
            if denom == 0.0:
                g["weight"] = 0.0
            else:
                g["weight"] = g["position"].astype(float) / denom
        g["contribution"] = g["weight"] * g["asset_return"]
        return g

    details = details.groupby("period_id", group_keys=False).apply(_weight_contrib)
    portfolio = (
        details.groupby("period_id")
        .agg(
            year=("year","first"),
            portfolio_return=("contribution","sum"),
        )
        .reset_index()
        .sort_values("period_id")
    )
    portfolio["equity"] = (1.0 + portfolio["portfolio_return"]).cumprod()

    # Yearly summary
    year_rows = []
    for y, g in portfolio.groupby("year"):
        year_ret = (1.0 + g["portfolio_return"]).prod() - 1.0
        year_rows.append((int(y), float(year_ret), int(len(g))))
    year_df = pd.DataFrame(year_rows, columns=["year", "year_return", "n_periods"]).sort_values("year")

    return portfolio, details, year_df


# ---------------- Asset basket builder utilities ----------------

CorrMode = Literal["low", "high"]
ReturnBasis = Literal["monthly", "yearly"]


def returns_panel_from_folder(folder: str | Path, basis: ReturnBasis = "monthly") -> pd.DataFrame:
    """Load all CSVs in a folder and build an aligned returns panel.

    basis='monthly' -> index is 'YYYY-MM' strings, values are monthly returns.
    basis='yearly'  -> index is int year, values are yearly returns.

    Columns are commodity names derived from filename stem.
    """
    folder = Path(folder)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    files = sorted(folder.glob("*.csv"))
    panel = {}
    for p in files:
        name = p.stem
        try:
            df = load_price_csv(p)
            if basis == "monthly":
                panel[name] = monthly_return_series(df)
            else:
                panel[name] = yearly_return_series(df)
        except Exception:
            continue

    return pd.DataFrame(panel)


def filter_panel_timeframe(panel: pd.DataFrame, start, end) -> pd.DataFrame:
    """Filter a returns panel by start/end index.

    Works for:
    - monthly index: 'YYYY-MM' strings
    - yearly index: int years
    """
    if panel.empty:
        return panel

    idx = panel.index
    # monthly string
    if isinstance(idx[0], str):
        s = str(start)
        e = str(end)
        return panel.loc[(idx >= s) & (idx <= e)]
    # yearly int
    try:
        idx_int = idx.astype(int)
        return panel.loc[(idx_int >= int(start)) & (idx_int <= int(end))]
    except Exception:
        return panel


def corr_matrix(panel: pd.DataFrame, min_periods: int = 12) -> pd.DataFrame:
    """Pairwise correlation matrix with a minimum overlap."""
    if panel.shape[1] == 0:
        return pd.DataFrame()
    return panel.corr(min_periods=int(min_periods))


def select_basket_greedy(
    corr: pd.DataFrame,
    k: int,
    mode: CorrMode = "low",
    use_abs: bool = True,
) -> list[str]:
    """Greedy basket selection based on pairwise correlations.

    mode='low':
      minimizes average pairwise correlation within the basket
    mode='high':
      maximizes average pairwise correlation within the basket

    use_abs=True means use absolute correlations (typical for diversification).

    This is a heuristic (fast) approximation to a combinatorial selection problem.
    """
    if corr is None or corr.empty:
        return []
    assets = [c for c in corr.columns]
    k = int(max(1, min(k, len(assets))))

    C = corr.copy()
    C = C.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if use_abs:
        C = C.abs()

    # start point: for 'low' pick asset with lowest average corr to others; for 'high' pick highest
    avg = C.mean(axis=1)
    if mode == "low":
        start = avg.idxmin()
    else:
        start = avg.idxmax()
    basket = [start]

    remaining = [a for a in assets if a != start]

    while len(basket) < k and remaining:
        scores = []
        for a in remaining:
            # average corr to current basket
            s = C.loc[a, basket].mean()
            scores.append((a, float(s)))
        if mode == "low":
            pick = min(scores, key=lambda x: x[1])[0]
        else:
            pick = max(scores, key=lambda x: x[1])[0]
        basket.append(pick)
        remaining.remove(pick)

    return basket


def basket_avg_pairwise_corr(corr: pd.DataFrame, assets: list[str], use_abs: bool = True) -> float:
    """Average pairwise correlation within a basket (excluding diagonal)."""
    if corr is None or corr.empty or len(assets) < 2:
        return float("nan")
    sub = corr.loc[assets, assets].copy()
    sub = sub.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if use_abs:
        sub = sub.abs()
    # exclude diagonal
    vals = sub.values
    n = len(assets)
    mask = ~np.eye(n, dtype=bool)
    if mask.sum() == 0:
        return float("nan")
    return float(vals[mask].mean())


def portfolio_buy_and_hold_from_returns(
    panel: pd.DataFrame,
    assets: list[str],
    start=None,
    end=None,
    initial_weights: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Compute a buy-and-hold (no rebalance) portfolio equity curve from period returns.

    Uses drifting weights:
    - Start with equal weights (or provided)
    - Each asset value compounds by (1 + r_t)
    - Portfolio value = sum(asset values)

    Returns DataFrame with:
      index = period index
      columns = ['portfolio_return','equity']
    """
    if panel.empty or len(assets) == 0:
        return pd.DataFrame(columns=["portfolio_return","equity"])

    df = panel[assets].copy()
    if start is not None and end is not None:
        df = filter_panel_timeframe(df, start, end)
    df = df.dropna(how="all")
    if df.empty:
        return pd.DataFrame(columns=["portfolio_return","equity"])

    # fill missing with 0 return (asset held but no data -> assume flat for that period)
    df = df.fillna(0.0)

    n = len(assets)
    if initial_weights is None:
        w0 = np.ones(n) / n
    else:
        w0 = np.array(initial_weights, dtype=float)
        w0 = w0 / (w0.sum() if w0.sum() != 0 else 1.0)

    # initial per-asset values
    values = w0.copy()
    port_values = []
    port_returns = []

    prev_total = values.sum()
    for _, row in df.iterrows():
        r = row.values.astype(float)
        values = values * (1.0 + r)
        total = values.sum()
        port_ret = (total / prev_total) - 1.0
        port_values.append(total)
        port_returns.append(port_ret)
        prev_total = total

    out = pd.DataFrame({"portfolio_return": port_returns, "equity": port_values}, index=df.index)
    # normalize equity to start at 1.0
    out["equity"] = out["equity"] / out["equity"].iloc[0]
    return out


def drawdown_series(equity: pd.Series) -> pd.Series:
    eq = equity.astype(float).values
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return pd.Series(dd, index=equity.index, name="drawdown")


def risk_metrics_from_returns(
    returns: pd.Series,
    periods_per_year: int,
    rf: float = 0.0,
) -> Dict[str, float]:
    """Compute common performance metrics from periodic returns.

    returns: periodic returns (e.g., monthly)
    rf: annual risk-free rate (set 0 by default)
    """
    r = pd.Series(returns).dropna().astype(float)
    if len(r) == 0:
        return {}

    # convert annual rf to per-period
    rf_period = (1.0 + rf) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_period

    mean = excess.mean()
    std = excess.std(ddof=1)
    sharpe = float((mean / std) * np.sqrt(periods_per_year)) if std and std > 0 else float("nan")

    downside = excess[excess < 0]
    dd_std = downside.std(ddof=1)
    sortino = float((mean / dd_std) * np.sqrt(periods_per_year)) if dd_std and dd_std > 0 else float("nan")

    # equity / drawdown for maxDD and calmar
    equity = (1.0 + r).cumprod()
    dd = drawdown_series(equity)
    max_dd = float(dd.min())

    total_return = float(equity.iloc[-1] - 1.0)
    # approximate CAGR using number of periods
    years = len(r) / periods_per_year
    cagr = float((equity.iloc[-1]) ** (1.0 / years) - 1.0) if years > 0 else float("nan")

    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else float("nan")

    win_rate = float((r > 0).mean())
    best_period = float(r.max())
    worst_period = float(r.min())
    vol_annual = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 1 else 0.0

    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "annual_vol": vol_annual,
        "win_rate": win_rate,
        "best_period": best_period,
        "worst_period": worst_period,
        "n_periods": int(len(r)),
    }


def select_basket_greedy_with_seed(
    corr: pd.DataFrame,
    k: int,
    mode: CorrMode = "low",
    use_abs: bool = True,
    seed_asset: Optional[str] = None,
) -> list[str]:
    """Greedy basket selection that optionally forces a specific asset into the basket.

    If seed_asset is provided and exists in corr columns, it will be included and used as the initial basket.
    The remaining assets are then added greedily to minimize/maximize average correlation to the basket.
    """
    if corr is None or corr.empty:
        return []
    assets = [c for c in corr.columns]
    k = int(max(1, min(k, len(assets))))

    C = corr.copy()
    C = C.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if use_abs:
        C = C.abs()

    basket = []
    if seed_asset is not None and seed_asset in assets:
        basket = [seed_asset]
    else:
        # default start
        avg = C.mean(axis=1)
        start = avg.idxmin() if mode == "low" else avg.idxmax()
        basket = [start]

    remaining = [a for a in assets if a not in basket]

    while len(basket) < k and remaining:
        scores = []
        for a in remaining:
            s = C.loc[a, basket].mean()
            scores.append((a, float(s)))
        pick = min(scores, key=lambda x: x[1])[0] if mode == "low" else max(scores, key=lambda x: x[1])[0]
        basket.append(pick)
        remaining.remove(pick)

    return basket
