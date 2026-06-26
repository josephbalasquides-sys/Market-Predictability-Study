"""
core_pooled.py -- the multi-stock (cross-sectional) upgrade.

Two changes from the single-stock version, and they're the whole point:

  1. POOLING. Train ONE model across a whole universe of stocks instead of one
     symbol. Hundreds of thousands of rows instead of a few thousand, and the
     model learns patterns that generalize across names.

  2. RELATIVE TARGET. Instead of "will this stock go up" (base rate 70-80% over
     long horizons, so almost no room to add value), the label is "will this
     stock BEAT THE MEDIAN stock over the next N days." That's ~50/50 by
     construction -- it removes the base-rate illusion and tends to be more
     learnable, because relative strength carries more signal than absolute
     direction.

Reuses the per-ticker feature code in core.py, then adds cross-sectional rank
features (each stock ranked against the universe on the same day).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import core   # reused: build_features (per ticker), resample_prices, _rsi, etc.


# ---------------------------------------------------------------------------
# Universe loading
# ---------------------------------------------------------------------------
def load_universe_yfinance(symbols: list[str], years: int = 10) -> pd.DataFrame:
    """Download several symbols and return a long frame:
    [date, ticker, open, high, low, close, volume]."""
    import yfinance as yf

    symbols = [s.strip().upper() for s in symbols if s.strip()]
    raw = yf.download(symbols, period=f"{years}y", auto_adjust=True,
                      progress=False, group_by="ticker")
    frames = []
    for t in symbols:
        try:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        sub = sub.reset_index().rename(columns=str.lower)
        if "close" not in sub.columns:
            continue
        sub["ticker"] = t
        cols = ["date", "ticker", "open", "high", "low", "close", "volume"]
        frames.append(sub[[c for c in cols if c in sub.columns]])
    if not frames:
        raise ValueError("No data downloaded for any symbol. Check the tickers.")
    out = pd.concat(frames, ignore_index=True).dropna(subset=["close"])
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_universe_excel(path: str) -> pd.DataFrame:
    """Load a multi-symbol price file. Requires a Symbol/Ticker column plus a
    date and a close/price column. Flexible about names and casing."""
    if path.lower().endswith((".csv", ".txt")):
        raw = pd.read_csv(path)
    else:
        raw = pd.read_excel(path)
    cols = {c.lower().strip(): c for c in raw.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None

    sym_c = pick("symbol", "ticker")
    date_c = pick("date", "datetime", "timestamp", "trade date")
    close_c = pick("close", "adj close", "adjusted close", "price", "last")
    if not (sym_c and date_c and close_c):
        raise ValueError(
            "Pooled mode needs Symbol, Date, and Close columns. "
            f"Found: {list(raw.columns)}"
        )

    out = pd.DataFrame({
        "ticker": raw[sym_c].astype(str).str.upper(),
        "date": pd.to_datetime(raw[date_c]),
        "close": pd.to_numeric(raw[close_c], errors="coerce"),
    })
    for std, opts in {"open": ["open"], "high": ["high"], "low": ["low"],
                      "volume": ["volume", "vol"]}.items():
        c = pick(*opts)
        out[std] = pd.to_numeric(raw[c], errors="coerce") if c else np.nan
    for c in ["open", "high", "low"]:
        out[c] = out[c].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0)
    return out.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Features: per-ticker (reused) + cross-sectional ranks
# ---------------------------------------------------------------------------
XS_COLS = ["xs_mom_21d", "xs_mom_63d", "xs_vol_21d", "xs_rsi"]
FEATURE_COLS = core.FEATURE_COLS + XS_COLS


def _resample_universe(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    if freq == "D":
        return df
    parts = []
    for tkr, g in df.groupby("ticker", sort=False):
        r = core.resample_prices(g.drop(columns="ticker").sort_values("date"), "W")
        r["ticker"] = tkr
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def build_features_pooled(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    # Per-ticker causal features (explicit loop avoids pandas 3 groupby-apply
    # dropping the grouping column).
    parts = []
    for tkr, g in df.groupby("ticker", sort=False):
        gf = core.build_features(g.drop(columns="ticker").sort_values("date"), freq=freq)
        gf["ticker"] = tkr
        parts.append(gf)
    out = pd.concat(parts, ignore_index=True)

    # Cross-sectional rank features: each stock vs the universe ON THE SAME DAY
    # (point-in-time safe -- uses only same-day info across names).
    out["xs_mom_21d"] = out.groupby("date")["mom_21d"].rank(pct=True)
    out["xs_mom_63d"] = out.groupby("date")["mom_63d"].rank(pct=True)
    out["xs_vol_21d"] = out.groupby("date")["vol_21d"].rank(pct=True)
    out["xs_rsi"] = out.groupby("date")["rsi_14"].rank(pct=True)
    return out


def top_half_label(out: pd.DataFrame, value_col: str) -> pd.Series:
    """
    Shared cross-sectional labeler: 1 if a row is in the TOP HALF of its date's
    cross-section by `value_col`, 0 if bottom half, NaN for the exact-median row
    on odd-sized days (keeps classes ~50/50 for any universe size). Used by both
    the direction target (rank by forward return) and the volatility target
    (rank by forward realized vol).
    """
    grp = out.groupby("date")[value_col]
    rank = grp.rank(method="first")          # 1..N within each date
    n = grp.transform("count")               # universe size that day (non-NaN)
    midpoint = (n + 1) / 2.0
    label = pd.Series(np.nan, index=out.index)
    label[rank > midpoint] = 1.0
    label[rank < midpoint] = 0.0
    label[out[value_col].isna()] = np.nan
    return label


def add_relative_label(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    label = 1 if a stock is in the TOP HALF of its date's cross-section by
    forward return, 0 if bottom half. ~50/50 for any universe size (the exact
    median on odd-N days is dropped). See top_half_label for the mechanics.
    """
    parts = []
    for tkr, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        g["fwd_return"] = g["close"].shift(-horizon) / g["close"] - 1
        g["resolve_date"] = g["date"].shift(-horizon)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["label"] = top_half_label(out, "fwd_return")
    return out


# ---------------------------------------------------------------------------
# 75/25 chronological evaluation (pooled across the universe)
# ---------------------------------------------------------------------------
def evaluate_pooled_75_25(df: pd.DataFrame, horizon_days: int = 84, freq: str = "D",
                          train_frac: float = 0.75, min_universe: int = 5) -> dict:
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    n_tickers = df["ticker"].nunique()
    if n_tickers < min_universe:
        raise ValueError(
            f"Pooled mode needs at least {min_universe} symbols to rank against "
            f"each other; got {n_tickers}. Add more tickers."
        )

    bars = _resample_universe(df, freq)
    scale = core.BARS_PER_TRADING_DAY.get(freq, 1.0)
    horizon = max(1, int(round(horizon_days * scale)))

    feat = add_relative_label(build_features_pooled(bars, freq=freq), horizon)
    labeled = feat[feat["label"].notna()].dropna(subset=FEATURE_COLS).sort_values("date")
    if len(labeled) < 200 or labeled["label"].nunique() < 2:
        raise ValueError("Not enough usable rows. Add more symbols or more history.")

    days = np.sort(labeled["date"].unique())
    cutoff = days[int(len(days) * train_frac)]
    train = labeled[labeled["resolve_date"] <= cutoff]      # embargoed
    test = labeled[labeled["date"] > cutoff]
    if train.empty or test.empty or train["label"].nunique() < 2:
        raise ValueError("Split produced an empty/single-class set. Add more data.")

    model = LGBMClassifier(**core.MODEL_PARAMS)
    model.fit(train[FEATURE_COLS], train["label"])
    p = model.predict_proba(test[FEATURE_COLS])[:, 1]
    y = test["label"].astype(int).values
    pred = (p > 0.5).astype(int)

    base_rate = max(y.mean(), 1 - y.mean())
    up = pred == 1
    try:
        auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")

    # Decile lift: bin test predictions into 10 groups by predicted probability;
    # in each, what fraction actually beat the median? A skilled model rises
    # monotonically from the low decile to the high one.
    tdf = test.copy()
    tdf["proba"] = p
    try:
        tdf["decile"] = pd.qcut(tdf["proba"], 10, labels=False, duplicates="drop")
        lift = tdf.groupby("decile")["label"].mean()
        lift_x = lift.index.to_numpy()
        lift_y = lift.to_numpy()
    except (ValueError, IndexError):
        lift_x, lift_y = np.array([]), np.array([])

    # Per-stock test accuracy spread
    tdf["correct"] = (tdf["proba"] > 0.5).astype(int) == tdf["label"].astype(int)
    per_stock = tdf.groupby("ticker")["correct"].mean().sort_values(ascending=False)

    importance = (
        pd.DataFrame({"feature": FEATURE_COLS, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False).reset_index(drop=True)
    )

    return {
        "target": "direction",
        "freq": freq,
        "n_tickers": int(n_tickers),
        "horizon_days": horizon_days,
        "horizon_periods": horizon,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_period": (pd.to_datetime(test["date"].min()).date(),
                        pd.to_datetime(test["date"].max()).date()),
        "accuracy": float((pred == y).mean()),
        "base_rate": float(base_rate),
        "edge_over_base": float((pred == y).mean() - base_rate),
        "auc": auc,
        "precision_up": float((y[up] == 1).mean()) if up.any() else float("nan"),
        "lift_x": lift_x,
        "lift_y": lift_y,
        "lift_base": float(y.mean()),
        "per_stock": per_stock,
        "importance": importance,
    }
