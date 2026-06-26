"""
core.py -- all the data + ML logic for the desktop app, kept separate from
the Tkinter GUI so it can be tested and reused on its own.

Pipeline for a SINGLE symbol:
  load (yfinance OR Excel) -> features -> forward-return label
  -> chronological 75/25 train/test -> accuracy + honest context metrics.

Design notes:
  * This is medium-term, not short-term: default horizon is 21 trading days
    (~1 month); configurable up to ~4 months.
  * Single-stock data is thin. With 3 years (~750 rows) the held-out test set
    is only a couple hundred rows, so the accuracy has wide error bars. The
    functions return the test-row count so the UI can warn when it's small.
  * The 75/25 split is CHRONOLOGICAL (train on the earliest 75% of dates,
    test on the most recent 25%), never random -- a random split on time
    series leaks the future and inflates accuracy.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_from_yfinance(symbol: str, years: int = 3) -> pd.DataFrame:
    """Download `years` of daily prices. Returns columns:
    [date, open, high, low, close, volume]. Requires internet."""
    import yfinance as yf

    raw = yf.download(symbol, period=f"{years}y", auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for '{symbol}'. Check the symbol.")

    # Single-symbol downloads sometimes still come back with a column MultiIndex.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index().rename(columns=str.lower)
    keep = ["date", "open", "high", "low", "close", "volume"]
    df = df[[c for c in keep if c in df.columns]].copy()
    return df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)


def load_from_excel(path: str, symbol: str | None = None) -> pd.DataFrame:
    """
    Load prices from an Excel (or CSV) file. Flexible about column names:
    detects a date column and a close/price column case-insensitively, and
    will use OHLCV if present. If the file has a 'symbol'/'ticker' column and
    `symbol` is given, it filters to that symbol.

    Minimum requirement: a date column and one of
    close / adj close / price / last.
    """
    if path.lower().endswith((".csv", ".txt")):
        raw = pd.read_csv(path)
    else:
        raw = pd.read_excel(path)  # uses openpyxl for .xlsx

    cols = {c.lower().strip(): c for c in raw.columns}

    def pick(*names):
        for n in names:
            if n in cols:
                return cols[n]
        return None

    date_c = pick("date", "datetime", "timestamp", "trade date")
    close_c = pick("close", "adj close", "adjusted close", "price", "last", "close price")
    if date_c is None or close_c is None:
        raise ValueError(
            "Excel file needs at least a date column and a close/price column. "
            f"Found columns: {list(raw.columns)}"
        )

    sym_c = pick("symbol", "ticker")
    if sym_c and symbol:
        raw = raw[raw[sym_c].astype(str).str.upper() == symbol.upper()]
        if raw.empty:
            raise ValueError(f"No rows for symbol '{symbol}' in the file.")

    out = pd.DataFrame({
        "date": pd.to_datetime(raw[date_c]),
        "close": pd.to_numeric(raw[close_c], errors="coerce"),
    })
    for std, opts in {
        "open": ["open"], "high": ["high"], "low": ["low"],
        "volume": ["volume", "vol"],
    }.items():
        c = pick(*opts)
        out[std] = pd.to_numeric(raw[c], errors="coerce") if c else np.nan

    # If OHLC missing, fall back to close so feature code still runs.
    for c in ["open", "high", "low"]:
        out[c] = out[c].fillna(out["close"])
    out["volume"] = out["volume"].fillna(0.0)

    return out.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Features (single stock -> no cross-sectional ranks)
# ---------------------------------------------------------------------------
def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ---------------------------------------------------------------------------
# Resampling (daily <-> weekly)
# ---------------------------------------------------------------------------
# A weekly bar aggregates ~5 trading days, so weekly data has ~1/5 the rows of
# daily. To keep feature windows and the horizon meaning the same number of
# CALENDAR days regardless of bar frequency, we scale row-windows by this.
BARS_PER_TRADING_DAY = {"D": 1.0, "W": 1.0 / 5.0}


def resample_prices(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """freq 'D' returns the daily frame unchanged; 'W' aggregates to weekly
    (Friday-anchored) OHLCV bars: open=first, high=max, low=min, close=last,
    volume=sum."""
    if freq == "D":
        return df
    d = df.set_index("date").sort_index()
    out = (
        d.resample("W-FRI")
        .agg({"open": "first", "high": "max", "low": "min",
              "close": "last", "volume": "sum"})
        .dropna(subset=["close"])
        .reset_index()
    )
    return out


FEATURE_COLS = [
    "mom_5d", "mom_10d", "mom_21d", "mom_63d", "mom_126d",
    "vol_10d", "vol_21d", "vol_regime",
    "px_vs_sma21", "px_vs_sma63", "px_vs_sma126",
    "rsi_14", "macd_hist", "vol_chg_10d", "range_10d",
]


def build_features(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """
    Feature names are stated in TRADING-DAY spans (mom_5d = ~5 trading days of
    momentum). On weekly bars the row-windows are scaled by 1/5 so each feature
    covers the same calendar span as on daily bars. RSI(14) and MACD(12,26,9)
    are kept at their conventional PERIOD counts (i.e. weekly RSI / weekly MACD,
    matching standard trading practice).
    """
    scale = BARS_PER_TRADING_DAY.get(freq, 1.0)

    def w(days, lo=2):
        return max(lo, int(round(days * scale)))

    g = df.sort_values("date").copy()
    close = g["close"]
    ret1 = close.pct_change()

    g["mom_5d"] = close.pct_change(w(5, lo=1))
    g["mom_10d"] = close.pct_change(w(10, lo=1))
    g["mom_21d"] = close.pct_change(w(21))
    g["mom_63d"] = close.pct_change(w(63))
    g["mom_126d"] = close.pct_change(w(126))

    g["vol_10d"] = ret1.rolling(w(10)).std()
    g["vol_21d"] = ret1.rolling(w(21)).std()
    g["vol_regime"] = (g["vol_10d"] > g["vol_21d"].rolling(w(63)).median()).astype(float)

    g["px_vs_sma21"] = close / close.rolling(w(21)).mean() - 1
    g["px_vs_sma63"] = close / close.rolling(w(63)).mean() - 1
    g["px_vs_sma126"] = close / close.rolling(w(126)).mean() - 1

    g["rsi_14"] = _rsi(close, 14)            # conventional 14-period RSI
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    g["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close

    g["vol_chg_10d"] = g["volume"] / g["volume"].rolling(w(10)).mean().replace(0, np.nan) - 1
    g["vol_chg_10d"] = g["vol_chg_10d"].fillna(0.0)
    g["range_10d"] = ((g["high"] - g["low"]) / close).rolling(w(10)).mean()
    return g


def add_label(df: pd.DataFrame, horizon: int = 21, hurdle: float = 0.0) -> pd.DataFrame:
    g = df.sort_values("date").copy()
    fwd = g["close"].shift(-horizon)
    g["fwd_return"] = fwd / g["close"] - 1
    g["label"] = (g["fwd_return"] > hurdle).astype(float)
    g.loc[g["fwd_return"].isna(), "label"] = np.nan
    g["resolve_date"] = g["date"].shift(-horizon)
    return g


# ---------------------------------------------------------------------------
# 75/25 chronological train/test evaluation
# ---------------------------------------------------------------------------
MODEL_PARAMS = dict(
    objective="binary", n_estimators=250, learning_rate=0.03, num_leaves=15,
    max_depth=4, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, random_state=42, n_jobs=-1, verbose=-1,
)


def evaluate_75_25(df: pd.DataFrame, horizon_days: int = 84, freq: str = "D",
                   train_frac: float = 0.75) -> dict:
    """
    Build features+label, split chronologically, train LightGBM, and report
    out-of-sample accuracy with the context that keeps it honest.

    `horizon_days` is the prediction window in CALENDAR trading days (e.g. 84 =
    ~4 months). `freq` is 'D' (daily) or 'W' (weekly). For weekly bars the data
    is resampled first and the horizon is converted from trading days to weeks,
    so "4 months" means the same thing on both. Note: weekly has ~5x FEWER rows,
    so the held-out test set is smaller and the accuracy noisier.
    """
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    bars = resample_prices(df, freq)
    scale = BARS_PER_TRADING_DAY.get(freq, 1.0)
    horizon = max(1, int(round(horizon_days * scale)))   # days -> bar-periods

    feat = add_label(build_features(bars, freq=freq), horizon=horizon)
    labeled = feat[feat["label"].notna()].dropna(subset=FEATURE_COLS).sort_values("date")
    min_rows = 80 if freq == "D" else 40
    if len(labeled) < min_rows or labeled["label"].nunique() < 2:
        raise ValueError(
            "Not enough usable data to train/test at this setting"
            + (" (weekly bars are ~5x fewer rows — load more years)." if freq == "W"
               else ". Load more history (e.g. 5-10 years).")
        )

    days = np.sort(labeled["date"].unique())
    cutoff = days[int(len(days) * train_frac)]
    train = labeled[labeled["resolve_date"] <= cutoff]            # embargoed
    test = labeled[labeled["date"] > cutoff]
    if train.empty or test.empty or train["label"].nunique() < 2:
        raise ValueError("Split produced an empty or single-class set. Load more data.")

    model = LGBMClassifier(**MODEL_PARAMS)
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

    # Latest live signal (most recent row with features, label not yet known)
    feat_ready = feat.dropna(subset=FEATURE_COLS)
    latest_X = feat_ready.iloc[[-1]][FEATURE_COLS]   # double brackets -> DataFrame
    latest_proba = float(model.predict_proba(latest_X)[:, 1][0])

    importance = (
        pd.DataFrame({"feature": FEATURE_COLS, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "freq": freq,
        "horizon_periods": horizon,
        "horizon_days": horizon_days,
        "n_rows": int(len(bars)),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_period": (pd.to_datetime(test["date"].min()).date(),
                        pd.to_datetime(test["date"].max()).date()),
        "accuracy": float((pred == y).mean()),
        "base_rate": float(base_rate),
        "edge_over_base": float((pred == y).mean() - base_rate),
        "auc": auc,
        "precision_up": float((y[up] == 1).mean()) if up.any() else float("nan"),
        "pct_up": float(y.mean()),
        "latest_signal": latest_proba,
        "thin_data": len(test) < (200 if freq == "D" else 60),
        # plotting payload
        "test_dates": pd.to_datetime(test["date"]).values,
        "test_price": test["close"].values,
        "test_proba": p,
        "all_dates": pd.to_datetime(feat["date"]).values,
        "all_price": feat["close"].values,
        "cutoff_date": pd.to_datetime(cutoff),
        "importance": importance,
    }
