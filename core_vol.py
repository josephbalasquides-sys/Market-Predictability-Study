"""
core_vol.py -- the VOLATILITY target.

Same pooled pipeline, different question. Instead of "will this stock beat its
peers" (direction, near-unpredictable, AUC ~0.55), this predicts "will this
stock be in the HIGH-VOLATILITY half of the universe over the next N days."

Why this can legitimately hit a high AUC where direction can't: volatility
CLUSTERS. Calm follows calm, turbulence follows turbulence (the GARCH effect).
Recent realized volatility is a strong, honest predictor of future volatility,
so the model has real, persistent signal to learn -- no leakage required. The
high AUC is genuine; it just comes from a phenomenon the market doesn't
arbitrage away the way it does return direction.

Reuses core_pooled's loaders, base features, cross-sectional ranks, and the
shared top/bottom-half labeler.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

import core
import core_pooled as cp

VOL_EXTRA = ["rv_5d", "rv_21d", "rv_63d", "parkinson_10d", "absret_max_10d", "rv_trend"]
FEATURE_COLS = cp.FEATURE_COLS + VOL_EXTRA


def build_vol_features(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """Base pooled features + volatility-specific predictors, all point-in-time
    (trailing windows only). Windows scale with bar frequency like core.py."""
    base = cp.build_features_pooled(df, freq=freq)
    scale = core.BARS_PER_TRADING_DAY.get(freq, 1.0)

    def w(days, lo=2):
        return max(lo, int(round(days * scale)))

    parts = []
    for tkr, g in base.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        logret = np.log(g["close"]).diff()
        g["rv_5d"] = logret.rolling(w(5)).std()
        g["rv_21d"] = logret.rolling(w(21)).std()
        g["rv_63d"] = logret.rolling(w(63)).std()
        # Parkinson high-low range estimator of vol (uses the daily range)
        hl = np.log((g["high"] / g["low"]).replace(0, np.nan))
        g["parkinson_10d"] = np.sqrt((hl ** 2).rolling(w(10)).mean() / (4 * np.log(2)))
        g["absret_max_10d"] = logret.abs().rolling(w(10)).max()
        # short-vs-long vol: >0 means vol is rising (expansion), <0 contracting
        g["rv_trend"] = g["rv_5d"] / g["rv_21d"].replace(0, np.nan) - 1
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out[VOL_EXTRA] = out[VOL_EXTRA].replace([np.inf, -np.inf], np.nan)
    return out


def add_vol_label(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Forward realized volatility over the next `horizon` periods, then the
    cross-sectional top/bottom-half label (~50% base rate). Label uses only
    FUTURE returns (that's the target); features use only the past.
    """
    parts = []
    for tkr, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        logret = np.log(g["close"]).diff()
        sq = logret ** 2
        # sum of squared returns over t+1..t+H, aligned at t -> forward realized vol
        g["fwd_vol"] = np.sqrt(sq.rolling(horizon).sum().shift(-horizon))
        g["resolve_date"] = g["date"].shift(-horizon)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out["label"] = cp.top_half_label(out, "fwd_vol")
    return out


def evaluate_vol_75_25(df: pd.DataFrame, horizon_days: int = 21, freq: str = "D",
                       train_frac: float = 0.75, min_universe: int = 5) -> dict:
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score

    n_tickers = df["ticker"].nunique()
    if n_tickers < min_universe:
        raise ValueError(f"Need at least {min_universe} symbols; got {n_tickers}.")

    bars = cp._resample_universe(df, freq)
    scale = core.BARS_PER_TRADING_DAY.get(freq, 1.0)
    horizon = max(2, int(round(horizon_days * scale)))

    feat = add_vol_label(build_vol_features(bars, freq=freq), horizon)
    labeled = feat[feat["label"].notna()].dropna(subset=FEATURE_COLS).sort_values("date")
    if len(labeled) < 200 or labeled["label"].nunique() < 2:
        raise ValueError("Not enough usable rows. Add more symbols or history.")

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

    tdf = test.copy()
    tdf["proba"] = p
    try:
        tdf["decile"] = pd.qcut(tdf["proba"], 10, labels=False, duplicates="drop")
        lift = tdf.groupby("decile")["label"].mean()
        lift_x, lift_y = lift.index.to_numpy(), lift.to_numpy()
    except (ValueError, IndexError):
        lift_x, lift_y = np.array([]), np.array([])

    importance = (
        pd.DataFrame({"feature": FEATURE_COLS, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False).reset_index(drop=True)
    )

    return {
        "target": "volatility",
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
        "importance": importance,
    }
