"""
STOCK DECISION TREE LAB
=======================
The time-series cousin of the Google Advanced Data Analytics airline-satisfaction
lab. Same workflow you already know:

    EDA -> clean -> features -> split -> Decision Tree -> evaluate (confusion
    matrix, accuracy/precision/recall/F1) -> tune with GridSearchCV -> Random
    Forest (the ensemble upgrade) -> feature importance.

ONE CRITICAL DIFFERENCE FROM THE AIRLINE LAB, flagged in caps where it matters:
the airline rows are independent customers, so a RANDOM train/test split is fine.
STOCK ROWS ARE A TIME SERIES, so a random split lets the model train on the
future and test on the past (leakage). We split CHRONOLOGICALLY instead, and we
use TimeSeriesSplit inside GridSearchCV for the same reason.

Runs offline on synthetic data out of the box (USE_YFINANCE = False) so you can
see it work without internet; flip the flag to pull real data from Yahoo.
"""

# =====================================================================
# Step 1: Imports  (same family of tools as the airline lab)
# =====================================================================
import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.inspection import permutation_importance
import sklearn.metrics as metrics
import matplotlib.pyplot as plt

USE_YFINANCE = False                      # True -> pull real data from Yahoo
TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META",
           "JPM", "XOM", "WMT", "KO", "JNJ", "PG"]
YEARS = 10
HORIZON = 21                              # predict over the next ~1 month
TARGET = "direction"                      # "direction" (hard) or "volatility" (predictable)


# =====================================================================
# Step 2: Load data
# =====================================================================
def load_prices():
    """Long frame: [date, ticker, open, high, low, close, volume]."""
    if USE_YFINANCE:
        import yfinance as yf
        raw = yf.download(TICKERS, period=f"{YEARS}y", auto_adjust=True,
                          progress=False, group_by="ticker")
        frames = []
        for t in TICKERS:
            sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            sub = sub.reset_index().rename(columns=str.lower)
            sub["ticker"] = t
            frames.append(sub[["date", "ticker", "open", "high", "low", "close", "volume"]])
        return pd.concat(frames, ignore_index=True).dropna(subset=["close"])
    # --- synthetic fallback: a universe with a mild cross-sectional momentum
    #     effect and volatility clustering, so both targets have something to learn
    rng = np.random.default_rng(42)
    n = YEARS * 252
    dates = pd.bdate_range("2015-01-01", periods=n)
    frames = []
    for t in TICKERS:
        drift = np.zeros(n); d = 0.0
        h = np.zeros(n); hh = 0.0
        for i in range(n):
            d = 0.985 * d + rng.normal(0, 0.0005); drift[i] = d
            hh = 0.95 * hh + rng.normal(0, 0.15); h[i] = hh
        sigma = 0.012 * np.exp(h)
        ret = drift + sigma * rng.normal(0, 1, n)
        c = 100 * np.exp(np.cumsum(ret))
        hl = np.abs(rng.normal(0, sigma))
        frames.append(pd.DataFrame({"date": dates, "ticker": t, "open": c,
                                    "high": c * (1 + hl), "low": c * (1 - hl),
                                    "close": c, "volume": rng.integers(1e6, 5e6, n)}))
    return pd.concat(frames, ignore_index=True)


# =====================================================================
# Step 3: Feature engineering + target
#   Features are point-in-time (trailing windows only) -- the time-series
#   equivalent of "don't use a column you wouldn't have at prediction time."
# =====================================================================
def add_features_and_target(df):
    parts = []
    for tkr, g in df.groupby("ticker", sort=False):
        g = g.sort_values("date").copy()
        close, ret = g["close"], g["close"].pct_change()
        g["mom_5d"] = close.pct_change(5)
        g["mom_21d"] = close.pct_change(21)
        g["mom_63d"] = close.pct_change(63)
        g["vol_21d"] = ret.rolling(21).std()
        g["px_vs_sma21"] = close / close.rolling(21).mean() - 1
        # RSI(14)
        delta = close.diff()
        up = delta.clip(lower=0).rolling(14).mean()
        dn = (-delta.clip(upper=0)).rolling(14).mean()
        g["rsi_14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
        g["range_10d"] = ((g["high"] - g["low"]) / close).rolling(10).mean()
        # forward outcomes (these may look ahead -- that's the LABEL, which is allowed)
        g["fwd_return"] = close.shift(-HORIZON) / close - 1
        logret = np.log(close).diff()
        g["fwd_vol"] = np.sqrt((logret ** 2).rolling(HORIZON).sum().shift(-HORIZON))
        g["resolve_date"] = g["date"].shift(-HORIZON)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)

    # cross-sectional rank features (each stock vs the universe that day)
    out["xs_mom_21d"] = out.groupby("date")["mom_21d"].rank(pct=True)
    out["xs_vol_21d"] = out.groupby("date")["vol_21d"].rank(pct=True)

    # TARGET (binary, analogous to satisfied/dissatisfied):
    # 1 if the stock is in the TOP HALF of the universe that day by the chosen
    # quantity, else 0 -> ~50% base rate, like the airline lab's 54.7% satisfied.
    rank_col = "fwd_return" if TARGET == "direction" else "fwd_vol"
    grp = out.groupby("date")[rank_col]
    rank, n = grp.rank(method="first"), grp.transform("count")
    mid = (n + 1) / 2
    out["target"] = np.nan
    out.loc[rank > mid, "target"] = 1
    out.loc[rank < mid, "target"] = 0
    out.loc[out[rank_col].isna(), "target"] = np.nan
    return out


FEATURES = ["mom_5d", "mom_21d", "mom_63d", "vol_21d", "px_vs_sma21",
            "rsi_14", "range_10d", "xs_mom_21d", "xs_vol_21d"]


# =====================================================================
# Step 4: THE KEY DIFFERENCE -- chronological train/test split
# =====================================================================
def chronological_split(feat, train_frac=0.75):
    """
    The airline lab did: train_test_split(X, y, test_size=0.25, random_state=0)
    -- a RANDOM split, valid because customers are independent.

    For STOCKS we must split by TIME: train on the earliest 75% of dates, test
    on the most recent 25%. A random split here would scatter future days into
    the training set and inflate every metric. The embargo (resolve_date <=
    cutoff) makes sure no training label was still unknown at the cutoff.
    """
    data = feat[feat["target"].notna()].dropna(subset=FEATURES).sort_values("date")
    days = np.sort(data["date"].unique())
    cutoff = days[int(len(days) * train_frac)]
    train = data[data["resolve_date"] <= cutoff]
    test = data[data["date"] > cutoff]
    return train, test, cutoff


# =====================================================================
# Helper: evaluate like the airline lab (+ the base-rate check you added)
# =====================================================================
def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    base = max(y_test.mean(), 1 - y_test.mean())
    acc = metrics.accuracy_score(y_test, pred)
    print(f"\n{name}")
    print(f"  Accuracy : {acc:.4f}   (base rate {base:.4f}  ->  edge {acc-base:+.4f})")
    print(f"  Precision: {metrics.precision_score(y_test, pred):.4f}")
    print(f"  Recall   : {metrics.recall_score(y_test, pred):.4f}")
    print(f"  F1       : {metrics.f1_score(y_test, pred):.4f}")
    if hasattr(model, "predict_proba"):
        print(f"  AUC      : {metrics.roc_auc_score(y_test, model.predict_proba(X_test)[:,1]):.4f}")
    return acc


# =====================================================================
# Main
# =====================================================================
def main():
    print(f"=== STOCK DECISION TREE LAB · target = {TARGET} · horizon = {HORIZON}d ===")
    prices = load_prices()
    print(f"Loaded {len(prices):,} rows across {prices['ticker'].nunique()} tickers "
          f"({'Yahoo' if USE_YFINANCE else 'synthetic'} data)")

    feat = add_features_and_target(prices)
    train, test, cutoff = chronological_split(feat)
    X_train, y_train = train[FEATURES], train["target"]
    X_test, y_test = test[FEATURES], test["target"]
    print(f"Train: {len(train):,} rows (through {pd.to_datetime(cutoff).date()})  |  "
          f"Test: {len(test):,} rows (after)")

    # Step 5: baseline single Decision Tree (like the airline lab)
    dt = DecisionTreeClassifier(random_state=0).fit(X_train, y_train)
    evaluate("Decision Tree (untuned, full depth)", dt, X_test, y_test)

    # Step 6: tune with GridSearchCV -- but TimeSeriesSplit, not random folds
    params = {"max_depth": [3, 5, 8, 12], "min_samples_leaf": [20, 50, 100]}
    grid = GridSearchCV(DecisionTreeClassifier(random_state=0), params,
                        scoring="f1", cv=TimeSeriesSplit(n_splits=5), refit=True)
    grid.fit(X_train, y_train)
    print(f"\nBest tree params: {grid.best_params_}")
    evaluate("Decision Tree (tuned)", grid.best_estimator_, X_test, y_test)

    # Step 7: Random Forest -- the ENSEMBLE upgrade (your cert's ensemble module)
    rf = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=50,
                                max_features="sqrt", random_state=0, n_jobs=-1)
    rf.fit(X_train, y_train)
    evaluate("Random Forest (ensemble)", rf, X_test, y_test)

    # Step 8: feature importance (Gini) + the more robust permutation importance
    gini = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    perm = permutation_importance(rf, X_test, y_test, n_repeats=5, random_state=0, n_jobs=-1)
    perm = pd.Series(perm.importances_mean, index=FEATURES).sort_values(ascending=False)
    print("\nGini importance (top 5):       ", list(gini.head().index))
    print("Permutation importance (top 5):", list(perm.head().index))
    print("  ^ permutation importance is the more trustworthy ranking (Gini is")
    print("    biased toward high-cardinality / correlated features).")

    print("\nNote: with TARGET='direction' expect AUC ~0.52-0.55 on real data "
          "(markets are efficient). Switch TARGET='volatility' for the genuinely\n"
          "predictable target -- same pipeline, much higher AUC, like the airline\n"
          "lab's strong signal.")


if __name__ == "__main__":
    main()
