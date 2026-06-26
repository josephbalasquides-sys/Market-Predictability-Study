# Market Predictability Study
### What stock markets actually let you predict: a cross-sectional ML study

One rigorous, leakage-controlled machine-learning pipeline, pointed at two different questions about the stock market. The result is a study in knowing which questions are answerable. **Direction is near-unpredictable, volatility is not**, and the project is built to prove that honestly rather than hide it behind a flattering number.

![Direction vs volatility AUC](images/direction_vs_volatility.png)

## The one-sentence takeaway

The algorithm decides how much of the available signal you capture; the **market** decides how much signal exists in the first place. Predicting which stocks will *outperform* lands barely above a coin flip (AUC ~0.55), because direction is the most arbitraged quantity in finance. Predicting which stocks will be *most volatile* reaches AUC ~0.81, legitimately, because volatility clusters and the market doesn't compete that away.

## Results (real data, out-of-sample)

12 liquid large-caps, 10 years, chronological 75/25 split, base rate ~50%.

| Universe | Target | AUC | Read |
|---|---|---|---|
| Speculative small-caps | Direction | 0.495 | No skill (noise) |
| Liquid large-caps | Direction | 0.549 | Small but real edge |
| Liquid large-caps | Volatility | 0.811 | Strong, legitimate signal |

The same pipeline produces all three numbers. The contrast, not any single number, is the finding.

## Why it's built to be honest

Most "stock prediction" projects quietly cheat: a random train/test split that leaks the future into the past, an accuracy number inflated by a skewed base rate, or a backtest that ignores trading costs. This pipeline is built to avoid exactly those traps.

- **Cross-sectional pooling.** One model trained across a whole universe, learning patterns that generalize across names instead of quirks of one stock.
- **Balanced relative target.** Each stock is ranked against its peers and the top half labeled positive, so the base rate is ~50% and accuracy is meaningful (no "stocks drift up, so always predict up" illusion).
- **Chronological split with an embargo.** Train on the earliest 75% of dates, test on the most recent 25%, never a random split, which on time-series data lets the model train on the future. The embargo drops any training row whose outcome wasn't yet known at the cutoff.
- **Honest metrics.** Every accuracy is shown next to its base rate and edge, alongside AUC (immune to the base-rate trap) and a decile-lift check that confirms the model's confident calls actually outperform its unconfident ones.

## Why volatility is predictable and direction isn't

Direction is arbitraged away by millions of competing investors, so its edge is nearly gone, and any high AUC on direction almost always signals a data leak, not skill. Volatility is different: it **clusters**. Calm follows calm and turbulence follows turbulence (the GARCH effect), so recent realized volatility strongly predicts future volatility. The high AUC on volatility is real signal the market doesn't erase. Fittingly, the model's most important feature for volatility is the cross-sectional volatility rank, exactly what the clustering story predicts.

## What's in here

- `stock_tree_lab.py`: a self-contained, lab-style script (Decision Tree, then a tuned tree via `GridSearchCV` with `TimeSeriesSplit`, then a Random Forest ensemble, then feature importance). Runs offline on synthetic data out of the box; flip `USE_YFINANCE = True` for live data, and switch `TARGET` between `"direction"` and `"volatility"`.
- `app.py` plus `core.py`, `core_pooled.py`, `core_vol.py`: a Tkinter desktop app. Load a universe (Yahoo Finance or Excel), choose target/horizon/bar frequency, train, and see metrics plus a decile-lift chart.
- `sample_universe_SYNTHETIC.xlsx`: fake price data (with both a directional and a volatility signal) so everything runs without internet.
- `images/`: the charts.

## How to run

Use Python 3.12 or 3.13 (the ML libraries may lag on 3.14).

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python stock_tree_lab.py       # the lab-style script (offline by default)
python app.py                  # the desktop app
```

## What I learned

A better algorithm captures more of the signal that exists; it cannot manufacture signal the market doesn't contain. Tuning and ensembling moved every result, but they couldn't lift direction past its efficient-market ceiling. The honest 0.55 on direction is a more valuable result than a flashy 0.80 would be, because 0.80 on direction would mean a leak. Being able to explain *why* the volatility 0.81 is trustworthy while a direction 0.81 wouldn't be is the actual skill on display.

## Limitations

This is a research and methodology study, not a trading system. The direction edge is thin enough that real transaction costs would likely consume it, the large-cap universe is hand-selected from known survivors (survivorship bias), and the result rests on a single out-of-sample window. The volatility model predicts *which* stocks will move, not *which direction*; its real use is risk management and position sizing, not stock picking.

## Stack

Python, pandas, NumPy, scikit-learn, LightGBM, matplotlib; Tkinter desktop UI; Yahoo Finance (`yfinance`) and Excel data ingestion.
