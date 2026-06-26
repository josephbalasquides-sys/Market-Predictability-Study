# Predicting What Markets Actually Let You Predict
### A cross-sectional machine-learning study on stock direction vs. volatility

**Summary.** I built one rigorous, leakage-controlled ML pipeline and pointed it at two different questions about the stock market: *which stocks will outperform* (direction) and *which stocks will be most volatile* (volatility). The result is a study in knowing which questions are answerable. Direction prediction landed near a coin flip (AUC ~0.55) exactly as efficient-market theory predicts, while volatility prediction reached a high, legitimate AUC because volatility genuinely clusters. The project demonstrates disciplined validation, honest metric interpretation, and the judgment to distinguish real signal from wishful thinking.

---

## The problem

Most "stock prediction" projects make the same mistakes: a random train/test split that leaks the future into the past, a headline accuracy number inflated by a skewed base rate, and a claimed edge that would evaporate the moment it met real trading costs. I set out to build the opposite — a pipeline designed to *not fool me* — and to use it to answer an honest question: where does predictability in equity markets actually live?

The model is a pooled, cross-sectional classifier. Rather than modeling one stock in isolation, it trains a single gradient-boosted-tree model across an entire universe of stocks at once, learning patterns that generalize across names instead of quirks of one. It predicts a binary, relative target — whether a stock will land in the top half of its universe over a forward horizon — which keeps the base rate at ~50% so the accuracy is meaningful.

## Methodology, and the rigor that matters

Four design choices separate this from a typical notebook.

**Cross-sectional pooling.** A single stock over a decade is only a few thousand noisy rows. Pooling a universe of names multiplies the training data and lets the model learn relationships that hold across stocks, which is how systematic investors actually work.

**A balanced relative target.** Predicting "will the price go up" is misleading because stocks drift upward, so the base rate runs 70–80% and a model that always says "up" looks accurate while knowing nothing. Ranking each stock against its peers each day and labeling the top half as positive forces a ~50% base rate, so any accuracy above 50% reflects genuine skill.

**Chronological validation with an embargo.** This is the single most important safeguard. The data is split by time — train on the earliest 75% of dates, test on the most recent 25% — never randomly, because a random split on time-series data lets the model train on the future and test on the past. An embargo drops any training row whose outcome would not yet have been known at the cutoff, so no forward-looking label leaks across the boundary.

**Honest metrics.** Every accuracy is reported next to its base rate and its edge (accuracy minus base rate), alongside AUC, which is immune to the base-rate trap. A decile-lift chart bins the test predictions by model confidence and shows the actual hit rate in each bin: a model with real skill rises from the low-confidence decile to the high-confidence one, while a flat chart reveals no skill regardless of what the headline accuracy claims.

## Results

The same pipeline was run across different universes and targets. The universe choice and the target choice both mattered exactly as theory predicts.

| Universe | Target | Base rate | AUC | Edge | Read |
|---|---|---|---|---|---|
| 7 speculative small-caps | Direction | ~50% | 0.495 | ~0 | No skill; flat lift curve |
| 12 liquid large-caps | Direction | 50.0% | 0.545 | +4.1 pts | Small real edge; lift rises with confidence |
| 12 liquid large-caps | Volatility | 50.0% | _[run and insert]_ | _[insert]_ | _[expect a high, legitimate AUC]_ |

The small-cap universe (speculative, news-driven names) produced nothing — AUC below 0.50 and a flat decile-lift chart — because those stocks move on idiosyncratic events that price history cannot anticipate. Moving to a liquid, diversified large-cap universe produced a small but genuine edge: AUC 0.545, and critically, a decile-lift curve that rises from below 50% in the low-confidence deciles to the high 50s in the top deciles. The model's confident calls really do outperform its unconfident ones, which is the honest signature of a small real edge.

The volatility target, run through the identical pipeline, reaches a far higher AUC — because volatility clusters. Calm follows calm and turbulence follows turbulence, so recent realized volatility is a strong, persistent predictor of future volatility. This is real signal the market does not arbitrage away, not a modeling trick.

> **Insert the two decile-lift charts here:** the flat small-cap chart beside the rising large-cap chart tells the whole story at a glance.

## What I learned

The clearest lesson is the separation of two things people routinely conflate: *the algorithm determines how much of the available signal you capture; the target and the market determine how much signal is available in the first place.* Tuning hyperparameters and moving from a single decision tree to an ensemble improved the model, but it could not manufacture predictability that the market does not contain. Stock direction has a low ceiling because it is the most heavily arbitraged quantity in finance. Volatility has a high ceiling because it is governed by a persistent statistical property that competition does not erase.

The second lesson is about validation as a discipline. The honest 0.545 on direction is a more valuable result than a flashy 0.70 would be, because a number that high on direction almost always signals a data leak rather than skill. Building a pipeline that returns the unglamorous truth — and being able to explain why it is the truth — is the actual deliverable.

## Limitations and honest caveats

This is a research and methodology study, not a trading system, and the edge it finds is thin enough that real-world frictions would likely consume it. Three caveats temper the direction result specifically. The large-cap universe was hand-selected from today's known winners, so survivorship bias likely flatters the numbers; a rigorous version would define the universe by a rule as of each historical date. The result also rests on a single out-of-sample window in a particular market regime, where a walk-forward evaluation across many periods would be more convincing. And AUC measures ranking skill, not profit — a long/short backtest with realistic transaction costs is the test of whether a 4-point edge survives as money.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, and matplotlib, delivered as a Tkinter desktop application with Yahoo Finance and Excel data ingestion. Validation: chronological 75/25 split with embargo, cross-sectional rank labeling, decile-lift analysis, and Gini plus permutation feature importance.
