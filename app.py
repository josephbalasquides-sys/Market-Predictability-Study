"""
app.py -- desktop GUI for the POOLED, cross-sectional model.

    python app.py

You give it a universe (several symbols), it trains ONE model across all of
them to predict whether each stock will BEAT THE MEDIAN over the chosen
horizon, then reports out-of-sample accuracy with a ~50% base rate (so the
number is finally meaningful) plus a decile-lift chart showing whether higher
model confidence really means a higher hit rate.

Heavy lifting is in core_pooled.py (and core.py for per-ticker features).
"""
import threading
import traceback
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import core_pooled as cp
import core_vol as cv

HORIZONS = {"1 month (21d)": 21, "2 months (42d)": 42,
            "3 months (63d)": 63, "4 months (84d)": 84}
FREQS = {"Daily": "D", "Weekly": "W"}
TARGETS = {"Volatility (predictable)": "vol", "Direction (hard)": "dir"}
DEFAULT_UNIVERSE = "AAPL, MSFT, NVDA, AMZN, GOOGL, META, JPM, XOM, WMT, KO, JNJ, PG"


class PooledApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stock Direction ML  —  Pooled / Cross-Sectional")
        self.geometry("1000x760")
        self.minsize(920, 680)
        self.data: pd.DataFrame | None = None
        self.source = tk.StringVar(value="No universe loaded")
        self._controls()
        self._results()
        self._chart()

    def _controls(self):
        load = ttk.LabelFrame(self, text="1 · Load a universe (several symbols)")
        load.pack(fill="x", padx=12, pady=(12, 6))
        ttk.Label(load, text="Symbols (comma-separated):")\
            .grid(row=0, column=0, padx=6, pady=8, sticky="w")
        self.symbols_var = tk.StringVar(value=DEFAULT_UNIVERSE)
        ttk.Entry(load, textvariable=self.symbols_var, width=60)\
            .grid(row=0, column=1, columnspan=3, padx=4, sticky="we")
        ttk.Label(load, text="Years:").grid(row=1, column=0, padx=6, sticky="w")
        self.years_var = tk.IntVar(value=10)
        ttk.Spinbox(load, from_=3, to=20, textvariable=self.years_var, width=5)\
            .grid(row=1, column=1, sticky="w", padx=4)
        ttk.Button(load, text="Fetch from Yahoo", command=self.on_fetch)\
            .grid(row=1, column=2, padx=6, pady=6, sticky="w")
        ttk.Button(load, text="Import Excel/CSV…", command=self.on_import)\
            .grid(row=1, column=3, padx=4, sticky="w")
        ttk.Label(load, textvariable=self.source, foreground="#555")\
            .grid(row=2, column=0, columnspan=4, padx=6, pady=(0, 6), sticky="w")
        load.columnconfigure(1, weight=1)

        run = ttk.LabelFrame(self, text="2 · Train & evaluate")
        run.pack(fill="x", padx=12, pady=6)
        ttk.Label(run, text="Target:").grid(row=0, column=0, padx=6, pady=8)
        self.t_var = tk.StringVar(value="Volatility (predictable)")
        ttk.Combobox(run, textvariable=self.t_var, values=list(TARGETS),
                     state="readonly", width=20).grid(row=0, column=1, padx=4)
        ttk.Label(run, text="Horizon:").grid(row=0, column=2, padx=(12, 4))
        self.h_var = tk.StringVar(value="1 month (21d)")
        ttk.Combobox(run, textvariable=self.h_var, values=list(HORIZONS),
                     state="readonly", width=14).grid(row=0, column=3, padx=4)
        ttk.Label(run, text="Bars:").grid(row=0, column=4, padx=(12, 4))
        self.f_var = tk.StringVar(value="Daily")
        ttk.Combobox(run, textvariable=self.f_var, values=list(FREQS),
                     state="readonly", width=9).grid(row=0, column=5, padx=4)
        ttk.Button(run, text="Train & Evaluate", command=self.on_eval)\
            .grid(row=0, column=6, padx=10)
        ttk.Label(run, text="75/25 chronological · top-half label (base rate ≈ 50%)")\
            .grid(row=1, column=0, columnspan=7, padx=8, pady=(0, 6), sticky="w")

        self.status = tk.StringVar(value="Ready. Tip: 10+ symbols and 10y works well.")
        ttk.Label(self, textvariable=self.status, relief="sunken", anchor="w")\
            .pack(fill="x", side="bottom", ipady=2)

    def _results(self):
        r = ttk.LabelFrame(self, text="3 · Results  (relative target → base rate ≈ 50%)")
        r.pack(fill="x", padx=12, pady=6)
        self.mv = {}
        names = ["Accuracy", "Base rate", "Edge over base", "AUC",
                 "Precision", "Universe", "Test rows", "Test period"]
        for i, n in enumerate(names):
            ttk.Label(r, text=n + ":", font=("", 9, "bold"))\
                .grid(row=i // 4, column=(i % 4) * 2, sticky="e", padx=(10, 4), pady=4)
            v = tk.StringVar(value="—")
            self.mv[n] = v
            ttk.Label(r, textvariable=v, width=18)\
                .grid(row=i // 4, column=(i % 4) * 2 + 1, sticky="w", pady=4)
        self.note = tk.StringVar(value="")
        ttk.Label(r, textvariable=self.note, foreground="#a33",
                  wraplength=940, justify="left")\
            .grid(row=2, column=0, columnspan=8, sticky="w", padx=10, pady=(2, 6))

    def _chart(self):
        f = ttk.LabelFrame(self, text="Decile lift — does higher confidence mean a higher hit rate?")
        f.pack(fill="both", expand=True, padx=12, pady=(6, 12))
        self.fig = Figure(figsize=(8, 3.3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Evaluate to see the decile-lift chart")
        self.canvas = FigureCanvasTkAgg(self.fig, master=f)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---- async helpers -------------------------------------------------
    def _async(self, fn, done):
        def work():
            try:
                res = fn()
                self.after(0, lambda: done(res))
            except Exception as e:
                msg = str(e)
                self.after(0, lambda: self._err(msg))
                traceback.print_exc()
        threading.Thread(target=work, daemon=True).start()

    def _err(self, msg):
        self.status.set("Error.")
        messagebox.showerror("Error", msg)

    def _symbols(self):
        return [s.strip().upper() for s in self.symbols_var.get().split(",") if s.strip()]

    def on_fetch(self):
        syms = self._symbols()
        if len(syms) < 5:
            return self._err("Enter at least 5 symbols for a pooled model.")
        yrs = int(self.years_var.get())
        self.status.set(f"Downloading {len(syms)} symbols × {yrs}y…")
        self._async(lambda: cp.load_universe_yfinance(syms, years=yrs),
                    lambda df: self._loaded(df, f"Yahoo · {yrs}y"))

    def on_import(self):
        path = filedialog.askopenfilename(
            title="Select multi-symbol price file",
            filetypes=[("Excel/CSV", "*.xlsx *.xls *.csv"), ("All files", "*.*")])
        if not path:
            return
        self.status.set("Reading file…")
        self._async(lambda: cp.load_universe_excel(path),
                    lambda df: self._loaded(df, f"File: {path.split('/')[-1]}"))

    def _loaded(self, df, src):
        self.data = df
        n = df["ticker"].nunique()
        span = f"{df['date'].min().date()} → {df['date'].max().date()}"
        self.source.set(f"{src} · {n} symbols · {len(df):,} rows · {span}")
        self.status.set("Universe loaded. Pick horizon/bars and evaluate.")

    def on_eval(self):
        if self.data is None:
            return self._err("Load a universe first.")
        h = HORIZONS[self.h_var.get()]
        fr = FREQS[self.f_var.get()]
        tgt = TARGETS[self.t_var.get()]
        self.status.set(f"Training {self.t_var.get()} model…")
        evaluator = (cv.evaluate_vol_75_25 if tgt == "vol"
                     else cp.evaluate_pooled_75_25)
        self._async(lambda: evaluator(self.data, horizon_days=h, freq=fr), self._show)

    def _show(self, r):
        m = self.mv
        m["Accuracy"].set(f"{r['accuracy']*100:.1f}%")
        m["Base rate"].set(f"{r['base_rate']*100:.1f}%")
        m["Edge over base"].set(f"{r['edge_over_base']*100:+.1f} pts")
        m["AUC"].set(f"{r['auc']:.3f}")
        m["Precision"].set(f"{r['precision_up']*100:.1f}%")
        m["Universe"].set(f"{r['n_tickers']} symbols")
        m["Test rows"].set(f"{r['test_rows']:,}")
        m["Test period"].set(f"{r['test_period'][0]} → {r['test_period'][1]}")

        notes = []
        if r["edge_over_base"] <= 0.01 or (r["auc"] == r["auc"] and r["auc"] <= 0.52):
            notes.append("⚠ Edge ≈ 0 / AUC ≈ 0.5 → no real skill here. That's a "
                         "common, honest result; markets are hard. Try a different "
                         "horizon or universe, but don't trade a near-zero edge.")
        else:
            notes.append(f"This model shows a real edge: AUC {r['auc']:.3f}, "
                         f"{r['edge_over_base']*100:+.1f} pts over base. Check the "
                         "lift chart rises left→right before trusting it.")
        self.note.set("  ".join(notes))
        self.status.set(f"Done · {r['n_tickers']} symbols · horizon {r['horizon_days']}d "
                        f"· {r['freq']} bars · test {r['test_period'][0]}→{r['test_period'][1]}")
        self._plot(r)

    def _plot(self, r):
        self.ax.clear()
        is_vol = r.get("target") == "volatility"
        ylab = "% in high-volatility half" if is_vol else "% that beat the median"
        if len(r["lift_y"]):
            x = list(range(1, len(r["lift_y"]) + 1))
            colors = ["#2c6" if v >= r["lift_base"] else "#d66" for v in r["lift_y"]]
            self.ax.bar(x, [v * 100 for v in r["lift_y"]], color=colors, alpha=0.85)
            self.ax.axhline(r["lift_base"] * 100, color="#555", ls="--", lw=1,
                            label=f"avg hit rate {r['lift_base']*100:.0f}%")
            self.ax.set_xlabel("Model-confidence decile (1 = lowest P, 10 = highest)")
            self.ax.set_ylabel(ylab)
            self.ax.set_title("Skilled model rises left → right; flat = no skill")
            self.ax.legend(loc="upper left", fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    PooledApp().mainloop()
