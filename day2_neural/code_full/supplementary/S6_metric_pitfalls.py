# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Supplementary S6 — Why we don't hand-write forecast metrics
#
# *Supplementary to Day 2. Runs in a few seconds, no data download.*
#
# A metric looks like one line of numpy. Each cell below writes that one line the obvious way and compares it
# with Nixtla's `utilsforecast.losses`, the package the labs score with. Every example is tiny and invented so
# the arithmetic can be checked by eye.
#
# Two lessons, not one:
#
# 1. **Hand-written metrics fail silently.** No error, just a different number (or `nan`, or `inf`).
# 2. **A library is not a free pass either.** It makes *documented* choices (skip NaN, drop zero actuals, return
#    `inf`), and some mistakes happen before the metric is called (joins, dtypes). Know what the library does and
#    check the inputs.
#
# | # | Pitfall | Hand-written | `utilsforecast` |
# |---|---|---|---|
# | 1 | Missing actuals | `nan` or quietly skipped, depending on numpy vs pandas | skips NaN, per series |
# | 2 | Missing forecasts | the model that failed looks *better* | same: you must align rows first |
# | 3 | Zero actuals in MAPE | `inf` | drops the zero weeks, MAPE from 1 of 4 weeks |
# | 4 | sMAPE definition | 0–200 scale, `nan` at 0/0 | 0–1 scale, 0 at 0/0 |
# | 5 | MASE scale | seasonality / scaling window change the verdict | you still choose `seasonality` and `train_df` |
# | 6 | Series with no variation in training | `inf` | `inf` too |
# | 7 | Per-series vs pooled | two "WAPE"s differing 5× | per series; pooling is your choice |
# | 8 | Dates that don't line up | zero rows scored, no error | same: the join happens before the metric |
# | 9 | Integer dtypes | unsigned wrap-around, int16 overflow | same |
# | 10 | Shapes, axes, sign | `(n,1) - (n,)` broadcasts to `n×n`; bias sign flips | long format and fixed sign avoid it |

# %%
import numpy as np
import pandas as pd
from utilsforecast import losses as L

pd.set_option("display.precision", 3)

# %% [markdown]
# ## 1. Missing actuals
#
# Two items, four weeks. Item `a` has one missing week (a stock-out we blanked, a failed load). The model `m`
# forecasts 11 for `a` and 1 for `b`.

# %%
df = pd.DataFrame({
    "unique_id": ["a"] * 4 + ["b"] * 4,
    "y": [10, 12, np.nan, 11, 0, 0, 3, 0],
    "m": [11, 11, 11, 11, 1, 1, 1, 1],
})
err = (df.y - df.m).abs()

print("numpy array   :", np.mean(err.to_numpy()))   # nan: one gap kills the whole score
print("pandas Series :", err.mean())                # 1.0: the gap is skipped, no warning
print("np.nanmean    :", np.nanmean(err))           # 1.0: same, and it hides how many rows were used

# %%
L.mae(df, ["m"])  # per series; pandas/polars skip the NaN (a's MAE is over 3 weeks, not 4)

# %% [markdown]
# Same data, same formula: `nan` or `1.0` depending on whether `.to_numpy()` was called somewhere upstream. The
# library also skips the gap, but it does so on purpose, and per series, so you can see it. **Check:** count the
# non-missing rows per series before scoring.

# %% [markdown]
# ## 2. Missing forecasts make a model look better
#
# Model `B` crashed (or returned NaN) on the one hard week, the promotion spike. Skipping NaN now rewards failure.

# %%
d2 = pd.DataFrame({"unique_id": "a", "y": [10, 10, 40, 10],
                   "A": [10, 10, 25, 10],
                   "B": [11, 11, np.nan, 11]})
L.mae(d2, ["A", "B"])  # B "wins" 1.0 vs 3.75 because its worst week isn't scored

# %%
common = d2.dropna(subset=["y", "A", "B"])  # compare models on the same rows, or treat a failure as a failure
L.mae(common, ["A", "B"])

# %% [markdown]
# ## 3. MAPE with zero actuals (intermittent sales)
#
# Item `b` sells 0, 0, 3, 0. Most of our 17,241 items have weeks like this.

# %%
b = df[df.unique_id == "b"]
with np.errstate(divide="ignore"):  # numpy would warn; pandas would not even warn
    print("hand MAPE:", np.mean(np.abs(b.y - b.m) / np.abs(b.y)))  # inf

L.mape(b, ["m"])  # 0.667: zeros become NaN and are skipped, so this is |3-1|/3 from 1 of 4 weeks

# %%
L.wape(b, ["m"])  # sum|e| / sum|y| = 5/3: uses all four weeks. Use WAPE or MASE for intermittent demand.

# %% [markdown]
# ## 4. "sMAPE" is several metrics with one name

# %%
y, f = np.array([0.0, 10.0]), np.array([0.0, 5.0])
with np.errstate(invalid="ignore"):
    print("M4-style 200·|e|/(|y|+|f|):", np.mean(200 * np.abs(y - f) / (np.abs(y) + np.abs(f))))  # nan (0/0)

L.smape(pd.DataFrame({"unique_id": "a", "y": y, "m": f}), ["m"])  # 0.167: |e|/(|y|+|f|), 0/0 counted as 0

# %% [markdown]
# Same name, a factor of 200 apart, and a different answer for a week with no sales and no forecast. Never compare
# an sMAPE from one paper or tool with another without reading the formula.

# %% [markdown]
# ## 5. MASE depends on how you scale it
#
# MASE = MAE of the forecast / MAE of a naive forecast **on the training data**. Below: three years of a weekly
# series with a yearly cycle, a seasonal-naive forecast for the last 14 weeks, and three plausible scalings.

# %%
rng = np.random.default_rng(0)
t = np.arange(156)
y = 100 + 30 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 3, 156)
train = pd.DataFrame({"unique_id": "a", "ds": t[:142], "y": y[:142]})
test = pd.DataFrame({"unique_id": "a", "ds": t[142:], "y": y[142:], "snaive": y[90:104]})

for s in (1, 52):
    print(f"utilsforecast, seasonality={s:>2}:", L.mase(test, ["snaive"], seasonality=s, train_df=train).snaive.item())

mae = np.mean(np.abs(test.y - test.snaive))
print("hand, scaled on the test weeks :", mae / np.mean(np.abs(np.diff(test.y))))

# %% [markdown]
# 0.86, 0.94 or 1.15: the same forecast is "better than naive" or "worse than naive" depending on the scaling.
# The library removes the third mistake (it always scales on `train_df`), but the seasonality is still your
# choice, and it must be the same for every model on the leaderboard (Day 2 uses 52 for RMSSE).

# %% [markdown]
# ## 6. A series that never moved in training

# %%
tr0 = pd.DataFrame({"unique_id": "z", "ds": range(60), "y": 0.0})       # new or dead item: all zeros
te0 = pd.DataFrame({"unique_id": "z", "ds": [60, 61], "y": [0.0, 1.0], "m": [0.0, 0.0]})
L.mase(te0, ["m"], seasonality=52, train_df=tr0)  # inf: scale is 0. One such item makes the mean over items inf.

# %% [markdown]
# The library does the honest thing (`inf`) and leaves the decision to you: drop such items, report them apart,
# or use the median. A hand-written version would give the same `inf`, or `nan` if it also divided 0 by 0.

# %% [markdown]
# ## 7. Per-series average or pooled?

# %%
d7 = pd.DataFrame({"unique_id": ["big"] * 4 + ["small"] * 4,
                   "y": [100] * 4 + [1] * 4,
                   "m": [110] * 4 + [2] * 4})
per_series = L.wape(d7, ["m"])
print(per_series, "\n")
print("mean of per-series WAPE:", per_series.m.mean())                     # 0.55: the tiny item dominates
print("pooled WAPE            :", (d7.y - d7.m).abs().sum() / d7.y.abs().sum())  # 0.109: volume-weighted

# %% [markdown]
# Both are "WAPE". Day 1 and Day 2 report the mean over items, and say so. Whatever you pick, use the same one for
# every model.

# %% [markdown]
# ## 8. Dates that don't line up
#
# Our weeks end on Wednesday (`W-WED`). pandas' `freq="W"` means **Sunday**. A forecast built with the default
# then joins to nothing.

# %%
actual = pd.DataFrame({"unique_id": "a", "ds": pd.date_range("2025-04-16", periods=14, freq="W-WED"), "y": 5.0})
fcst = pd.DataFrame({"unique_id": "a", "ds": pd.date_range("2025-04-16", periods=14, freq="W"), "m": 5.0})
merged = actual.merge(fcst, on=["unique_id", "ds"])
print(len(merged), "rows scored")  # 0, no error
L.mae(merged, ["m"])               # an empty table: the library can't help, the join happened first

# %%
# The check that catches it (and catches duplicated rows from a many-to-many join):
# assert len(merged) == len(actual), f"scored {len(merged)} of {len(actual)} rows"

# %% [markdown]
# ## 9. Integer dtypes
#
# Sales are counts, and casting them to small integers to save memory is common.

# %%
d9 = pd.DataFrame({"unique_id": "a",
                   "y": np.array([3, 0, 5], dtype="uint16"),
                   "m": np.array([5, 2, 4], dtype="uint16")})
print("true MAE:", np.mean(np.abs(d9.y.astype(float) - d9.m)))  # 1.67
L.mae(d9, ["m"])  # 43,689.7: 3 - 5 wraps around to 65,534 in uint16. The library inherits the bug.

# %%
d9b = pd.DataFrame({"unique_id": "a", "y": np.array([300, 250], dtype="int16"), "m": np.array([0, 0], dtype="int16")})
print("true MSE:", np.mean(d9b.y.astype(float) ** 2))  # 76,250
L.mse(d9b, ["m"])  # 10,714: 300² overflows int16 silently. Cast y and forecasts to float64 before scoring.

# %% [markdown]
# ## 10. Shapes, axes and sign

# %%
y_col = np.array([[1.0], [2.0], [3.0]])  # (3, 1), e.g. from df[["y"]].to_numpy()
f_row = np.array([1.0, 2.0, 3.0])        # (3,),  a perfect forecast
print("MAE of a perfect forecast:", np.mean(np.abs(y_col - f_row)))  # 0.89: broadcast to a 3×3 matrix

Y = np.array([[1.0, 1, 1], [100, 100, 100]])  # 2 series × 3 horizon steps
F = Y + np.array([[1.0, 2, 3], [1, 2, 3]])
print("axis=0 (per horizon step):", np.abs(Y - F).mean(axis=0))  # not per series
print("axis=1 (per series)      :", np.abs(Y - F).mean(axis=1))

# %%
d10 = pd.DataFrame({"unique_id": "a", "y": [10.0, 10.0], "m": [12.0, 12.0]})
print("hand bias, mean(y - f):", (d10.y - d10.m).mean())  # -2: reads as "under-forecasting"
L.bias(d10, ["m"])  # +2: utilsforecast defines bias as forecast - actual, i.e. over-forecasting

# %% [markdown]
# Long format (`unique_id`, `ds`, `y`, one column per model) plus a library with one documented sign convention
# removes this whole class of mistake.

# %% [markdown]
# ## Checklist before trusting a score
#
# 1. **Use a tested package** (`utilsforecast.losses`, `utilsforecast.evaluation.evaluate`, or sktime) and read
#    its definition of each metric: what it does with NaN, zeros and 0/0.
# 2. **Rows:** after the join, `len(scored) == len(expected)` per series; no duplicated `(unique_id, ds)`.
# 3. **Missing values:** count them per series and per model; compare models on the same rows.
# 4. **dtypes:** `y` and every forecast column are float64.
# 5. **Scale-free metrics:** fix the seasonality and the training window once, and look for `inf`.
# 6. **Aggregation:** say whether it is the mean over series, the median, or pooled, and keep it the same.
# 7. **Validate on a case you can do by hand** (like the ones above) whenever you write or wrap a metric.
#
# References: `utilsforecast.losses` source and docs (version 0.2.17, Nixtla); Hyndman & Koehler (2006), *Another
# look at measures of forecast accuracy*, IJF 22(4) (MASE, and why MAPE fails with zeros); Makridakis et al.
# (2020), *The M4 Competition*, IJF 36(1) (the 0–200 sMAPE).
