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
# <!-- DRAFT: Graeme to edit -->
# # Day 2 · Demo: prediction intervals on the 2,000-item sample (10 min)
#
# A point forecast says "about 12 units next week". An 80% interval says "between 7 and 18,
# and expect to be outside that range one week in five". This notebook makes such intervals
# three ways for the labs' sample of 2,000 items, and checks whether they keep the promise.
#
# | Interval | Where the width comes from |
# |---|---|
# | `Model` | the model's own formula for its error |
# | `ByHand` | conformal: the errors the model made on 14 weeks it had not seen |
# | `Library` | conformal again, in one line of `statsforecast` |
#
# Only `pandas` and `statsforecast` are used. Nothing is trained on a GPU, and the notebook
# runs in under a minute on a laptop.
#
# Goals
#
# 1. Read a model's own 80% interval and measure how often it holds.
# 2. Build a conformal interval by hand from past errors.
# 3. Compare the three intervals on coverage and width.
#
# **In the chain:** stands alone. Reads `data/` and `results/eval_ids.csv`, writes nothing.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS
from statsforecast.utils import ConformalIntervals

DATA = "../../data/"
SAMPLE = "../../results/eval_ids.csv"
H = 14                    # weeks to forecast: the labs' test window
LEVEL = 80                # the interval should hold 80% of the time

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Intuition: expect to be as wrong as you were before
#
# A model can work out its own interval from its assumptions about the data. If the
# assumptions are wrong, so is the interval. **Conformal prediction** assumes much less. It
# looks at how far the model missed on weeks it had not trained on, and puts that much either
# side of every new forecast.
#
# Two numbers judge an interval:
#
# * **coverage**: the share of weeks whose sales fall inside it. An 80% interval should
#   cover 80%;
# * **width**: among intervals that cover 80%, the narrowest is the most useful.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 1. The data
#
# Weekly sales of the sampled items, cut into three parts by time. The model never sees the
# test weeks. The calibration weeks are where the conformal intervals learn the model's
# errors.

# %%
sales = pd.read_parquet(DATA + "sales_weekly.parquet",
                        columns=["unique_id", "week_start", "sales_units"])
sales = sales.rename(columns={"week_start": "ds", "sales_units": "y"})
sales["ds"] = pd.to_datetime(sales["ds"])

sample = pd.read_csv(SAMPLE)["unique_id"]
sales = sales[sales["unique_id"].isin(sample)]

weeks = sorted(sales["ds"].unique())
calibration_start = weeks[-2 * H]
test_start = weeks[-H]

early = sales[sales["ds"] < calibration_start]
calibration = sales[(sales["ds"] >= calibration_start) & (sales["ds"] < test_start)]
train = sales[sales["ds"] < test_start]
test = sales[sales["ds"] >= test_start]

print(sales["unique_id"].nunique(), "items")
print("calibration:", calibration["ds"].nunique(), "weeks from", calibration_start.date())
print("test:       ", test["ds"].nunique(), "weeks from", test_start.date())

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 2. The model's own interval
#
# Ask `statsforecast` for a `level` and every model returns two more columns: the low and the
# high end of the interval. The model is exponential smoothing (`AutoETS`).

# %%
sf = StatsForecast(models=[AutoETS(season_length=1)], freq="W-WED")
forecast = sf.forecast(df=train, h=H, level=[LEVEL])

forecast = forecast.rename(columns={
    "AutoETS": "forecast",
    f"AutoETS-lo-{LEVEL}": "Model-lo",
    f"AutoETS-hi-{LEVEL}": "Model-hi",
})
forecast.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 3. Does it keep the promise?
#
# Put the actual sales next to the forecasts and count the weeks that fall inside. We score
# the other two intervals with the same function later.


# %%
def coverage_and_width(scored, name):
    """Share of item-weeks inside the interval `name`, and its median width in units."""
    low = scored[name + "-lo"]
    high = scored[name + "-hi"]
    inside = (scored["y"] >= low) & (scored["y"] <= high)
    return {"coverage": inside.mean(), "median width": (high - low).median()}


scored = forecast.merge(test, on=["unique_id", "ds"])
pd.Series(coverage_and_width(scored, "Model")).round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# The model's own interval covers 81.6% of the item-weeks, close to the 80% it promises. Its
# median width is about 1,140 units.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 4. A conformal interval by hand
#
# Three steps.
#
# 1. Forecast the 14 calibration weeks from the weeks before them, and measure each miss.
# 2. For each item, find the size of miss that 80% of its 14 misses stay under. That is the
#    item's **margin**.
# 3. Put the margin either side of the test forecast.

# %%
# 1. the misses on the calibration weeks
past_forecast = sf.forecast(df=early, h=H)
misses = past_forecast.merge(calibration, on=["unique_id", "ds"])
misses["miss"] = (misses["y"] - misses["AutoETS"]).abs()

# 2. one margin per item
margin = misses.groupby("unique_id")["miss"].quantile(LEVEL / 100).rename("margin")
margin.describe().round(1).to_frame().T

# %%
# 3. the test forecast, plus and minus the margin
forecast = forecast.merge(margin, on="unique_id")
forecast["ByHand-lo"] = forecast["forecast"] - forecast["margin"]
forecast["ByHand-hi"] = forecast["forecast"] + forecast["margin"]
forecast[["unique_id", "ds", "forecast", "margin", "ByHand-lo", "ByHand-hi"]].head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 5. The same idea in one line
#
# `statsforecast` does this for any model: pass `prediction_intervals=ConformalIntervals(...)`.
# It collects the misses from `n_windows` past windows of `h` weeks, and keeps a separate
# margin for each week ahead (ours used one margin for all 14).

# %%
conformal_ets = AutoETS(
    season_length=1,
    prediction_intervals=ConformalIntervals(h=H, n_windows=2),
    alias="Library",
)
sf_conformal = StatsForecast(models=[conformal_ets], freq="W-WED")
library = sf_conformal.forecast(df=train, h=H, level=[LEVEL])

library = library.rename(columns={
    f"Library-lo-{LEVEL}": "Library-lo",
    f"Library-hi-{LEVEL}": "Library-hi",
})
forecast = forecast.merge(library[["unique_id", "ds", "Library-lo", "Library-hi"]],
                          on=["unique_id", "ds"])

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 6. Compare the three
#
# Sales cannot be negative, so every low end is cut off at zero first.

# %%
names = ["Model", "ByHand", "Library"]
for name in names:
    forecast[name + "-lo"] = forecast[name + "-lo"].clip(lower=0)

scored = forecast.merge(test, on=["unique_id", "ds"])

table = {}
for name in names:
    table[name] = coverage_and_width(scored, name)

pd.DataFrame(table).T.round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# Coverage for each week ahead: week 1 is the first test week, week 14 the last.

# %%
scored["week ahead"] = scored.groupby("unique_id").cumcount() + 1

by_week = pd.DataFrame()
for name in names:
    inside = (scored["y"] >= scored[name + "-lo"]) & (scored["y"] <= scored[name + "-hi"])
    by_week[name] = inside.groupby(scored["week ahead"]).mean()

ax = by_week.plot(marker="o", figsize=(9, 4))
ax.axhline(LEVEL / 100, color="black", linestyle="--", label="promised")
ax.set_ylabel("coverage")
ax.set_title(f"Coverage of the {LEVEL}% interval, by week ahead")
ax.legend();

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# * **The model's own interval is the only one that keeps the promise here**: 81.6%, and at
#   or near 80% in every week ahead. It widens as it looks further ahead.
# * **`ByHand` covers 73%.** It is narrower (median 840 units against 1,070) and too narrow.
#   Each margin comes from only 14 misses, and one margin serves all 14 weeks: coverage falls
#   from 78% in week 1 to 68% in week 14.
# * **`Library` covers 63%.** With `n_windows=2` each item has two misses for each week ahead,
#   too few to find an 80% margin.
# * Conformal intervals are only as good as the number of misses behind them. With two years
#   of weekly data and one item at a time, that number is small.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 7. One item
#
# The three intervals for one item with typical sales: the item at the middle of the sample
# by average weekly units.

# %%
average_sales = train.groupby("unique_id")["y"].mean().sort_values()
example = average_sales.index[len(average_sales) // 2]

history = sales[sales["unique_id"] == example].set_index("ds")["y"].tail(40)
one = forecast[forecast["unique_id"] == example].set_index("ds")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for ax, name in zip(axes, names):
    history.plot(ax=ax, color="black")
    one["forecast"].plot(ax=ax, color="tab:blue")
    ax.fill_between(one.index, one[name + "-lo"], one[name + "-hi"], alpha=0.3)
    ax.set_title(name)
    ax.set_xlabel("")
axes[0].set_ylabel("units a week")
fig.suptitle(f"Item {example}: forecast and {LEVEL}% interval")
fig.tight_layout()

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# * `Model` is a band that widens slowly, and `ByHand` a band of constant width: one margin for
#   every week.
# * `Library` jumps from week to week. Each week's margin comes from two past misses, so it
#   follows their noise.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Discussion
#
# * Each item's margin comes from only 14 misses. What could you pool to get more: items of the
#   same class, or the same week ahead across items? (Lab 09 does both.)
# * The calibration weeks cost the conformal intervals nothing here, because the model is
#   refitted on all the training weeks afterwards. When would holding weeks back hurt?
#
# **Try it:** set `LEVEL = 95` at the top and run again. Which interval comes closest to 95%?
