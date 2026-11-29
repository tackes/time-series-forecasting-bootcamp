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
# # Day 2 · Demo: reconciling next week's forecast with `hierarchicalforecast` (10 min)
#
# A shop sells 25 tomato items in 3 subclasses. Every week we forecast **next week only**
# (horizon 1) for every item, every subclass and the class total. The numbers do not add up,
# and `hierarchicalforecast` makes them add up.
#
# Only three libraries are used: `pandas`, `statsforecast` and `hierarchicalforecast`. Nothing
# is trained on a GPU, and the notebook runs in a few seconds on a laptop.
#
# Goals
#
# 1. Build the hierarchy class > subclass > item from a plain table.
# 2. See that separate next-week forecasts do not add up.
# 3. Reconcile them with BottomUp, TopDown and MinTrace, and score each level.
#
# **In the chain:** stands alone. Reads `demo_data/tomatoes.csv`, writes nothing.

# %%
import pandas as pd
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import BottomUp, MinTrace, TopDown
from hierarchicalforecast.utils import aggregate
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, Naive

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Intuition: one total, two answers
#
# Add up the 25 item forecasts and you get one number for the class. Forecast the class
# directly and you get another. A reconciliation method decides whom to believe.
#
# * **BottomUp** believes the items and adds them up.
# * **TopDown** believes the class total and splits it between the items.
# * **MinTrace** believes each a little: more where past errors were small.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 1. The data
#
# One row per item and week: where the item sits (`class`, `subclass`), the week (`ds`,
# weeks ending on a Wednesday) and the units sold (`y`).

# %%
sales = pd.read_csv("demo_data/tomatoes.csv", parse_dates=["ds"])
print(sales["item"].nunique(), "items")
print(sales["subclass"].nunique(), "subclasses")
print(sales["ds"].nunique(), "weeks")
sales.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 2. Build the hierarchy
#
# `aggregate` adds the items up to every level we name. It returns three things:
#
# * `Y_df`: one series per node (1 class + 3 subclasses + 25 items = 29), in long form;
# * `S_df`: the summing table, which says which items belong to which node;
# * `tags`: the node names at each level.

# %%
levels = [
    ["class"],
    ["class", "subclass"],
    ["class", "subclass", "item"],
]
Y_df, S_df, tags = aggregate(sales, levels)

class_nodes = tags["class"]
subclass_nodes = tags["class/subclass"]
item_nodes = tags["class/subclass/item"]
print(len(class_nodes), "class,", len(subclass_nodes), "subclasses,", len(item_nodes), "items")
print("an item node:", item_nodes[0])

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The last 14 weeks are held out as the test window. The task is to forecast one week ahead,
# so each test week is forecast from all the weeks before it: 14 forecasts of horizon 1.

# %%
H = 1
N_TEST = 14
test_weeks = sorted(Y_df["ds"].unique())[-N_TEST:]
train = Y_df[Y_df["ds"] < test_weeks[0]]
test = Y_df[Y_df["ds"] >= test_weeks[0]]
print("train:", train["ds"].nunique(), "weeks | test:", test["ds"].nunique(), "weeks")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 3. Base forecasts
#
# Every node gets its own forecast, made without looking at the others.
#
# * The items use the simplest model there is: next week equals last week (`Naive`).
# * The class and the subclasses use exponential smoothing (`AutoETS`).
#
# Both models are run on all 29 nodes, and we keep one column, `Base`: `Naive` on the item
# rows and `AutoETS` on the rows above.
#
# `fitted=True` also keeps each model's forecasts over the history. MinTrace needs them to
# learn how wrong each node usually is.


# %%
def base_forecasts(history):
    """Forecast the week after `history` for every node: the forecast and the fitted values."""
    sf = StatsForecast(models=[Naive(), AutoETS(season_length=1)], freq="W-WED")
    forecasts = sf.forecast(df=history, h=H, fitted=True)
    fitted = sf.forecast_fitted_values()

    is_item = forecasts["unique_id"].isin(item_nodes)
    forecasts["Base"] = forecasts["Naive"].where(is_item, forecasts["AutoETS"])

    is_item = fitted["unique_id"].isin(item_nodes)
    fitted["Base"] = fitted["Naive"].where(is_item, fitted["AutoETS"])

    return forecasts[["unique_id", "ds", "Base"]], fitted[["unique_id", "ds", "y", "Base"]]


# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# Start with the first test week, forecast from the training weeks.

# %%
base, fitted = base_forecasts(train)
base.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# Do they add up? Sum the 25 item forecasts and put the class forecast next to them.

# %%
class_forecast = base[base["unique_id"].isin(class_nodes)].set_index("ds")["Base"]
sum_of_items = base[base["unique_id"].isin(item_nodes)].groupby("ds")["Base"].sum()

check = pd.DataFrame({"class forecast": class_forecast, "sum of items": sum_of_items})
check["gap"] = check["sum of items"] - check["class forecast"]
check.round(1)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# The items add up to about 7,400 units less than the class forecast, about 3%. The forecasts
# are **incoherent**: the same total has two values.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 4. Reconcile
#
# One call. It takes the base forecasts, the fitted values over the history, the summing table
# and the tags, and returns one new column per method.

# %%
reconcilers = [
    BottomUp(),
    TopDown(method="forecast_proportions"),
    MinTrace(method="mint_shrink"),
]
hrec = HierarchicalReconciliation(reconcilers=reconcilers)
names = {
    "Base/BottomUp": "BottomUp",
    "Base/TopDown_method-forecast_proportions": "TopDown",
    "Base/MinTrace_method-mint_shrink": "MinTrace",
}
methods = ["Base", "BottomUp", "TopDown", "MinTrace"]

first_week = hrec.reconcile(Y_hat_df=base, Y_df=fitted, S_df=S_df, tags=tags)
first_week = first_week.rename(columns=names)
first_week.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# Now the same two steps for each of the 14 test weeks: forecast the week from everything
# before it, then reconcile.

# %%
weekly = []
for week in test_weeks:
    history = Y_df[Y_df["ds"] < week]
    base, fitted = base_forecasts(history)
    weekly.append(hrec.reconcile(Y_hat_df=base, Y_df=fitted, S_df=S_df, tags=tags))

reconciled = pd.concat(weekly, ignore_index=True).rename(columns=names)
print(reconciled["ds"].nunique(), "weeks,", reconciled["unique_id"].nunique(), "nodes")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The same check for every column: the largest gap, over the 14 weeks, between the sum of the
# items and the class forecast.

# %%
class_rows = reconciled[reconciled["unique_id"].isin(class_nodes)].set_index("ds")
item_sums = reconciled[reconciled["unique_id"].isin(item_nodes)].groupby("ds")[methods].sum()

gaps = (item_sums - class_rows[methods]).abs().max()
gaps.round(3).to_frame("largest gap (units)")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# The base forecasts are up to about 23,800 units apart. Under all three methods the gap is
# zero: the items now add up to the class, every week.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 5. Score each level
#
# RMSSE on the 14 one-week-ahead forecasts. It is the root mean squared error of a node,
# divided by the error of repeating the same week of last year over the training weeks (as in
# the labs). 1.0 means as good as that; lower is better. We average it over the nodes of each
# level.

# %%
scored = reconciled.merge(test, on=["unique_id", "ds"])

rmse = pd.DataFrame()
for method in methods:
    squared_error = (scored[method] - scored["y"]) ** 2
    rmse[method] = squared_error.groupby(scored["unique_id"]).mean() ** 0.5

seasonal_diff = train.groupby("unique_id")["y"].diff(52)
scale = (seasonal_diff ** 2).groupby(train["unique_id"]).mean() ** 0.5

rmsse = rmse.div(scale, axis=0)
rmsse.loc[class_nodes, "level"] = "class"
rmsse.loc[subclass_nodes, "level"] = "subclass"
rmsse.loc[item_nodes, "level"] = "item"

by_level = rmsse.groupby("level")[methods].mean().loc[["class", "subclass", "item"]]
by_level.round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 6. The class total under each method
#
# Each point on a coloured line is a forecast made one week earlier.

# %%
actual = Y_df[Y_df["unique_id"].isin(class_nodes)].set_index("ds")["y"]

ax = actual.tail(40).plot(color="black", label="actual", figsize=(9, 4))
class_rows[methods].plot(ax=ax, style=["--", "-", "-", "-"])
ax.set_xlabel("")
ax.set_ylabel("class total (units a week)")
ax.set_title("Tomatoes: next-week forecast of the class total under each method")
ax.legend();

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# * **The methods differ little one week ahead.** Every line follows the actual sales one week
#   late, because both models lean on the latest week.
# * **BottomUp gives the class the sum of the item forecasts.** That helps the class a little
#   (2.16 to 2.12) and hurts the subclasses (1.74 to 1.86). The items do not change.
# * **TopDown keeps the class forecast** (its line lies on top of `Base`) and splits it between
#   the items. The item score improves from 1.014 to 1.005.
# * **MinTrace sits between the two** at the class and subclass levels, and is the best at the
#   item level (0.997).
# * The class score is above 2 mostly because of the last week, when sales doubled and no
#   method saw it coming. Reconciliation makes forecasts agree; it does not repair weak ones.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Discussion
#
# * Which number would you send to the warehouse, and which to the finance team? Do they have
#   to be the same forecast?
# * TopDown trusts the class forecast, BottomUp trusts the items. Which would you trust for a
#   class with many new or slow-selling items?
#
# **Try it:** use `Naive` at every level (set `Base` to the `Naive` column for all rows) and
# check the gap in section 3 again. Why is it zero before any reconciliation?
