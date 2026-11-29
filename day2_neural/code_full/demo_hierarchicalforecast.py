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
# # Day 2 · Demo: how `hierarchicalforecast` works, on the 2,000-item sample (15 min)
#
# A walk through the package from a plain sales table to scored, reconciled forecasts. The data
# is the labs' fixed sample of 2,000 items, placed in the full tree
# total > department > class > subclass > item, with the labs' 14-week test window.
#
# The package does three jobs, and the notebook has one section for each:
#
# | Job | Function | Section |
# |---|---|---|
# | add the items up to every level | `aggregate` | 2 |
# | make the forecasts of all levels agree | `HierarchicalReconciliation.reconcile` | 5 |
# | score each level | `evaluate` | 7 |
#
# The forecasts themselves come from `statsforecast` (section 3). Nothing is trained on a GPU,
# and the notebook runs in under a minute on a laptop.
#
# Goals
#
# 1. Build the hierarchy from a plain table and read the three objects `aggregate` returns.
# 2. Reconcile one set of base forecasts with three methods in one call.
# 3. Check that the results add up, and score each method at each level.
#
# **In the chain:** stands alone. Reads `data/` and `results/eval_ids.csv`, writes nothing.

# %%
from functools import partial

import pandas as pd
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.evaluation import evaluate
from hierarchicalforecast.methods import BottomUp, MinTrace, TopDown
from hierarchicalforecast.utils import aggregate
from statsforecast import StatsForecast
from statsforecast.models import AutoETS
from utilsforecast.losses import rmsse

DATA = "../../data/"
SAMPLE = "../../results/eval_ids.csv"
H = 14                    # weeks to forecast: the labs' test window

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Intuition: forecast every node, then make them agree
#
# The total, each department, each class, each subclass and each item gets its own forecast,
# made without looking at the others. These **base forecasts** do not add up. Reconciliation
# replaces them with forecasts that do, and each method differs in whom it believes.
#
# | Method | Whom it believes |
# |---|---|
# | `BottomUp` | the items: every level above is their sum |
# | `TopDown` | the total: it is split down the tree |
# | `MinTrace` | every node a little, more where its past errors were small |

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 1. The data
#
# Three files: the weekly sales, the list of sampled items, and the names of each item's
# subclass, class and department. Items without a full history or without a subclass are left
# out, so every series has the same weeks.

# %%
sales = pd.read_parquet(DATA + "sales_weekly.parquet",
                        columns=["unique_id", "week_start", "sales_units"])
sales = sales.rename(columns={"unique_id": "item", "week_start": "ds", "sales_units": "y"})
sales["ds"] = pd.to_datetime(sales["ds"])

sample = pd.read_csv(SAMPLE)["unique_id"]
sales = sales[sales["item"].isin(sample)]

n_weeks = sales["ds"].nunique()
weeks_per_item = sales.groupby("item")["ds"].transform("size")
sales = sales[weeks_per_item == n_weeks]
print(sales["item"].nunique(), "items with all", n_weeks, "weeks")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# Now one column per level. `aggregate` joins the levels with `/` to name a node, so a `/`
# inside a name is replaced.

# %%
items = pd.read_csv(DATA + "items.csv", usecols=["item_id", "subclass_id"])
names = pd.read_csv(DATA + "hierarchy.csv")

sales["item_id"] = sales["item"].str.split("_").str[0].astype(int)
sales = sales.merge(items, on="item_id").merge(names, on="subclass_id")

sales["total"] = "Total"
for level in ["department", "class", "subclass"]:
    sales[level] = sales[level + "_name"].str.replace("/", "-")

sales = sales[["total", "department", "class", "subclass", "item", "ds", "y"]].dropna()
print(sales["item"].nunique(), "items placed in the tree")
sales.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 2. `aggregate`: build the hierarchy
#
# We name each level by the columns that lead to it. `aggregate` adds the items up to every
# level and returns three objects, which every later step needs.

# %%
levels = [
    ["total"],
    ["total", "department"],
    ["total", "department", "class"],
    ["total", "department", "class", "subclass"],
    ["total", "department", "class", "subclass", "item"],
]
Y_df, S_df, tags = aggregate(sales, levels)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **`Y_df`**: one series per node, in the usual long form (`unique_id`, `ds`, `y`). A node is
# named by its path from the top.

# %%
print(Y_df["unique_id"].nunique(), "series")
Y_df.groupby("unique_id").head(1).iloc[[0, 1, 200, 1000, 2000]]

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **`tags`**: the node names at each level.

# %%
for level, nodes in tags.items():
    print(f"{len(nodes):>5} nodes at {level}")

TOTAL = "total"
ITEM = "total/department/class/subclass/item"
level_names = {level: level.split("/")[-1] for level in tags}

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **`S_df`**: the summing table. One row per node, one column per item, and a 1 where the item
# belongs to the node. The row sums count the items under each node.

# %%
print(S_df.shape[0], "rows (nodes),", S_df.shape[1] - 1, "item columns")
items_under = S_df.set_index("unique_id").sum(axis=1).astype(int)
items_under.iloc[[0, 1, 200, 1000, 2000]].to_frame("items under the node")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 3. Base forecasts
#
# The last 14 weeks are the test window. Every node gets an exponential smoothing forecast
# (`AutoETS`) from the weeks before it.
#
# `fitted=True` also keeps the model's one-step forecasts over the training weeks. `MinTrace`
# needs them to learn how wrong each node usually is.

# %%
test_start = sorted(Y_df["ds"].unique())[-H]
train = Y_df[Y_df["ds"] < test_start]
test = Y_df[Y_df["ds"] >= test_start]
print("train:", train["ds"].nunique(), "weeks | test:", test["ds"].nunique(), "weeks")

sf = StatsForecast(models=[AutoETS(season_length=1)], freq="W-WED")
base = sf.forecast(df=train, h=H, fitted=True)
fitted = sf.forecast_fitted_values()

base = base.rename(columns={"AutoETS": "Base"})
fitted = fitted.rename(columns={"AutoETS": "Base"})
base.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 4. Do they add up?
#
# Sum the item forecasts in each week and put the forecast of the total next to them. We use
# the same check again after reconciling.


# %%
def total_and_item_sum(forecasts, column):
    """The total's forecast next to the sum of the item forecasts, one row per week."""
    of_total = forecasts[forecasts["unique_id"].isin(tags[TOTAL])]
    of_items = forecasts[forecasts["unique_id"].isin(tags[ITEM])]
    check = pd.DataFrame({
        "total forecast": of_total.set_index("ds")[column],
        "sum of items": of_items.groupby("ds")[column].sum(),
    })
    check["gap"] = check["sum of items"] - check["total forecast"]
    return check


total_and_item_sum(base, "Base").round(0).head(4)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# The items add up to about 280,000 units more than the forecast of the total in the first
# week, about 3%. The forecasts are **incoherent**: the same total has two values.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 5. `reconcile`: make them agree
#
# Choose the methods, then make one call. It takes:
#
# * `Y_hat_df`: the base forecasts;
# * `Y_df`: the fitted values over the training weeks, with the actual `y` (only `MinTrace`
#   uses them here);
# * `S_df` and `tags`: the hierarchy from section 2.
#
# It returns the base forecasts with one new column per method.

# %%
reconcilers = [
    BottomUp(),
    TopDown(method="forecast_proportions"),
    MinTrace(method="mint_shrink"),
]
hrec = HierarchicalReconciliation(reconcilers=reconcilers)
reconciled = hrec.reconcile(Y_hat_df=base, Y_df=fitted, S_df=S_df, tags=tags)
list(reconciled.columns)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# A column is named `<model>/<method>_<settings>`. Shorter names read better in the tables.

# %%
methods = ["Base", "BottomUp", "TopDown", "MinTrace"]
reconciled.columns = ["unique_id", "ds"] + methods
reconciled.head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 6. Check that they add up now
#
# The check of section 4 for every column: the largest gap, over the 14 weeks, between the sum
# of the items and the total.

# %%
largest_gap = {}
for method in methods:
    check = total_and_item_sum(reconciled, method)
    largest_gap[method] = check["gap"].abs().max()

pd.Series(largest_gap).round(3).to_frame("largest gap (units)")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# The base forecasts are up to about 379,000 units apart. Under all three methods the gap is
# zero.
#
# Run this check on every method you add. The package's `MiddleOut` fails it on this tree in
# the version used here (1.5.3): the levels above its middle level do not add up.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 7. `evaluate`: score each level
#
# The package's `evaluate` scores every node and averages the scores within each level. It
# takes the forecasts with the actuals, a list of metrics, the `tags`, and the training
# series for metrics that need a scale.
#
# The metric is RMSSE, as in the labs: the root mean squared error of a node, divided by the
# error of repeating the same week of last year over the training weeks. Lower is better.

# %%
with_actuals = reconciled.merge(test, on=["unique_id", "ds"])
metric = partial(rmsse, seasonality=52)


def score_levels(agg_fn):
    """RMSSE of each method at each level, combined over the level's nodes by `agg_fn`."""
    scores = evaluate(with_actuals, metrics=[metric], tags=tags, train_df=train, agg_fn=agg_fn)
    scores["level"] = scores["level"].replace(level_names)
    return scores.set_index("level")[methods].round(3)


score_levels("median")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The same table with the mean over each level's nodes, which a few badly forecast nodes can
# move a long way.

# %%
score_levels("mean")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# * **`BottomUp` leaves the items as they were** (median 0.711) and replaces everything above.
#   The subclasses gain (0.724 to 0.704) and the total loses (0.94 to 1.21): the sum of the
#   item forecasts is too high.
# * **`TopDown` keeps the total** (0.94) and pays for it at the item level, where the median
#   goes from 0.711 to 0.734 and the mean from 1.25 to 1.39. The split of a good total is not a
#   good item forecast.
# * **`MinTrace` is close to `BottomUp`**: best or level with the best from class down, and
#   1.18 at the total. With `mint_shrink` it trusts the many item forecasts more than the one
#   total.
# * No method is best at every level. Reconciliation makes the forecasts agree; which level
#   gets better depends on which base forecasts were good.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 8. The total under each method

# %%
total_actual = Y_df[Y_df["unique_id"].isin(tags[TOTAL])].set_index("ds")["y"]
total_forecasts = reconciled[reconciled["unique_id"].isin(tags[TOTAL])].set_index("ds")[methods]

ax = total_actual.tail(40).plot(color="black", label="actual", figsize=(9, 4))
total_forecasts.plot(ax=ax, style=["--", "-", "-", "-"])
ax.set_xlabel("")
ax.set_ylabel("total (units a week)")
ax.set_title("The total of the sample: base forecast and three reconciled forecasts")
ax.legend();

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# * **`TopDown` lies on top of `Base`**: it keeps the forecast of the total, a flat line at
#   about 8.4 million units a week.
# * **`BottomUp` and `MinTrace` sit about 0.3 million higher**, where the item forecasts add
#   up to. Sales in the test window were mostly below both lines, so the lower one scores
#   better.
# * Every line is nearly flat. Reconciliation moves the level of a forecast; it does not add
#   the weekly ups and downs that the base model missed.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Discussion
#
# * `TopDown` uses only the shares of the item forecasts, not their level. When would you
#   still prefer it to `BottomUp`?
# * The sample holds 2,000 of about 17,000 items, so the "total" here is the total of a sample.
#   What changes when every item is in the tree (lab 08)?
#
# **Try it:** add `MinTrace(method="ols")` and `MinTrace(method="wls_struct")` to
# `reconcilers` (and two names to `methods`, in the same order). They need no fitted values.
# How do they score at the item level, and why might that be?
