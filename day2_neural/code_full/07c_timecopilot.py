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
# # Day 2 · 07c (full data) — Lab: three foundation models through TimeCopilot (20 min)
#
# Three open-weight foundation models can forecast this shop with no training: **Chronos-2**
# (Amazon, 120M parameters), **Timestral** (Mistral AI, 209M) and **t0-gamma** (The
# Forecasting Company, 256M). Each ships its own package with its own way of passing a
# history and a price plan. **TimeCopilot** puts all three behind one call:
# `model.forecast(df, h, X_df=...)`.
#
# Public benchmarks are not this shop. So we run all three models the same way, on the same
# 2,000 evaluation series and windows, with four covariate setups, and ask four questions:
# which is most accurate, is the gap real, where do they fail, and do they respond to a
# planned discount?
#
# Goals
#
# 1. Run Chronos-2, Timestral and t0-gamma through TimeCopilot with four covariate setups, on
#    validation and test.
# 2. Score the test window once, and test whether the gaps are larger than chance.
# 3. Look at the hard weeks: events, promotions and sales above anything in the history.
# 4. Probe each model's price response with the phase 7b probes.
#
# **In the chain:** reads the selected config (`gd.selected_config()`) and the selected GFM's
# probes (`gp.selected_gfm_probes`), writes `07c_timecopilot`.
#
# **Environment:** TimeCopilot needs a newer torch than the other notebooks, so it has its own
# dependency group in `pyproject.toml`. Switch the `.venv` to it with
# `uv sync --project day2_neural/code_full --no-default-groups --group timecopilot`, and back
# with `uv sync --project day2_neural/code_full` before running any other notebook.

# %%
import pandas as pd
import torch
from foundationforecast.core.utils import TimeSeriesDataset
from scipy import stats
from timecopilot import TimeCopilotForecaster
from timecopilot.models.foundation.chronos import Chronos
from timecopilot.models.foundation.t0 import T0
from timecopilot.models.foundation.timestral import Timestral

import gd_helpers as gd
import gd_plots as gplt
import gd_price as gp

bc = gd.bc
gd.status()
gplt.use_style()

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Intuition: three travelling consultants, one booking form
#
# All three models have seen many series from many industries, and none of them this shop.
# Each reads one series' history, and the plan for its price and promotions, and forecasts the
# next 14 weeks. They differ in how they were trained and on what. Public leaderboards rank
# them on other people's data; the only way to know which reads *this* shop best is to ask
# them all the same questions. TimeCopilot is the booking form: one long table in (`unique_id`,
# `ds`, `y` and the covariates), one long table out, whichever consultant answers.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 1. The models
#
# * Each model runs with the developers' recommended settings: symmetric averaging (each
#   forecast averaged with the mirrored forecast of the negated series) and clipping at 0 for
#   a series that never went negative, for Timestral and t0-gamma; for t0-gamma also integer
#   snapping, and the weeks before a series starts read as padding.
# * TimeCopilot reads each history as 16-bit floats for Timestral and t0-gamma, which keeps
#   about three digits (979 units become 980). `Float32History` keeps the exact sales.
# * Zero-shot forecasts have no seed: the same input always gives the same forecast.
# * A smoke run forecasts 20 series on the CPU, with the smallest checkpoint of each family.
#
# Section 3 walks through the calls on six series before anything large runs.

# %%
GPU = torch.cuda.is_available()
FM_N_SERIES = 20 if gd.SMOKE else None        # None: every eval series
BATCH = 256                                   # series per forward pass
REPOS = {"Chronos2": gd.CHRONOS_REPO,
         "Timestral": "mistralai/Timestral-5M" if gd.SMOKE else "mistralai/Timestral-209M",
         "T0gamma": ("theforecastingcompany/t0-alpha" if gd.SMOKE
                     else "theforecastingcompany/t0-gamma")}


class Float32History:
    """Read each history as float32, not TimeCopilot's default bfloat16."""

    @staticmethod
    def _make_timeseries_dataset(df, batch_size, dtype=torch.float32, panel=None):
        return TimeSeriesDataset.from_df(df, batch_size=batch_size, dtype=torch.float32,
                                         panel=panel)


class TimestralExact(Float32History, Timestral):
    """Timestral on the exact sales history."""


class T0Exact(Float32History, T0):
    """t0 on the exact sales history."""


MODELS = {
    "Chronos2": Chronos(repo_id=REPOS["Chronos2"], batch_size=BATCH, alias="Chronos2"),
    "Timestral": TimestralExact(repo_id=REPOS["Timestral"], batch_size=BATCH,
                                alias="Timestral", symmetric_averaging=True,
                                clip_nonnegative=True),
    "T0gamma": T0Exact(repo_id=REPOS["T0gamma"], batch_size=BATCH, alias="T0gamma",
                       trim_leading_missing=True, symmetric_averaging=True,
                       clip_nonnegative=True, snap_integers=True),
}
BOARD_NAMES = {name: f"{name}_tc_cov" for name in MODELS}
print(f"GPU: {GPU} | models: {REPOS}")


# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 2. Data and the four covariate setups
#
# `gp.prepare` rebuilds the selected config's data for the test window and, with
# `cutoff=bc.VALID_START`, for validation. The context is each series' full training history.
#
# | Setup | Covariates |
# |---|---|
# | `none` | none: sales history only |
# | `price` | the selected config's: `promo`, `discount_depth`, `price_index` |
# | `price_events` | `price` and one dummy per retail event week |
# | `everything` | `price_events`, the rolling price ratio, the weekly price change, and two |
# | | pairs of yearly sine and cosine terms |
#
# **The main setup is `price`, fixed before any result.** Only each model's `price` run goes
# on the board; the other setups are reported here. `everything` is the kind of feature set
# built for tree models.

# %%
cfg = gd.selected_config()
noise_floor = gd.load_config("02_shortlist")["noise_floor"]
raw = gp.add_fourier(gp.add_events(gd.train_panel()), 2)
synthetic_seed = cfg.get("synthetic_seed")
panel, train, test, data = gp.prepare(cfg, panel=raw, synthetic_seed=synthetic_seed)
_, fit_part, valid, _ = gp.prepare(cfg, panel=raw, synthetic_seed=synthetic_seed,
                                   cutoff=bc.VALID_START)
info = gplt.series_table(panel)
price_cols = cfg["futr_exog"]
SETUPS = {
    "none": [],
    "price": price_cols,
    "price_events": price_cols + gp.EVENT_COLS,
    "everything": price_cols + gp.EVENT_COLS + ["price_ratio_to_rolling_mean",
                                                "price_pct_change_1w"] + gp.fourier_cols(2),
}
MAIN_SETUP = "price"
all_covs = SETUPS["everything"]

fm_ids = gd.eval_ids()
if FM_N_SERIES:
    fm_ids = fm_ids[:FM_N_SERIES]
WINDOWS = {"valid": (gd.only(bc.to_nixtla(fit_part, all_covs), fm_ids),
                     gd.only(bc.to_nixtla(valid, all_covs).drop(columns="y"), fm_ids)),
           "test": (gd.only(bc.to_nixtla(train, all_covs), fm_ids),
                    gd.only(bc.to_nixtla(test, all_covs).drop(columns="y"), fm_ids))}
print(f"{len(fm_ids):,} series | setups: {list(SETUPS)} | main: {MAIN_SETUP}")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 3. TimeCopilot on six example series, step by step
#
# Before the 2,000 series, the same calls on the six example series from 00 (two each of
# high, medium and low volume). Every TimeCopilot model has the same three parts:
#
# 1. **Build it.** `Chronos(repo_id=..., alias=...)` only stores settings. The weights load
#    at the first forecast, go to the GPU when there is one, and stay in memory for the next
#    call.
# 2. **Give it a long table.** One row per series and week: `unique_id`, `ds`, `y`. The same
#    shape as StatsForecast and NeuralForecast use.
# 3. **Call `forecast(df, h)`.** There is no `fit`: the model is already trained. The result
#    is a long table with one column named after the model's `alias`.

# %%
examples = gd.load_config("00_baselines")["examples"]
sample_ids = gplt.example_ids(examples)
sample_hist = gd.only(bc.to_nixtla(train, price_cols), sample_ids)
sample_futr = gd.only(bc.to_nixtla(test, price_cols).drop(columns="y"), sample_ids)
print(f"history: {sample_hist.shape} | the {bc.H} weeks ahead: {sample_futr.shape}")
sample_hist.tail(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **Step 1: a point forecast.** Sales history only. `freq` is the pandas name of the weekly
# grid; left out, TimeCopilot infers it from `ds`.

# %%
def demo_point() -> pd.DataFrame:
    """Chronos-2 on the example series: sales history only."""
    chronos = MODELS["Chronos2"]
    return chronos.forecast(sample_hist[["unique_id", "ds", "y"]], h=bc.H, freq=bc.FREQ)


gd.cached("07c_demo_point", demo_point).head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **Step 2: a range, not one number.** These models forecast quantiles. Ask for them in one
# of two ways (not both in one call):
#
# * `level=[80]` gives the 80% interval as `<alias>-lo-80` and `<alias>-hi-80`;
# * `quantiles=[0.1, 0.5, 0.9]` gives `<alias>-q-10`, `<alias>-q-50`, `<alias>-q-90`.
#
# The point forecast is the median. A quantile between the model's own levels is interpolated.

# %%
def demo_level() -> pd.DataFrame:
    """The 80% interval."""
    return MODELS["Chronos2"].forecast(sample_hist[["unique_id", "ds", "y"]], h=bc.H,
                                       freq=bc.FREQ, level=[80])


def demo_quantiles() -> pd.DataFrame:
    """Three quantiles."""
    return MODELS["Chronos2"].forecast(sample_hist[["unique_id", "ds", "y"]], h=bc.H,
                                       freq=bc.FREQ, quantiles=[0.1, 0.5, 0.9])


print("level=[80]:     ", list(gd.cached("07c_demo_level", demo_level).columns))
print("quantiles=[...]:", list(gd.cached("07c_demo_quantiles", demo_quantiles).columns))

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **Step 3: tell it the plan.** The price and promotion plan for the next 14 weeks is known.
# It goes in as two tables:
#
# * `df`: the history, now with the covariate columns next to `y`;
# * `X_df`: the same columns for the weeks ahead, without `y`.
#
# The rules: `X_df` holds exactly `h` rows for every series in `df`, and every column in it
# besides `unique_id` and `ds` is used (or name them with `futr_exog_list=[...]`). A
# checkpoint that cannot read covariates raises an error rather than ignoring them.

# %%
sample_futr.head(3)

# %%
def demo_models() -> pd.DataFrame:
    """Each model on the example series, without and with the price plan."""
    out = None
    for name, model in MODELS.items():
        plain = model.forecast(sample_hist[["unique_id", "ds", "y"]], h=bc.H, freq=bc.FREQ)
        planned = model.forecast(sample_hist, h=bc.H, freq=bc.FREQ, level=[80],
                                 X_df=sample_futr)
        planned = planned.rename(columns={name: f"{name}_price",
                                          f"{name}-lo-80": f"{name}_price-lo-80",
                                          f"{name}-hi-80": f"{name}_price-hi-80"})
        both_ways = plain.rename(columns={name: f"{name}_none"}).merge(
            planned, on=["unique_id", "ds"])
        out = both_ways if out is None else out.merge(both_ways, on=["unique_id", "ds"])
    return out


demo = gd.cached("07c_demo_models", demo_models)
demo["ds"] = pd.to_datetime(demo["ds"])
shown = [f"{name}_price" for name in MODELS]
gplt.plot_series_price(panel, examples, demo, models=shown,
                       title="Six example series: three models, each given the price plan")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The same three lines of code ran three different models. Did the plan help? The mean
# absolute error over the six series' 14 test weeks, without and with it (six series are an
# illustration, not evidence: sections 4 to 6 answer the question properly).

# %%
sample_actual = gd.only(bc.to_nixtla(test), sample_ids)
errors = demo.merge(sample_actual, on=["unique_id", "ds"])
demo_rows = {}
for name in MODELS:
    demo_rows[name] = {"none": (errors[f"{name}_none"] - errors["y"]).abs().mean(),
                       "price": (errors[f"{name}_price"] - errors["y"]).abs().mean()}
pd.DataFrame(demo_rows).T.round(1)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **Step 4: the settings that differ.** The call is the same for all three; the constructor
# is where each model's own options go. What we set in section 1, and why:
#
# | | `Chronos` | `Timestral` | `T0` |
# |---|---|---|---|
# | Module in `timecopilot.models.foundation` | `chronos` | `timestral` | `t0` |
# | `repo_id` here | `amazon/chronos-2` | `mistralai/Timestral-209M` | `...company/t0-gamma` |
# | Default `repo_id` | `amazon/chronos-t5-large` | the one we use | `t0-alpha` (smaller) |
# | Covariates (`X_df`) | Chronos-2 checkpoints only | yes | yes |
# | Recommended settings | none to set | on by default | off by default |
# | Default `batch_size` | 16 | 64 | 16 |
#
# * **Always pass `repo_id` to `Chronos`.** Its default is an older model that cannot read
#   covariates.
# * **Switch t0's recommended settings on yourself**: `trim_leading_missing`,
#   `symmetric_averaging`, `clip_nonnegative` and `snap_integers`. Timestral has the two it
#   shares (`symmetric_averaging`, `clip_nonnegative`) on already.
# * `alias` names the output column; give each model its own.
# * `batch_size` is the number of series per forward pass. The defaults are cautious; 256
#   fits these models on one GPU with our 93-week histories.
# * `symmetric_averaging` runs the model twice (the series and its mirror image) and averages:
#   twice the time, a steadier forecast. `clip_nonnegative` stops a forecast below zero for a
#   series that never went below zero. `snap_integers` rounds to whole units for a series of
#   whole units. `trim_leading_missing` reads the weeks before a series starts as padding.
# * A constructor also takes `prediction_intervals=` for conformal intervals in place of the
#   model's own quantiles, and every model has `cross_validation(df, h, n_windows=...)` for
#   rolling-origin tests. We use neither here: our windows are fixed by the chain.
#
# **Step 5: several models in one call.** `TimeCopilotForecaster` takes a list of models and
# returns one table with a column per model. It takes no `X_df`, so use it for runs without
# covariates and call the models one by one when there is a plan.

# %%
def demo_together() -> pd.DataFrame:
    """All three models in one call: sales history only."""
    together = TimeCopilotForecaster(models=list(MODELS.values()))
    return together.forecast(sample_hist[["unique_id", "ds", "y"]], h=bc.H, freq=bc.FREQ)


gd.cached("07c_demo_together", demo_together).head(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# **Step 6: one function for the rest of the notebook.** Everything below calls this wrapper:
# it picks the model, passes the plan when there are covariates, asks for the 80% interval,
# renames the columns and clips at zero (sales cannot be negative).

# %%
def forecast(name: str, hist: pd.DataFrame, future: pd.DataFrame | None, covariates: list[str],
             alias: str) -> pd.DataFrame:
    """``name``'s zero-shot forecast of the ``H`` weeks after ``hist``: point and 80% band.

    ``hist`` is long (``unique_id``, ``ds``, ``y`` and the covariates); ``future`` holds the
    covariates of the next ``H`` weeks. The point forecast is the median.
    """
    x_df = future[["unique_id", "ds"] + covariates] if covariates else None
    out = MODELS[name].forecast(hist[["unique_id", "ds", "y"] + covariates], h=bc.H,
                                freq=bc.FREQ, level=[80], X_df=x_df)
    out = out.rename(columns={name: alias, f"{name}-lo-80": f"{alias}-lo-80",
                              f"{name}-hi-80": f"{alias}-hi-80"})
    keep = [alias, f"{alias}-lo-80", f"{alias}-hi-80"]
    out[keep] = out[keep].clip(lower=0)
    return out[["unique_id", "ds"] + keep]

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 4. Every model, every setup, both windows
#
# 3 models × 4 setups × 2 windows = 24 forecasts, each cached with the seconds it took. A
# model's first forecast also loads its weights.

# %%
def run(name: str, setup: str, window: str):
    """One model, setup and window, timed."""
    def compute() -> pd.DataFrame:
        hist, future = WINDOWS[window]
        with bc.Timer() as t:
            out = forecast(name, hist, future, SETUPS[setup], f"{name}_{setup}")
        print(f"{window:5s} {name:9s} {setup:12s} {t.seconds:6.1f}s")
        return out.assign(seconds=t.seconds)
    return compute


fc = {"valid": None, "test": None}
seconds = {}
for window in fc:
    for name in MODELS:
        for setup in SETUPS:
            out = gd.cached(f"07c_fc_{name}_{setup}_{window}", run(name, setup, window))
            out["ds"] = pd.to_datetime(out["ds"])
            seconds[f"{name}_{setup}_{window}"] = float(out.pop("seconds").iloc[0])
            fc[window] = out if fc[window] is None else fc[window].merge(
                out, on=["unique_id", "ds"])
RUNS = [f"{name}_{setup}" for name in MODELS for setup in SETUPS]

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 5. Validation: which setup suits each model?
#
# Median RMSSE per model (rows) and setup (columns) on the validation window. The main setup
# is fixed already; this table shows whether another setup would have served a model better.

# %%
def median_table(window: str, actual, history) -> pd.DataFrame:
    """Median RMSSE, models as rows, setups as columns."""
    per = gd.per_series(gd.score(fc[window][["unique_id", "ds"] + RUNS], actual, history))
    med = per.median()
    return pd.DataFrame({setup: {name: med[f"{name}_{setup}"] for name in MODELS}
                         for setup in SETUPS})


valid_table = median_table("valid", valid, fit_part)
valid_table.round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 6. The test window
#
# The same table on test, then each model's main setup on the board, next to the GFM and
# LightGBM.

# %%
test_table = median_table("test", test, train)
test_table.round(3)

# %%
main = fc["test"][["unique_id", "ds"] + [f"{n}_{MAIN_SETUP}" for n in MODELS]]
main = main.rename(columns={f"{n}_{MAIN_SETUP}": BOARD_NAMES[n] for n in MODELS})
gd.save_forecasts(main, "07c_timecopilot")
gd.record(main, test, train, lab="07c timecopilot",
          fit_seconds={BOARD_NAMES[n]: seconds[f"{n}_{MAIN_SETUP}_test"] for n in MODELS},
          notes=f"{len(fm_ids)} series; zero-shot via TimeCopilot; covariates {price_cols}")

baselines = pd.read_parquet(gd.FORECAST_DIR / "00_baselines.parquet")
baselines["ds"] = pd.to_datetime(baselines["ds"])
both = main.merge(gd.selected_forecasts(cfg), on=["unique_id", "ds"], how="left")
both = both.merge(baselines[["unique_id", "ds", "LightGBM", "SeasonalNaive"]],
                  on=["unique_id", "ds"], how="left")
test_metrics = gd.score(both, test, train)
rmsse = gd.per_series(test_metrics)
test_summary = bc.summarise(test_metrics, both, test).sort_values("median_rmsse")
test_summary[["model", "median_rmsse", "mean_rmsse", "wape", "n_series"]].round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The board so far: this notebook and the ones before it.

# %%
gd.median_board("07c")

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# *To be written after the GPU run.* Look for:
#
# * the order of the three models on test, and whether validation gave the same order;
# * how much the price inputs move each model (`none` against `price`);
# * whether the event dummies and the tree-style columns help, hurt or do nothing.
#
# *Exact numbers vary with hardware.*

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 7. Is the gap real?
#
# Two series can disagree by chance. For each pair, the **Wilcoxon signed-rank test** asks
# whether one model's per-series RMSSE is lower than the other's more often, and by more, than
# chance would give. The **noise floor** is how much one model's median RMSSE moved between
# three training seeds in 02: a smaller gap could be the luck of a seed. A difference counts
# as **real** only when both hold: the gap is larger than the noise floor, and the p-value is
# below 0.05.

# %%
def paired(a: str, b: str) -> dict:
    """Median-RMSSE gap and Wilcoxon p-value for ``a`` against ``b`` (same series)."""
    pair = rmsse[[a, b]].dropna()
    gap = pair[a].median() - pair[b].median()
    p_value = stats.wilcoxon(pair[a], pair[b]).pvalue
    return {"model": a, "against": b, "gap (median)": gap, "p (Wilcoxon)": p_value,
            "share of series better": float((pair[a] < pair[b]).mean()),
            "real difference": bool(abs(gap) > noise_floor and p_value < 0.05)}


pairs_tested = []
for new in (BOARD_NAMES["Timestral"], BOARD_NAMES["T0gamma"]):
    pairs_tested.append(paired(new, BOARD_NAMES["Chronos2"]))
pairs_tested.append(paired(BOARD_NAMES["Timestral"], BOARD_NAMES["T0gamma"]))
for name in MODELS:
    pairs_tested.append(paired(BOARD_NAMES[name], "GFM_selected"))
wilcoxon = pd.DataFrame(pairs_tested)
wilcoxon.round(4)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# *To be written after the GPU run.* Look for which gaps pass both tests, between the three
# foundation models and against the selected GFM.
#
# *Exact numbers vary with hardware.*

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 8. The hard weeks, defined before the results
#
# A median over 14 weeks hides where a model fails. We split the test weeks into groups, all
# known before looking, and compare the **scaled error** in each: the absolute error divided
# by the series' usual 52-week seasonal-naive error in training (the same scale as RMSSE), so
# small and large series count alike.
#
# * **event weeks**: Good Friday, Anzac Day and Mother's Day (test weeks 1, 2 and 4);
# * **promo weeks**: weeks with a planned promotion;
# * **above the history**: weeks whose sales beat the series' largest training week;
# * **classes A–I** against **class J**, the low sellers.

# %%
hist_y = train.select("unique_id", "ds", "y").to_pandas()
hist_y["ds"] = pd.to_datetime(hist_y["ds"])
hist_y = hist_y.sort_values(["unique_id", "ds"])
hist_y["lag52"] = hist_y.groupby("unique_id")["y"].shift(52)
scale = (hist_y["y"] - hist_y["lag52"]).abs().groupby(hist_y["unique_id"]).mean()
train_max = hist_y.groupby("unique_id")["y"].max()

actual = bc.to_nixtla(test, ["promo"])
actual["ds"] = pd.to_datetime(actual["ds"])
cells = both.merge(actual, on=["unique_id", "ds"])
cells["scale"] = cells["unique_id"].map(scale)
cells = cells[cells["scale"] > 0]
hard_models = [BOARD_NAMES[n] for n in MODELS] + ["GFM_selected", "LightGBM"]
events = gp.event_weeks(cells["ds"])
sale_class = cells["unique_id"].map(info["sale_class"])
GROUPS = {
    "all weeks": pd.Series(True, index=cells.index),
    "event weeks": cells["ds"].isin(events),
    "promo weeks": cells["promo"] > 0,
    "above the history": cells["y"] > cells["unique_id"].map(train_max),
    "classes A-I": sale_class != "J",
    "class J": sale_class == "J",
}
scaled = cells[hard_models].sub(cells["y"], axis=0).abs().div(cells["scale"], axis=0)
hard = pd.DataFrame({group: scaled[mask].mean() for group, mask in GROUPS.items()}).T
hard.insert(0, "weeks", [int(mask.sum()) for mask in GROUPS.values()])
hard.round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The gap to Chronos-2 in each group (positive: worse than Chronos-2).

# %%
hard[hard_models].sub(hard[BOARD_NAMES["Chronos2"]], axis=0).drop(
    columns=BOARD_NAMES["Chronos2"]).round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# *To be written after the GPU run.* Look for:
#
# * which model has the lowest scaled error on promo weeks, event weeks and weeks above the
#   history, and whether it is the model with the best median;
# * classes A–I against class J: class J holds about two thirds of the weeks, and its scaled
#   errors are large because its usual error is small, so it dominates the "all weeks" row.
#
# *Exact numbers vary with hardware.*

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 9. How much history? (report only)
#
# The main setup with the last 13, 26 and 52 weeks of history, and with all of it (≈ 93).
# Public tests found Timestral gains from very long histories; ours are short. A model that
# cannot see last year's same weeks cannot see the seasonal pattern.

# %%
HISTORIES = [13, 26, 52, None]


def run_history(name: str, weeks: int | None):
    """The main setup on test, with only the last ``weeks`` of history."""
    def compute() -> pd.DataFrame:
        hist, future = WINDOWS["test"]
        if weeks:
            hist = hist.sort_values(["unique_id", "ds"]).groupby("unique_id").tail(weeks)
        alias = f"{name}_h{weeks or 'all'}"
        out = forecast(name, hist, future, SETUPS[MAIN_SETUP], alias)
        return out[["unique_id", "ds", alias]]
    return compute


history_rows = {}
for name in MODELS:
    frames = None
    for weeks in HISTORIES:
        if weeks is None:
            out = fc["test"][["unique_id", "ds", f"{name}_{MAIN_SETUP}"]].rename(
                columns={f"{name}_{MAIN_SETUP}": f"{name}_hall"})
        else:
            out = gd.cached(f"07c_hist_{name}_{weeks}", run_history(name, weeks))
            out["ds"] = pd.to_datetime(out["ds"])
        frames = out if frames is None else frames.merge(out, on=["unique_id", "ds"])
    med = gd.per_series(gd.score(frames, test, train)).median()
    history_rows[name] = {f"{w or 'all'} weeks": med[f"{name}_h{w or 'all'}"] for w in HISTORIES}
history = pd.DataFrame(history_rows).T
history.round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 10. Price response: do they read the planned price?
#
# The same probes as 05b, on the same report series: one-week and sustained price shocks with
# every price input rebuilt, and five random promotion calendars per series
# (`gp.price_probes`, `gp.promo_calendars`). Each model forecasts with the main setup.

# %%
probe_ids = gp.report_ids(train, fm_ids)
probe_hist = gd.only(bc.to_nixtla(train, price_cols), probe_ids)
probe_futr = gd.only(bc.to_nixtla(test, price_cols).drop(columns="y"), probe_ids)
probe_calendars = gp.promo_calendars(probe_futr, probe_ids)
print(f"{len(probe_ids):,} report series | {len(probe_calendars):,} calendar cuts | price "
      f"inputs rebuilt, largest gap from the data: {gp.rebuild_check(probe_hist, probe_futr)}")


def predictor(name: str):
    """``predict(futr)`` for ``name`` with the main setup, on the report series."""
    def predict(futr: pd.DataFrame) -> pd.DataFrame:
        ids = sorted(futr["unique_id"].unique())
        out = forecast(name, gd.only(probe_hist, ids), futr, price_cols, "yhat")
        return out[["unique_id", "ds", "yhat"]]
    return predict


def probes(name: str, which: str):
    """The fixed probes (``probe7b``) or the calendar probes of ``name``."""
    def compute() -> pd.DataFrame:
        predict = predictor(name)
        if which == "probe7b":
            return gp.price_probes(predict, probe_hist, probe_futr, probe_ids)
        return gp.calendar_probe(predict, probe_hist, probe_futr, probe_calendars)
    return compute


probe_tables = {}
calendar_tables = {}
for name in MODELS:
    raw_probe = gd.cached(f"07c_{name}_probe", probes(name, "probe7b"))
    raw_calendar = gd.cached(f"07c_{name}_calendar", probes(name, "calendar"))
    probe_tables[name] = gp.probe_report(raw_probe)
    calendar_tables[name] = gp.calendar_report(raw_calendar)
gfm_probe, gfm_calendar = gp.selected_gfm_probes(cfg)

headline = pd.DataFrame({
    **{BOARD_NAMES[n]: gp.headline(probe_tables[n]) for n in MODELS},
    "GFM_selected": gp.headline(gfm_probe)}).T
headline.round(3)

# %%
empirical_all = gp.empirical_elasticity(train, probe_ids).iloc[0]["elasticity"]
depths = list(gp.CAL_DEPTHS)
curves = {BOARD_NAMES[n]: calendar_tables[n].set_index("depth")["median_lift"] for n in MODELS}
curves["GFM_selected"] = gfm_calendar.set_index("depth")["median_lift"]
implied = pd.Series(gp.implied_lift(empirical_all, depths), index=depths)
gplt.plot_lift_by_depth(curves, references={f"implied by the data (e ≈ {empirical_all:.1f})":
                                            implied})

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ### Reading the result
#
# *To be written after the GPU run.* Look for:
#
# * the share of series where each model responds in the right direction, against the GFM;
# * the lift each model gives a one-week 20% cut, against the lift the data imply;
# * whether lift grows with the depth of the cut on the random calendars;
# * whether the most accurate model is also the most price-responsive one. Accuracy rewards
#   reading the usual pattern of promotions; the probes ask what a new price would do.
#
# *Exact numbers vary with hardware.*

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 11. Averages of two (report only)
#
# If two models fail on different series, the average of their forecasts can beat both. These
# are the main-setup forecasts averaged week by week.

# %%
pair_list = [(BOARD_NAMES["Timestral"], BOARD_NAMES["T0gamma"]),
             (BOARD_NAMES["Timestral"], BOARD_NAMES["Chronos2"]),
             (BOARD_NAMES["T0gamma"], BOARD_NAMES["Chronos2"]),
             (BOARD_NAMES["Chronos2"], "GFM_selected")]
averages = both[["unique_id", "ds"]].copy()
for a, b in pair_list:
    averages[f"{a} + {b}"] = (both[a] + both[b]) / 2
avg_rmsse = gd.per_series(gd.score(averages, test, train))
pair_rows = []
for a, b in pair_list:
    pair_rows.append({"pair": f"{a} + {b}", "median RMSSE": avg_rmsse[f"{a} + {b}"].median(),
                      "better model alone": min(rmsse[a].median(), rmsse[b].median()),
                      "error correlation": rmsse[a].corr(rmsse[b])})
pairs = pd.DataFrame(pair_rows)
pairs.round(3)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# A pair that beats its better member with a high error correlation gains from averaging out
# week-to-week noise, not from the two models failing on different series.

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## 12. Cost and licences
#
# Milliseconds per series and window, main setup, measured on this run. The first forecast of
# each model includes loading its weights.

# %%
cost_rows = {}
for name in MODELS:
    cost_rows[name] = {window: 1000 * seconds[f"{name}_{MAIN_SETUP}_{window}"] / len(fm_ids)
                       for window in ("valid", "test")}
cost = pd.DataFrame(cost_rows).T
cost.round(2)

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# The licence of the weights decides who may use a model in a business:
#
# | Model | Weights | Commercial use |
# |---|---|---|
# | Chronos-2 | Apache-2.0 | yes |
# | t0-gamma | Apache-2.0 | yes |
# | Timestral-209M | Modified MIT | not above $20M monthly revenue without Mistral AI's licence |
#
# Timestral's code is Apache-2.0; only its weights carry the limit. TimeCopilot itself is
# open source and adds no limit of its own. Check the licence before taking any of these to a
# client.
#
# *A note on leakage:* public benchmarks have to ask whether a model saw their data in
# training. This panel is private, so none of the three can have.

# %%
gd.save_config("07c_timecopilot", {
    "models": REPOS,
    "n_series": len(fm_ids),
    "setups": SETUPS,
    "main_setup": MAIN_SETUP,
    "board_columns": list(BOARD_NAMES.values()),
    "median_rmsse_valid": valid_table.round(4).to_dict("index"),
    "median_rmsse_test": test_table.round(4).to_dict("index"),
    "wilcoxon": wilcoxon.round(4).to_dict("records"),
    "hard_weeks": hard.round(4).to_dict("index"),
    "history": history.round(4).to_dict("index"),
    "probes": {BOARD_NAMES[n]: probe_tables[n].round(4).to_dict("records") for n in MODELS},
    "calendar": {BOARD_NAMES[n]: calendar_tables[n].round(4).to_dict("records")
                 for n in MODELS},
    "headline": headline.round(4).to_dict("index"),
    "pairs": pairs.round(4).to_dict("records"),
    "seconds": seconds,
    "gpu": GPU,
    "licences": {"Chronos2": "Apache-2.0", "T0gamma": "Apache-2.0",
                 "Timestral": "Modified MIT (weights), Apache-2.0 (code)"},
})

# %% [markdown]
# <!-- DRAFT: Graeme to edit -->
# ## Discussion
#
# * These models lead public benchmarks. Did the order carry over to this shop? Which result
#   would you report to a client, and why?
# * The main setup was fixed before the results. Had we picked each model's best setup on the
#   test window, how much would its score have flattered it?
# * A foundation model can be the most accurate and still respond weakly to price. Which model
#   would you use to plan a promotion, and which to forecast the week after?
# * One interface for three models makes them easy to swap. What did we still have to check
#   underneath it (settings, number precision) before trusting the comparison?
#
# **Try it:** set `HISTORIES = [8, 104]` (104 is more than any series has) and rerun section 9,
# or add `"promo_only": ["promo"]` to `SETUPS`: is the flag alone enough?
