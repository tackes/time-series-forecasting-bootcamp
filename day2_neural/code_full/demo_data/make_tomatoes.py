"""Build ``tomatoes.csv``: a small slice of the panel for the hierarchy demo.

One class (Tomatoes) with its 3 subclasses and 25 items, 107 weeks each, as one long table
with readable names: ``class``, ``subclass``, ``item``, ``ds``, ``y`` (units sold that week).

    python day2_neural/code_full/demo_data/make_tomatoes.py
"""

from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"
CLASS_ID = 486          # Tomatoes: every item has a full history

sales = pl.read_parquet(DATA / "retail_prepared.parquet").filter(pl.col("class_id") == CLASS_ID)
sales = sales.with_columns(pl.col("subclass_id", "item_id").cast(pl.Int64), pl.col("ds").dt.date())
n_weeks = sales["ds"].n_unique()
sales = sales.filter(pl.len().over("item_id") == n_weeks)      # items sold in every week
names = pl.read_csv(DATA / "hierarchy.csv").select("subclass_id", "subclass_name", "class_name")
items = pl.read_csv(DATA / "items.csv", infer_schema_length=10000).select("item_id", "item_desc")

demo = sales.join(names, on="subclass_id").join(items, on="item_id").select(
    pl.col("class_name").alias("class"),
    pl.col("subclass_name").alias("subclass"),
    # two items can share a description, so the item number keeps each name unique
    pl.format("{} ({})", "item_desc", "item_id").alias("item"),
    "ds",
    "y",
).sort("subclass", "item", "ds")

demo.write_csv(HERE / "tomatoes.csv")
print(f"{demo['item'].n_unique()} items, {demo['subclass'].n_unique()} subclasses, "
      f"{demo['ds'].n_unique()} weeks -> {HERE / 'tomatoes.csv'}")
