"""Attach future outcomes with an explicit data-availability cutoff."""

from datetime import date

import polars as pl

from customer_ml.features import KEY
from customer_ml.schema import net_cents


def horizon(task: str, score_date: pl.Expr) -> pl.Expr:
    if task == "value":
        return score_date.dt.offset_by("12mo").dt.month_end()
    return score_date + pl.duration(days={"lead": 30, "churn": 60}[task])


def with_labels(
    snapshots: pl.DataFrame,
    tables: dict[str, pl.DataFrame],
    task: str,
    cutoff: date,
    buffer_days: int,
) -> pl.DataFrame:
    frame = snapshots.with_columns(horizon(task, pl.col("score_date")).alias("horizon_end"))
    frame = frame.with_columns(
        (pl.col("horizon_end") + pl.duration(days=buffer_days)).alias("mature_on")
    ).with_columns((pl.col("mature_on") <= cutoff).alias("mature"))
    if task == "value":
        events = tables["billing"]
    else:
        events = tables["subscription"].filter(
            pl.col("kind") == {"lead": "start", "churn": "cancel"}[task]
        )
    events = events.filter(pl.col("available_at") <= cutoff)
    matched = (
        frame.filter(pl.col("mature"))
        .select(*KEY, "score_date", "horizon_end")
        .join(events, on="entity_id")
        .filter(
            (pl.col("event_at") > pl.col("score_date"))
            & (pl.col("event_at") <= pl.col("horizon_end"))
        )
    )
    outcome = net_cents().sum() / 100 if task == "value" else (pl.len() > 0).cast(pl.Float64)
    outcomes = matched.group_by(KEY).agg(outcome.alias("target"))
    return frame.join(outcomes, on=KEY, how="left", maintain_order="left").with_columns(
        pl.when(pl.col("mature"))
        .then(pl.col("target").fill_null(0.0))
        .otherwise(None)
        .alias("target")
    )
