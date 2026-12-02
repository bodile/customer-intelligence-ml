"""Shared ranking and scenario arithmetic for evaluation and the dashboard."""

from itertools import product

import polars as pl


def ranked(frame: pl.DataFrame, column: str, capacity: int | float) -> pl.DataFrame:
    if type(capacity) is int and capacity >= 0:
        slots = pl.min_horizontal(pl.len().over("month"), pl.lit(capacity))
    elif type(capacity) is float and 0 <= capacity <= 1:
        slots = (pl.len().over("month") * capacity).round(12).ceil()
    else:
        raise ValueError("Capacity must be a nonnegative slot count or a rate between 0 and 1")
    return (
        frame.sort(["month", column, "entity_id"], descending=[False, True, False])
        .with_columns(
            pl.col("entity_id").cum_count().over("month").alias("rank"),
            slots.cast(pl.UInt32).alias("slots"),
        )
        .with_columns((pl.col("rank") <= pl.col("slots")).alias("selected"))
    )


def selected_pair(frame: pl.DataFrame, capacity: int | float) -> dict[str, pl.DataFrame]:
    return {
        strategy: ranked(frame, column, capacity).filter(pl.col("selected"))
        for strategy, column in (("Model", "prediction"), ("Rule", "rule_score"))
    }


def economics(task: str, frame: pl.DataFrame, effect: float, margin: float, cost: float) -> dict:
    if task not in ("lead", "churn") or not 0 <= effect <= 1 or min(margin, cost) < 0:
        raise ValueError("Expected a valid lead or retention scenario")
    contacts = frame.height
    exposure = float(frame["prediction"].sum()) if task == "churn" else contacts
    return {
        "contacts": contacts,
        "net": exposure * effect * margin - contacts * cost,
        "break_even_effect": (
            contacts * cost / (exposure * margin) if exposure and margin and contacts else None
        ),
    }


def sensitivity(task: str, frame: pl.DataFrame, ranges: dict) -> tuple[float, float]:
    results = [
        economics(task, frame, effect, margin, cost)["net"]
        for effect, margin, cost in product(
            ranges["effect"], ranges["margin"], ranges["contact_cost"]
        )
    ]
    return min(results), max(results)
