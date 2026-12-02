"""Chronological folds with interval purging and a seeded entity holdback."""

from hashlib import sha256

import polars as pl

from customer_ml.config import FOLDS, decision_day


def assign_folds(
    data: pl.DataFrame, config: dict, task: str
) -> tuple[dict[str, pl.DataFrame], dict]:
    windows = config["folds"][task]
    folds = {}
    audit = {
        "all_rows": data.height,
        "immature_all": data.filter(~pl.col("mature")).height,
        "folds": {},
        "overlap": {},
    }
    for position, name in enumerate(FOLDS):
        first, last = windows[name]
        window = data.filter(pl.col("month").is_between(first, last))
        eligible = window.filter(pl.col("mature"))
        if position < len(FOLDS) - 1:
            next_start = decision_day(config, task, windows[FOLDS[position + 1]][0])
            eligible = eligible.filter(pl.col("mature_on") < next_start)
        folds[name] = eligible
        audit["folds"][name] = {
            "months": [first, last],
            "window_rows": window.height,
            "immature": window.filter(~pl.col("mature")).height,
            "purged": window.filter(pl.col("mature")).height - eligible.height,
            "rows": eligible.height,
            "entities": eligible["entity_id"].n_unique(),
        }
    for position, later in enumerate(FOLDS[1:], 1):
        ids = set(folds[later]["entity_id"])
        audit["overlap"][later] = {}
        for earlier in FOLDS[:position]:
            audit["overlap"][later][earlier] = len(ids.intersection(folds[earlier]["entity_id"]))
    return folds, audit


def holdback(seed: int, entity: str) -> bool:
    digest = sha256(f"{seed}/holdback/{entity}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 4 == 0


def disjoint_folds(folds: dict[str, pl.DataFrame], seed: int) -> dict[str, pl.DataFrame]:
    entities = pl.concat([frame.select("entity_id") for frame in folds.values()]).unique()
    withheld = entities.filter(
        pl.col("entity_id").map_elements(
            lambda entity: holdback(seed, entity), return_dtype=pl.Boolean
        )
    )
    return {
        name: frame.join(
            withheld,
            on="entity_id",
            how="semi" if name == "test" else "anti",
            maintain_order="left",
        )
        for name, frame in folds.items()
    }


def stale_cancellation_count(snapshots: pl.DataFrame, lifecycle: pl.DataFrame) -> int:
    """Audit operationally active rows whose effective cancellation had yet to arrive."""
    cancels = lifecycle.filter(pl.col("kind") == "cancel")
    return (
        snapshots.select("entity_id", "score_date")
        .join(cancels, on="entity_id")
        .filter(
            (pl.col("event_at") <= pl.col("score_date"))
            & (pl.col("available_at") > pl.col("score_date"))
        )
        .height
    )
