"""Canonical event types and checks at the ingestion boundary."""

from datetime import date

import polars as pl

COMMON = {
    "event_id": pl.Int64,
    "entity_id": pl.String,
    "event_at": pl.Date,
    "available_at": pl.Date,
}
SCHEMAS = {
    "acquisition": {**COMMON, "channel": pl.String, "segment": pl.String, "plan": pl.String},
    "engagement": {**COMMON, "kind": pl.String, "actions": pl.Int64, "requests": pl.Int64},
    "subscription": {**COMMON, "kind": pl.String},
    "billing": {**COMMON, "kind": pl.String, "amount_cents": pl.Int64},
}
KINDS = {
    "engagement": ("trial", "workspace"),
    "subscription": ("start", "cancel"),
    "billing": ("charge", "refund", "direct_cost"),
}


def validate_events(tables: dict[str, pl.DataFrame], cutoff: date, max_delay: int) -> None:
    if set(tables) != set(SCHEMAS):
        raise ValueError("Expected acquisition, engagement, subscription and billing tables")
    for name, schema in SCHEMAS.items():
        table = tables[name]
        if dict(table.schema) != schema or any(table.null_count().row(0)):
            raise ValueError(f"{name}: invalid schema or null fields")
        if table["event_id"].n_unique() != table.height:
            raise ValueError(f"{name}: duplicate event IDs")
        delay = (pl.col("available_at") - pl.col("event_at")).dt.total_days()
        if table.filter(~delay.is_between(0, max_delay)).height:
            raise ValueError(f"{name}: reporting delay outside the contract")
        if table.filter(pl.col("event_at") > cutoff).height:
            raise ValueError(f"{name}: event beyond simulation period")
        if name in KINDS and table.filter(~pl.col("kind").is_in(KINDS[name])).height:
            raise ValueError(f"{name}: unknown event kind")
        if (
            name != "acquisition"
            and table.join(
                tables["acquisition"].select("entity_id"), on="entity_id", how="anti"
            ).height
        ):
            raise ValueError(f"{name}: events without acquisition")
    if tables["acquisition"]["entity_id"].n_unique() != tables["acquisition"].height:
        raise ValueError("Duplicate acquisition for an entity")
    if tables["subscription"].select("entity_id", "kind").is_duplicated().any():
        raise ValueError("Duplicate subscription transition for an entity")
    subscriptions = tables["subscription"]
    starts = subscriptions.filter(pl.col("kind") == "start").select(
        "entity_id", pl.col("event_at").alias("start")
    )
    cancels = subscriptions.filter(pl.col("kind") == "cancel")
    if (
        cancels.join(starts, on="entity_id", how="left")
        .filter(pl.col("start").is_null() | (pl.col("event_at") < pl.col("start")))
        .height
    ):
        raise ValueError("Cancellation must follow an effective subscription start")
    if tables["billing"].filter(pl.col("amount_cents") < 0).height:
        raise ValueError("Billing amount must be unsigned. The kind determines the ledger sign.")
    if tables["engagement"].filter((pl.col("actions") < 0) | (pl.col("requests") < 0)).height:
        raise ValueError("Engagement counts must be nonnegative")


def net_cents() -> pl.Expr:
    return (
        pl.when(pl.col("kind") == "charge")
        .then(pl.col("amount_cents"))
        .otherwise(-pl.col("amount_cents"))
    )
