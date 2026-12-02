"""Build eligible cohort snapshots from information available at decision time."""

from datetime import date, timedelta

import polars as pl

from customer_ml.config import decision_day, month_start
from customer_ml.schema import net_cents

CATEGORIES = ["channel", "segment", "plan"]
LEAD_NUMERICS = ["lead_age_days", "trial_actions", "trial_requests"]
ACCOUNT_NUMERICS = [
    "tenure_days",
    "actions_30",
    "actions_90",
    "requests_30",
    "requests_90",
    "margin_90",
    "refunds_90",
]
FEATURES = {
    "lead": CATEGORIES + LEAD_NUMERICS,
    "churn": CATEGORIES + ACCOUNT_NUMERICS,
    "value": CATEGORIES + ACCOUNT_NUMERICS,
}
KEY = ["month", "entity_id"]
ELIGIBILITY = {
    "lead": "Acquired this month, acquisition visible at the monthly intake gate, no known start.",
    "churn": "Known subscription start and no known effective cancellation at month-end.",
    "value": "Known subscription start and no known effective cancellation at month-end.",
}


def known(table: pl.DataFrame, asof: date) -> pl.DataFrame:
    return table.filter((pl.col("event_at") <= asof) & (pl.col("available_at") <= asof))


def lead_snapshot(
    acq: pl.DataFrame, engagement: pl.DataFrame, starts: pl.DataFrame, asof: date, first: date
) -> pl.DataFrame:
    activity = (
        known(engagement, asof)
        .filter(pl.col("kind") == "trial")
        .group_by("entity_id")
        .agg(
            pl.col("actions").sum().alias("trial_actions"),
            pl.col("requests").sum().alias("trial_requests"),
        )
    )
    return (
        acq.filter(pl.col("event_at") >= first)
        .join(starts.select("entity_id"), on="entity_id", how="anti")
        .join(activity, on="entity_id", how="left")
        .with_columns(
            (pl.lit(asof) - pl.col("event_at")).dt.total_days().alias("lead_age_days"),
            pl.col("trial_actions", "trial_requests").fill_null(0),
        )
        .with_columns(
            (pl.col("trial_actions") + 0.5 * pl.col("trial_requests"))
            .cast(pl.Float64)
            .alias("rule_score")
        )
    )


def account_snapshot(
    acq: pl.DataFrame,
    engagement: pl.DataFrame,
    billing: pl.DataFrame,
    starts: pl.DataFrame,
    cancels: pl.DataFrame,
    asof: date,
) -> pl.DataFrame:
    recent = asof - timedelta(days=30)
    activity = (
        known(engagement, asof)
        .filter((pl.col("event_at") > asof - timedelta(days=90)) & (pl.col("kind") == "workspace"))
        .group_by("entity_id")
        .agg(
            pl.col("actions").filter(pl.col("event_at") > recent).sum().alias("actions_30"),
            pl.col("actions").sum().alias("actions_90"),
            pl.col("requests").filter(pl.col("event_at") > recent).sum().alias("requests_30"),
            pl.col("requests").sum().alias("requests_90"),
        )
    )
    ledger = (
        known(billing, asof)
        .filter(pl.col("event_at") > asof - timedelta(days=90))
        .group_by("entity_id")
        .agg(
            (net_cents().sum() / 100).alias("margin_90"),
            (pl.col("kind") == "refund").sum().alias("refunds_90"),
        )
    )
    return (
        acq.drop("event_at")
        .join(starts.select("entity_id", "event_at"), on="entity_id")
        .join(cancels.select("entity_id"), on="entity_id", how="anti")
        .join(activity, on="entity_id", how="left")
        .join(ledger, on="entity_id", how="left")
        .with_columns(
            (pl.lit(asof) - pl.col("event_at")).dt.total_days().alias("tenure_days"),
            pl.col(ACCOUNT_NUMERICS[1:]).fill_null(0),
        )
    )


def finalize(frame: pl.DataFrame, task: str, asof: date, month: int) -> pl.DataFrame:
    return (
        frame.select("entity_id", *FEATURES[task], "rule_score")
        .with_columns(pl.lit(month).alias("month"), pl.lit(asof).alias("score_date"))
        .sort("entity_id")
    )


def snapshots(
    tables: dict[str, pl.DataFrame], config: dict, months: list[int]
) -> dict[str, pl.DataFrame]:
    result: dict[str, list[pl.DataFrame]] = {task: [] for task in FEATURES}
    for month in sorted(set(months)):
        first = month_start(config, month)
        for task in ("lead", "churn"):
            asof = decision_day(config, task, month)
            acq = known(tables["acquisition"], asof)
            lifecycle = known(tables["subscription"], asof)
            starts = lifecycle.filter(pl.col("kind") == "start")
            if task == "lead":
                lead = lead_snapshot(acq, tables["engagement"], starts, asof, first)
                result[task].append(finalize(lead, task, asof, month))
                continue
            cancels = lifecycle.filter(pl.col("kind") == "cancel")
            accounts = account_snapshot(
                acq, tables["engagement"], tables["billing"], starts, cancels, asof
            )
            churn = accounts.with_columns(
                (pl.col("requests_30") - 0.3 * pl.col("actions_30")).alias("rule_score")
            )
            value = accounts.with_columns(pl.col("margin_90").alias("rule_score"))
            result["churn"].append(finalize(churn, "churn", asof, month))
            result["value"].append(finalize(value, "value", asof, month))
    return {task: pl.concat(parts) for task, parts in result.items()}
