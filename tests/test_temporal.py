from datetime import date, timedelta

import polars as pl
import pytest

from customer_ml.config import decision_day, month_end
from customer_ml.features import snapshots
from customer_ml.labels import with_labels
from customer_ml.schema import SCHEMAS, validate_events
from customer_ml.splits import assign_folds, disjoint_folds


def events(**rows):
    return {
        name: pl.DataFrame(rows.get(name, []), schema=schema, orient="row")
        for name, schema in SCHEMAS.items()
    }


def anchor(entities, asof):
    return pl.DataFrame(
        {"month": [1] * len(entities), "entity_id": entities, "score_date": [asof] * len(entities)}
    )


def test_feature_and_eligibility_use_event_and_availability_dates(config):
    jan = date(2018, 1, 1)
    end = date(2018, 1, 31)
    day8 = decision_day(config, "lead", 1)
    late = date(2018, 2, 2)
    tables = events(
        acquisition=[
            (1, "A", jan, jan, "x", "s", "p"),
            (2, "B", jan, jan, "x", "s", "p"),
            (3, "C", jan, day8 + timedelta(days=1), "x", "s", "p"),
        ],
        engagement=[
            (1, "A", day8, day8, "trial", 4, 1),
            (2, "A", day8 - timedelta(days=1), late, "trial", 100, 1),
            (3, "A", day8 + timedelta(days=1), day8 + timedelta(days=1), "trial", 99, 2),
            (4, "A", end, end, "workspace", 5, 1),
        ],
        subscription=[
            (1, "A", date(2018, 1, 12), date(2018, 1, 12), "start"),
            (2, "B", end, late, "start"),
            (3, "A", end, late, "cancel"),
        ],
    )
    validate_events(tables, month_end(config, 78), 30)
    built = snapshots(tables, config, [2, 1])
    lead = built["lead"]
    assert lead["entity_id"].to_list() == ["A", "B"]
    assert lead["trial_actions"].to_list() == [4, 0]
    for task in ("churn", "value"):
        assert built[task].select("month", "entity_id", "actions_30").rows() == [
            (1, "A", 5),
            (2, "B", 0),
        ]


@pytest.mark.parametrize(("task", "kind", "days"), [("lead", "start", 30), ("churn", "cancel", 60)])
def test_binary_horizon_and_delayed_maturity(task, kind, days):
    asof = date(2020, 1, 31)
    end = asof + timedelta(days=days)
    mature = end + timedelta(days=30)
    data = anchor(["late", "early", "outside", "none"], asof)
    tables = events(
        subscription=[
            (1, "late", end, mature, kind),
            (2, "early", asof, asof, kind),
            (3, "outside", end + timedelta(days=1), mature, kind),
        ]
    )
    incomplete = with_labels(data, tables, task, mature - timedelta(days=1), 30)
    assert incomplete["mature"].to_list() == [False] * 4
    assert incomplete["target"].null_count() == 4
    complete = with_labels(data, tables, task, mature, 30)
    assert complete["mature"].to_list() == [True] * 4
    assert complete["target"].to_list() == [1, 0, 0, 0]


def test_margin_uses_month_end_and_signed_ledger():
    asof = date(2019, 2, 28)
    end = date(2020, 2, 29)
    cutoff = end + timedelta(days=30)
    data = anchor(["billed", "inactive", "refund_only"], asof)
    tables = events(
        billing=[
            (1, "billed", asof, asof, "charge", 100_00),
            (2, "billed", asof + timedelta(days=1), end, "charge", 30_00),
            (3, "billed", end, cutoff, "refund", 10_50),
            (4, "billed", end, cutoff, "direct_cost", 3_50),
            (5, "billed", end + timedelta(days=1), cutoff, "charge", 50_00),
            (6, "refund_only", end, cutoff, "refund", 2_00),
        ]
    )
    labels = with_labels(data, tables, "value", cutoff, 30)
    assert labels["horizon_end"].to_list() == [end] * 3
    assert labels["target"].to_list() == [16.0, 0.0, -2.0]


def test_purge_at_start_of_next_fold_and_count_immaturity(config):
    next_start = decision_day(config, "lead", config["folds"]["lead"]["calibration"][0])
    data = pl.DataFrame(
        {
            "month": [26, 27, 28, 29, 78],
            "entity_id": ["safe", "equal", "after", "safe", "immature"],
            "mature": [True, True, True, True, False],
            "mature_on": [
                next_start - timedelta(days=1),
                next_start,
                next_start + timedelta(days=1),
                next_start + timedelta(days=61),
                date(2024, 8, 31),
            ],
        }
    )
    folds, audit = assign_folds(data, config, "lead")
    assert folds["train"]["entity_id"].to_list() == ["safe"]
    assert audit["folds"]["train"]["purged"] == 2
    assert audit["immature_all"] == 1
    assert audit["overlap"]["calibration"]["train"] == 1


def test_holdback_has_no_overlap_and_keeps_all_rows_for_test_accounts(config):
    all_ids = [f"F{i}" for i in range(100)]
    frame = pl.DataFrame({"entity_id": all_ids + all_ids})
    folds = {name: frame for name in ("train", "calibration", "validation", "test")}
    held = disjoint_folds(folds, config["seed"])
    test = held["test"]
    assert 0 < test.height < frame.height
    assert test.height == 2 * test["entity_id"].n_unique()
    for name in ("train", "calibration", "validation"):
        assert set(held[name]["entity_id"]).isdisjoint(test["entity_id"])


@pytest.mark.parametrize(
    ("delays", "ids", "message"),
    [
        ([0, 0], [1, 1], "duplicate event"),
        ([0, 31], [1, 2], "reporting delay"),
        ([0, -1], [1, 2], "reporting delay"),
    ],
)
def test_ingestion_rejects_bad_delays_or_duplicates(delays, ids, message):
    when = date(2018, 1, 3)
    tables = events(
        acquisition=[
            (event_id, entity, when, when + timedelta(days=delay), "x", "s", "p")
            for entity, event_id, delay in zip("AB", ids, delays, strict=True)
        ]
    )
    with pytest.raises(ValueError, match=message):
        validate_events(tables, when, 30)
