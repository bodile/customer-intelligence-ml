"""Generate an original fictional subscription event ledger."""

from datetime import date, timedelta

import numpy as np
import polars as pl

from customer_ml.config import month_end, month_start
from customer_ml.schema import SCHEMAS, validate_events

GENERATOR_VERSION = "1"
CHANNELS = ("field-notes", "studio-sessions", "member-circle", "open-library")
SEGMENTS = ("solo desk", "project crew", "shared studio")
PLANS = ("bench", "workroom", "floor")
FEES_CENTS = (2800, 6200, 11800)


def probability(log_odds: float) -> float:
    return float(1 / (1 + np.exp(-log_odds)))


def generate(config: dict) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(config["seed"])
    cutoff = month_end(config, config["months"])
    rows: dict[str, list[tuple]] = {name: [] for name in SCHEMAS}

    def emit(name: str, entity: str, when: date, delay: int, *fields: object) -> None:
        if when <= cutoff:
            rows[name].append(
                (len(rows[name]) + 1, entity, when, when + timedelta(days=delay), *fields)
            )

    leads_per_month = config["generation"]["leads_per_month"]
    for month in range(1, config["months"] + 1):
        first = month_start(config, month)
        score_day = first.replace(day=config["lead_day"])
        for index in range(leads_per_month):
            entity = f"F{month:02d}-{index:04d}"
            acquired = first + timedelta(days=int(rng.integers(0, 5)))
            channel = int(rng.choice(4, p=[0.35, 0.19, 0.17, 0.29]))
            segment = int(rng.choice(3, p=[0.51, 0.34, 0.15]))
            plan = int(np.clip(segment + rng.choice([-1, 0, 1], p=[0.2, 0.62, 0.18]), 0, 2))
            fit = float(rng.normal())
            trial = int(rng.poisson(np.exp(1.0 + 0.37 * fit + 0.12 * segment)))
            assist = int(rng.poisson(0.45 + 0.1 * plan))
            emit(
                "acquisition",
                entity,
                acquired,
                int(rng.integers(0, 3)),
                CHANNELS[channel],
                SEGMENTS[segment],
                PLANS[plan],
            )
            for offset, actions in enumerate(rng.multinomial(trial, [0.46, 0.32, 0.22])):
                emit(
                    "engagement",
                    entity,
                    acquired + timedelta(days=offset + 1),
                    int(rng.choice([0, 1, 2, 7, 30], p=[0.65, 0.16, 0.12, 0.05, 0.02])),
                    "trial",
                    int(actions),
                    int(assist if offset == 1 else 0),
                )
            conversion = probability(
                -1.85
                + 0.27 * trial
                + 0.4 * fit
                + 0.23 * segment
                + (0.25, 0.62, 0.05, -0.28)[channel]
                + 0.3 * np.sin(month / 5)
            )
            draw = rng.random()
            if draw < conversion:
                start = score_day + timedelta(days=int(rng.integers(1, 31)))
            elif draw < conversion + 0.07:
                start = score_day + timedelta(days=int(rng.integers(31, 56)))
            else:
                continue
            if start > cutoff:
                continue
            emit(
                "subscription",
                entity,
                start,
                int(rng.choice([0, 1, 4], p=[0.88, 0.1, 0.02])),
                "start",
            )
            first_active_month = month + (start.year - first.year) * 12 + start.month - first.month
            health = float(rng.normal(0.35 * fit, 0.75))
            for active_month in range(first_active_month, config["months"] + 1):
                period_start = max(start, month_start(config, active_month))
                period_end = month_end(config, active_month)
                length = (period_end - period_start).days + 1
                health = 0.77 * health + float(rng.normal(0.12, 0.6))
                actions = int(
                    rng.poisson(np.exp(np.clip(2.16 + 0.51 * health + 0.28 * plan, 0, 4.2)))
                )
                requests = int(
                    rng.poisson(np.exp(np.clip(0.02 - 0.54 * health + 0.08 * plan, -2, 2)))
                )
                fee = FEES_CENTS[plan]
                delay = int(rng.choice([0, 2, 8, 30], p=[0.72, 0.18, 0.08, 0.02]))
                emit("billing", entity, period_start, delay, "charge", fee)
                emit(
                    "billing",
                    entity,
                    period_start,
                    delay,
                    "direct_cost",
                    420 + 280 * plan + 53 * actions + 88 * requests,
                )
                if rng.random() < probability(-2.95 + 0.35 * requests - 0.45 * health):
                    emit(
                        "billing",
                        entity,
                        period_start + timedelta(days=min(7, length - 1)),
                        min(30, delay + 2),
                        "refund",
                        int(fee * rng.choice([0.3, 0.6, 1])),
                    )
                emit(
                    "engagement",
                    entity,
                    period_start + timedelta(days=min(4, length - 1)),
                    int(rng.choice([0, 2, 12, 30], p=[0.72, 0.18, 0.08, 0.02])),
                    "workspace",
                    actions,
                    requests,
                )
                tenure = active_month - first_active_month
                hazard = probability(
                    -3.28
                    - 0.86 * health
                    - 0.18 * plan
                    + 0.13 * requests
                    + 0.27 * (tenure < 3)
                    + 0.43 * np.sin(active_month / 4)
                )
                if rng.random() < hazard:
                    cancelled = period_start + timedelta(
                        days=min(length - 1, 10) + int(rng.integers(0, max(1, length - 10)))
                    )
                    emit(
                        "subscription",
                        entity,
                        cancelled,
                        int(rng.choice([0, 2, 15, 30], p=[0.83, 0.11, 0.05, 0.01])),
                        "cancel",
                    )
                    break

    tables = {
        name: pl.DataFrame(rows[name], schema=schema, orient="row")
        for name, schema in SCHEMAS.items()
    }
    validate_events(tables, cutoff, config["delay_buffer_days"])
    return tables
