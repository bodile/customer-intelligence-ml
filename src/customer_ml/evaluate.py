"""Evaluate each fixed model on its locked test fold."""

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score

from customer_ml.models import predictions, tune
from customer_ml.policy import selected_pair
from customer_ml.splits import disjoint_folds


def predictive_metrics(task: str, actual: np.ndarray, predicted: np.ndarray) -> dict:
    if task == "value":
        difference = predicted - actual
        return {"mae": float(np.abs(difference).mean()), "bias": float(difference.mean())}
    return {
        "prevalence": float(actual.mean()),
        "pr_auc": (
            float(average_precision_score(actual, predicted))
            if len(np.unique(actual)) == 2
            else None
        ),
        "brier": float(brier_score_loss(actual, predicted, labels=[0, 1])),
    }


def ranking_evidence(task: str, frame: pl.DataFrame, capacity: int | float) -> dict:
    chosen = selected_pair(frame, capacity)
    monthly = []
    for strategy, rows in chosen.items():
        monthly.extend(
            rows.group_by("month")
            .agg(pl.len().alias("selected"), pl.col("target").sum().alias("realised"))
            .sort("month")
            .with_columns(pl.lit(strategy).alias("strategy"))
            .to_dicts()
        )
    result = {"monthly": monthly}
    prevalence = frame["target"].mean()
    for strategy, rows in chosen.items():
        average = rows["target"].mean()
        details = {"selected": rows.height}
        if task == "value":
            details.update(margin_total=float(rows["target"].sum()), margin_per_slot=average)
        else:
            details.update(
                precision=average,
                lift=average / prevalence if prevalence and average is not None else None,
                positives=int(rows["target"].sum()),
            )
        result[strategy.lower()] = details
    return result


def deciles(frame: pl.DataFrame) -> list[dict]:
    return (
        frame.sort(["prediction", "month", "entity_id"])
        .with_row_index("position")
        .with_columns(
            ((pl.col("position").cast(pl.UInt64) * 10 // frame.height) + 1).alias("decile")
        )
        .group_by("decile")
        .agg(
            pl.len().alias("rows"),
            pl.col("prediction").mean().alias("predicted"),
            pl.col("target").mean().alias("observed"),
        )
        .sort("decile")
        .to_dicts()
    )


def intervals(task: str, frame: pl.DataFrame, seed: int, draws: int) -> dict:
    rng = np.random.default_rng(seed)
    actual = frame["target"].to_numpy()
    estimate = frame["prediction"].to_numpy()
    ids = frame["entity_id"].to_numpy()
    _, inverse = np.unique(ids, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    sampled = []
    for _ in range(draws):
        indices = np.concatenate(
            [groups[group] for group in rng.integers(len(groups), size=len(groups))]
        )
        sampled.append(predictive_metrics(task, actual[indices], estimate[indices]))
    result = {}
    for key in sampled[0]:
        values = [sample[key] for sample in sampled if sample[key] is not None]
        if values:
            result[key] = {
                "low": float(np.quantile(values, 0.025)),
                "high": float(np.quantile(values, 0.975)),
                "draws": len(values),
            }
    return result


def diagnostics(task: str, scored: pl.DataFrame, config: dict, selection: dict) -> dict:
    actual = scored["target"].to_numpy()
    predicted = scored["prediction"].to_numpy()
    metrics = predictive_metrics(task, actual, predicted)
    threshold = selection["classification_threshold"]
    if threshold is not None:
        metrics["f1_at_locked_threshold"] = float(
            f1_score(actual, predicted >= threshold, zero_division=0)
        )
    return {
        "rows": scored.height,
        "entities": scored["entity_id"].n_unique(),
        "metrics": metrics,
        "rankings": ranking_evidence(task, scored, selection["capacity_rate"]),
        "deciles": deciles(scored),
        "bootstrap_95": intervals(
            task, scored, config["seed"], config["generation"]["bootstrap_draws"]
        ),
        "segments": [
            {
                "segment": segment["segment"][0],
                "rows": segment.height,
                "entities": segment["entity_id"].n_unique(),
                **predictive_metrics(
                    task, segment["target"].to_numpy(), segment["prediction"].to_numpy()
                ),
            }
            for segment in scored.sort("segment").partition_by("segment", maintain_order=True)
        ],
    }


def sensitivity_evidence(
    task: str, folds: dict[str, pl.DataFrame], scored: pl.DataFrame, config: dict
) -> dict:
    held = disjoint_folds(folds, config["seed"])
    fitted, selection = tune(task, held, config)
    disjoint_test = held["test"]
    if disjoint_test.is_empty():
        raise ValueError(f"{task}: no account-disjoint test outcomes")
    disjoint_score = predictions(fitted, disjoint_test)
    comparable = scored.join(
        disjoint_test.select("month", "entity_id"),
        on=["month", "entity_id"],
        how="semi",
        maintain_order="left",
    )
    prior = set(
        pl.concat([held[name]["entity_id"] for name in ("train", "calibration", "validation")])
    )
    return {
        "rows": disjoint_test.height,
        "entities": disjoint_test["entity_id"].n_unique(),
        "overlap_with_fitting_folds": len(prior.intersection(disjoint_test["entity_id"])),
        "model": selection["model"],
        "disjoint_refit": predictive_metrics(
            task, disjoint_score["target"].to_numpy(), disjoint_score["prediction"].to_numpy()
        ),
        "primary_on_same_slice": predictive_metrics(
            task, comparable["target"].to_numpy(), comparable["prediction"].to_numpy()
        ),
    }
