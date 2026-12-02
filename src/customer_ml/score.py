"""Batch scoring and the public Parquet contract used by Streamlit."""

from datetime import date
from pathlib import Path

import joblib
import polars as pl

from customer_ml.artifacts import (
    digest,
    json_bytes,
    publish,
    read_json,
    runtime,
    source_hash,
    write_json,
)
from customer_ml.config import TASKS, decision_day, month_end
from customer_ml.features import ELIGIBILITY, KEY, snapshots
from customer_ml.models import predictions

CONTRACT_VERSION = 1
SCORE_SCHEMA = {
    "task": pl.String,
    "month": pl.Int32,
    "entity_id": pl.String,
    "score_date": pl.Date,
    "segment": pl.String,
    "prediction": pl.Float64,
    "rule_score": pl.Float64,
    "model": pl.String,
    "model_version": pl.String,
    "score_version": pl.String,
}


def validate_scores(frame: pl.DataFrame, task: str, manifest: dict) -> None:
    if dict(frame.schema) != SCORE_SCHEMA or any(frame.null_count().row(0)):
        raise ValueError(f"{task}: invalid score schema or null fields")
    if frame.select(KEY).is_duplicated().any():
        raise ValueError(f"{task}: duplicate entity in decision month")
    if task == "lead" and frame["entity_id"].n_unique() != frame.height:
        raise ValueError("Lead cohort contains a repeat score")
    if not frame["prediction"].is_finite().all() or not frame["rule_score"].is_finite().all():
        raise ValueError(f"{task}: nonfinite score")
    if task != "value" and not frame["prediction"].is_between(0, 1).all():
        raise ValueError(f"{task}: probability outside [0, 1]")
    metadata = manifest["tasks"][task]
    for column, expected in {
        "task": task,
        "model": metadata["model"],
        "model_version": manifest["model_version"],
        "score_version": manifest["score_version"],
    }.items():
        if not (frame[column] == expected).all():
            raise ValueError(f"{task}: mixed or mismatched {column}")
    seen = (
        frame.group_by("month", "score_date")
        .len()
        .with_columns(pl.col("score_date").cast(pl.String))
        .to_dicts()
    )
    expected = [
        {"month": row["month"], "score_date": row["score_date"], "len": row["eligible"]}
        for row in metadata["cohorts"]
        if row["eligible"]
    ]
    if sorted(seen, key=lambda row: (row["month"], row["score_date"])) != expected:
        raise ValueError(f"{task}: mismatched cohort dates or eligible counts")


def write_score_bundle(
    output: Path,
    model_dir: Path,
    tables: dict[str, pl.DataFrame],
    input_manifest: dict,
    months: list[int],
) -> Path:
    run = read_json(model_dir / "model-manifest.json")
    if run["source_sha256"] != source_hash() or run["runtime"] != runtime():
        raise ValueError(
            "Batch scoring requires the model's original source and runtime. Refit locally."
        )
    config = run["resolved_config"]
    cutoff = date.fromisoformat(input_manifest["availability_cutoff"])
    if input_manifest["availability_cutoff"] != str(month_end(config, config["months"])):
        raise ValueError("Input calendar differs from the training calendar")
    months = sorted(set(months))
    if not months or months[0] < 1 or months[-1] > config["months"]:
        raise ValueError("Scoring months must fall within the simulated calendar")
    if any(decision_day(config, task, months[-1]) > cutoff for task in TASKS):
        raise ValueError("Cannot score after the input availability cutoff")
    for task in TASKS:
        trained_through = date.fromisoformat(run["models"][task]["validation_labels_through"])
        if decision_day(config, task, months[0]) <= trained_through:
            raise ValueError(f"{task}: scoring date is at or before validation label maturity")
    identity = {
        "model_version": run["model_version"],
        "input_sha256": input_manifest["data_sha256"],
        "months": months,
        "contract_version": CONTRACT_VERSION,
    }
    version = digest(json_bytes(identity))[:20]
    path = output / version
    cohorts = snapshots(tables, config, months)
    manifest = {**identity, "score_version": version, "tasks": {}, "synthetic": True}
    with publish(path, "score-manifest.json") as stage:
        for task in TASKS:
            model_path = model_dir / f"{task}.joblib"
            if digest(model_path.read_bytes()) != run["models"][task]["sha256"]:
                raise ValueError(f"{task}: model integrity check failed")
            model = joblib.load(model_path)
            frame = (
                predictions(model, cohorts[task])
                .with_columns(
                    pl.lit(task).alias("task"),
                    pl.lit(model.name).alias("model"),
                    pl.lit(run["model_version"]).alias("model_version"),
                    pl.lit(version).alias("score_version"),
                )
                .select(list(SCORE_SCHEMA))
                .cast(SCORE_SCHEMA)
                .sort(KEY)
            )
            counts = dict(frame.group_by("month").len().iter_rows())
            manifest["tasks"][task] = {
                "model": model.name,
                "eligibility": ELIGIBILITY[task],
                "cohorts": [
                    {
                        "month": month,
                        "score_date": str(decision_day(config, task, month)),
                        "eligible": counts.get(month, 0),
                    }
                    for month in months
                ],
            }
            validate_scores(frame, task, manifest)
            target = stage / f"{task}.parquet"
            frame.write_parquet(target)
            manifest["tasks"][task]["sha256"] = digest(target.read_bytes())
        write_json(stage / "score-manifest.json", manifest)
    return path


def load_score_bundle(path: Path) -> tuple[dict[str, pl.DataFrame], dict]:
    manifest = read_json(path / "score-manifest.json")
    if manifest["contract_version"] != CONTRACT_VERSION or manifest["synthetic"] is not True:
        raise ValueError("Unsupported score contract")
    tables = {}
    for task in TASKS:
        file = path / f"{task}.parquet"
        if digest(file.read_bytes()) != manifest["tasks"][task]["sha256"]:
            raise ValueError(f"{task}: score file integrity check failed")
        frame = pl.read_parquet(file)
        validate_scores(frame, task, manifest)
        tables[task] = frame
    return tables, manifest
