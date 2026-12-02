"""Local generation, fit, locked evaluation and scoring."""

from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import polars as pl

from customer_ml.artifacts import (
    digest,
    json_bytes,
    publish,
    read_events,
    read_json,
    runtime,
    source_hash,
    write_events,
    write_json,
)
from customer_ml.config import TASKS
from customer_ml.evaluate import diagnostics, sensitivity_evidence
from customer_ml.explain import grouped_permutation
from customer_ml.features import snapshots
from customer_ml.generate import generate
from customer_ml.labels import with_labels
from customer_ml.models import predictions, tune
from customer_ml.policy import economics, selected_pair, sensitivity
from customer_ml.score import load_score_bundle, write_score_bundle
from customer_ml.splits import assign_folds, stale_cancellation_count


def train(output: Path, tables: dict[str, pl.DataFrame], config: dict, generation: dict) -> Path:
    cutoff = date.fromisoformat(generation["availability_cutoff"])
    identity = {
        "resolved_config": config,
        "config_sha256": digest(json_bytes(config)),
        "data_sha256": generation["data_sha256"],
        "source_sha256": source_hash(),
        "runtime": runtime(),
    }
    version = digest(json_bytes(identity))[:20]
    path = output / version

    def verify_existing(existing: Path) -> None:
        manifest = read_json(existing / "model-manifest.json")
        if manifest["model_version"] != version or any(
            manifest[key] != value for key, value in identity.items()
        ):
            raise ValueError(f"Existing model manifest does not match version {version}")
        if digest((existing / "evaluation.json").read_bytes()) != manifest["evaluation_sha256"]:
            raise ValueError(f"Existing evaluation is corrupt for {version}")
        for task in TASKS:
            if (
                digest((existing / f"{task}.joblib").read_bytes())
                != manifest["models"][task]["sha256"]
            ):
                raise ValueError(f"Existing {task} model is corrupt for {version}")

    if path.exists():
        verify_existing(path)
        return path
    frames = snapshots(tables, config, list(range(1, config["months"] + 1)))
    results = {}
    models = {}
    with publish(path, "model-manifest.json", reuse=verify_existing) as stage:
        for task in TASKS:
            labels = with_labels(frames[task], tables, task, cutoff, config["delay_buffer_days"])
            folds, audit = assign_folds(labels, config, task)
            model, selection = tune(task, folds, config)
            if folds["test"].is_empty():
                raise ValueError(f"{task}: empty locked test fold")
            test = predictions(model, folds["test"])
            report = diagnostics(task, test, config, selection)
            report["permutation"] = grouped_permutation(model, test, config["seed"])
            if task != "lead":
                audit["stale_cancellation_all"] = stale_cancellation_count(
                    frames[task], tables["subscription"]
                )
                audit["stale_cancellation_test"] = stale_cancellation_count(
                    test, tables["subscription"]
                )
            results[task] = {
                "selection": selection,
                "locked_test": report,
                "cohort_audit": audit,
                "account_disjoint": sensitivity_evidence(task, folds, test, config),
            }
            file = stage / f"{task}.joblib"
            joblib.dump(model, file, compress=3)
            models[task] = {
                "name": model.name,
                "sha256": digest(file.read_bytes()),
                "capacity_rate": selection["capacity_rate"],
                "validation_labels_through": str(folds["validation"]["mature_on"].max()),
            }
        write_json(stage / "evaluation.json", results)
        write_json(
            stage / "model-manifest.json",
            {
                **identity,
                "model_version": version,
                "models": models,
                "evaluation_sha256": digest((stage / "evaluation.json").read_bytes()),
            },
        )
    return path


def decision_examples(scores: dict[str, pl.DataFrame], results: dict, config: dict) -> dict:
    examples = {}
    for task, frame in scores.items():
        cohort = frame.filter(pl.col("month") == config["months"])
        capacity = results[task]["selection"]["capacity_rate"]
        example = {
            "eligible": cohort.height,
            "score_date": str(cohort["score_date"].first()),
            "capacity_rate": capacity,
            "rankings": {},
        }
        for strategy, selected in selected_pair(cohort, capacity).items():
            ranking = {"slots": selected.height}
            if task == "value":
                ranking["forecast_margin"] = float(selected["prediction"].sum())
            else:
                ranges = config["policy"][task]
                ranking["base_case"] = economics(
                    task,
                    selected,
                    ranges["effect"][1],
                    ranges["margin"][1],
                    ranges["contact_cost"][1],
                )
                ranking["sensitivity_net"] = sensitivity(task, selected, ranges)
            example["rankings"][strategy] = ranking
        examples[task] = example
    return examples


def demo(output: Path, config: dict) -> Path:
    started = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    tables = generate(config)
    config_hash = digest(json_bytes(config))
    with TemporaryDirectory(dir=output, prefix=".input-") as temp:
        provisional = Path(temp) / "events"
        generation = write_events(provisional, tables, config)
        events = output / "inputs" / f"{config_hash[:12]}-{generation['data_sha256'][:16]}"
        with publish(events, "generation-manifest.json") as stage:
            for file in provisional.iterdir():
                file.rename(stage / file.name)
    tables, generation = read_events(events, config)
    models = train(output / "models", tables, config, generation)
    latest = range(config["months"] - config["latest_scoring_months"] + 1, config["months"] + 1)
    scores = write_score_bundle(output / "scores", models, tables, generation, list(latest))
    frames, score_manifest = load_score_bundle(scores)
    evaluation = read_json(models / "evaluation.json")
    summary = output / "run-summary.json"
    write_json(
        summary,
        {
            "status": "complete",
            "synthetic": True,
            "runtime": runtime(),
            "elapsed_seconds": round(perf_counter() - started, 3),
            "resolved_config": config,
            "config_sha256": config_hash,
            "data_sha256": generation["data_sha256"],
            "source_sha256": source_hash(),
            "availability_cutoff": generation["availability_cutoff"],
            "model_version": models.name,
            "score_version": score_manifest["score_version"],
            "paths": {
                "inputs": str(events.relative_to(output)),
                "model": str(models.relative_to(output)),
                "scores": str(scores.relative_to(output)),
                "evaluation": str((models / "evaluation.json").relative_to(output)),
            },
            "measured_results": {
                task: {
                    "selection": evaluation[task]["selection"],
                    "test": evaluation[task]["locked_test"]["metrics"],
                    "test_rows": evaluation[task]["locked_test"]["rows"],
                    "ranking_at_capacity": {
                        key: evaluation[task]["locked_test"]["rankings"][key]
                        for key in ("model", "rule")
                    },
                }
                for task in TASKS
            },
            "decision_examples": decision_examples(frames, evaluation, config),
        },
    )
    return summary
