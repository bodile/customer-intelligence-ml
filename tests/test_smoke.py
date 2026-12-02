from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from customer_ml.artifacts import read_events, read_json
from customer_ml.config import TASKS
from customer_ml.run import train
from customer_ml.score import SCORE_SCHEMA, load_score_bundle, validate_scores, write_score_bundle

PROJECT = Path(__file__).resolve().parents[1]


def test_ci_profile_scores_all_tasks_and_locks_results(ci_run):
    summary = read_json(ci_run)
    assert summary["status"] == "complete"
    inputs = read_json(ci_run.parent / summary["paths"]["inputs"] / "generation-manifest.json")
    assert inputs["data_sha256"] == summary["data_sha256"]
    assert all(table["max_delay_days"] <= 30 for table in inputs["tables"].values())
    assert inputs["tables"]["billing"]["delayed_rows"] > 0
    scores, manifest = load_score_bundle(ci_run.parent / summary["paths"]["scores"])
    evaluation = read_json(ci_run.parent / summary["paths"]["evaluation"])
    assert set(scores) == set(evaluation) == set(TASKS)
    for task in TASKS:
        frame = scores[task]
        assert dict(frame.schema) == SCORE_SCHEMA
        assert set(frame["month"]) == {76, 77, 78}
        assert frame.height and "target" not in frame.columns
        assert evaluation[task]["account_disjoint"]["overlap_with_fitting_folds"] == 0
        assert evaluation[task]["cohort_audit"]["immature_all"] > 0
        assert evaluation[task]["locked_test"]["rows"] > 0
        ranked = evaluation[task]["locked_test"]["rankings"]
        for month in {row["month"] for row in ranked["monthly"]}:
            counts = {
                row["strategy"]: row["selected"]
                for row in ranked["monthly"]
                if row["month"] == month
            }
            assert counts["Model"] == counts["Rule"]
        duplicate = pl.concat([frame, frame.head(1)])
        with pytest.raises(ValueError, match="duplicate entity"):
            validate_scores(duplicate, task, manifest)


def test_train_reuses_immutable_locked_evaluation(ci_run, monkeypatch):
    summary = read_json(ci_run)
    config = summary["resolved_config"]
    tables, inputs = read_events(ci_run.parent / summary["paths"]["inputs"], config)
    model = ci_run.parent / summary["paths"]["model"]

    def fail_if_refitted(*args):
        pytest.fail("A completed model version should be reused")

    monkeypatch.setattr("customer_ml.run.tune", fail_if_refitted)
    assert train(model.parent, tables, config, inputs) == model


def test_score_rejects_dates_before_model_availability(ci_run, tmp_path):
    summary = read_json(ci_run)
    tables, inputs = read_events(
        ci_run.parent / summary["paths"]["inputs"], summary["resolved_config"]
    )
    with pytest.raises(ValueError, match="before validation label maturity"):
        write_score_bundle(tmp_path, ci_run.parent / summary["paths"]["model"], tables, inputs, [1])


def test_dashboard_consumes_production_contract(ci_run, monkeypatch):
    monkeypatch.setenv("CUSTOMER_ML_SUMMARY", str(ci_run))
    app = AppTest.from_file(str(PROJECT / "app/streamlit_app.py"), default_timeout=20).run()
    for task, name in zip(TASKS, ["Lead conversion", "Churn risk", "Customer value"], strict=True):
        app.radio(key="task").set_value(task).run()
        assert not app.exception
        assert not app.error
        assert app.header[0].value == name
        assert app.metric[0].label == "Eligible"
        assert int(app.metric[0].value.replace(",", "")) > 0
        assert any("Score artifact" in item.value for item in app.caption)
        assert len(app.dataframe) >= 5
    slots = next(widget for widget in app.number_input if widget.label == "Slots this month")
    slots.set_value(0).run()
    assert not app.exception
    assert app.metric[2].value == "0"
