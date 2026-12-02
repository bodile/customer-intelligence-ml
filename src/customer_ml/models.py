"""Candidate training, separate-fold calibration and validation-only selection."""

from dataclasses import dataclass

import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from customer_ml.features import CATEGORIES, FEATURES
from customer_ml.policy import ranked

CANDIDATES = {
    "lead": ("logistic", "lightgbm"),
    "churn": ("logistic", "lightgbm"),
    "value": ("cohort_mean", "lightgbm"),
}
COHORT = ["plan", "segment"]


@dataclass
class CalibratedModel:
    task: str
    name: str
    encoder: OneHotEncoder | None = None
    estimator: object = None
    calibration: LogisticRegression | None = None
    offset: float = 0.0
    cohort_means: pl.DataFrame | None = None
    global_mean: float = 0.0

    def matrix(self, frame: pl.DataFrame) -> np.ndarray:
        numeric = [column for column in FEATURES[self.task] if column not in CATEGORIES]
        return np.column_stack(
            (
                self.encoder.transform(frame.select(CATEGORIES).to_numpy()),
                frame.select(numeric).to_numpy(),
            )
        )

    def raw(self, frame: pl.DataFrame) -> np.ndarray:
        if self.name == "cohort_mean":
            return (
                frame.select(COHORT)
                .join(self.cohort_means, on=COHORT, how="left", maintain_order="left")["mean"]
                .fill_null(self.global_mean)
                .to_numpy()
            )
        inputs = self.matrix(frame)
        if self.name == "logistic":
            return self.estimator.decision_function(inputs)
        return self.estimator.booster_.predict(
            inputs, raw_score=self.task != "value", num_threads=1
        )

    def predict(self, frame: pl.DataFrame) -> np.ndarray:
        if frame.is_empty():
            return np.empty(0, dtype=np.float64)
        raw = self.raw(frame)
        if self.task == "value":
            return raw + self.offset
        return self.calibration.predict_proba(raw.reshape(-1, 1))[:, 1]


def fit(
    task: str, name: str, train: pl.DataFrame, calibration: pl.DataFrame, seed: int
) -> CalibratedModel:
    model = CalibratedModel(task, name)
    target = train["target"].to_numpy()
    if name == "cohort_mean":
        model.cohort_means = (
            train.group_by(COHORT)
            .agg(pl.col("target").mean().alias("mean"), pl.len().alias("n"))
            .filter(pl.col("n") >= 12)
            .select(*COHORT, "mean")
            .sort(COHORT)
        )
        model.global_mean = float(target.mean())
    else:
        model.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        model.encoder.fit(train.select(CATEGORIES).to_numpy())
        if name == "logistic":
            model.estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        else:
            tree = LGBMRegressor if task == "value" else LGBMClassifier
            model.estimator = tree(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=12,
                max_depth=5,
                min_child_samples=28,
                reg_lambda=1.0,
                deterministic=True,
                force_col_wise=True,
                random_state=seed,
                n_jobs=1,
                verbosity=-1,
            )
        model.estimator.fit(model.matrix(train), target)

    raw = model.raw(calibration)
    observed = calibration["target"].to_numpy()
    if task == "value":
        model.offset = float(np.mean(observed - raw))
    else:
        model.calibration = LogisticRegression(C=1000, max_iter=500)
        model.calibration.fit(raw.reshape(-1, 1), observed)
    return model


def predictions(model: CalibratedModel, frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(pl.Series("prediction", model.predict(frame), dtype=pl.Float64))


def tune(task: str, folds: dict[str, pl.DataFrame], config: dict) -> tuple[CalibratedModel, dict]:
    for name in ("train", "calibration", "validation"):
        frame = folds[name]
        if frame.is_empty() or (task != "value" and frame["target"].n_unique() < 2):
            raise ValueError(f"{task}: {name} has insufficient mature outcomes")
    validation = {}
    fitted = {}
    scored = {}
    observed = folds["validation"]["target"].to_numpy()
    for name in CANDIDATES[task]:
        model = fit(task, name, folds["train"], folds["calibration"], config["seed"])
        fitted[name] = model
        scored[name] = predictions(model, folds["validation"])
        estimate = scored[name]["prediction"].to_numpy()
        if task == "value":
            validation[name] = {"mae": float(mean_absolute_error(observed, estimate))}
        else:
            validation[name] = {
                "pr_auc": float(average_precision_score(observed, estimate)),
                "brier": float(brier_score_loss(observed, estimate)),
            }

    if task == "value":
        winner = min(validation, key=lambda model: (validation[model]["mae"], model))
        hurdle = config["validation_selection"]["value_margin_hurdle"]
    else:
        winner = min(
            validation,
            key=lambda model: (-validation[model]["pr_auc"], validation[model]["brier"], model),
        )
        hurdle = config["validation_selection"][f"{task}_positive_hurdle"]

    frame = scored[winner]
    rate_trials = []
    for rate in config["capacity_rates"]:
        chosen = ranked(frame, "prediction", rate).filter(pl.col("selected"))
        surplus = float(chosen["target"].sum() - hurdle * chosen.height)
        rate_trials.append({"rate": rate, "slots": chosen.height, "validation_surplus": surplus})
    capacity = max(rate_trials, key=lambda row: (row["validation_surplus"], -row["rate"]))["rate"]

    threshold = None
    if task != "value":
        estimate = frame["prediction"].to_numpy()
        # The threshold is a classification diagnostic. Operating lists use monthly capacity.
        thresholds = [
            (step / 100, f1_score(observed, estimate >= step / 100, zero_division=0))
            for step in range(1, 100)
        ]
        threshold, _ = max(thresholds, key=lambda item: (item[1], item[0]))

    return fitted[winner], {
        "model": winner,
        "candidates": validation,
        "capacity_rate": capacity,
        "capacity_trials": rate_trials,
        "classification_threshold": threshold,
    }
