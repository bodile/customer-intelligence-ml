"""Grouped held-out permutation by decision month."""

import numpy as np
import polars as pl

from customer_ml.evaluate import predictive_metrics
from customer_ml.features import CATEGORIES

GROUPS = {
    "lead": {
        "acquisition context": CATEGORIES,
        "lead age": ["lead_age_days"],
        "trial activity": ["trial_actions", "trial_requests"],
    },
    "account": {
        "acquisition context": CATEGORIES,
        "tenure": ["tenure_days"],
        "workspace activity": ["actions_30", "actions_90", "requests_30", "requests_90"],
        "billing history": ["margin_90", "refunds_90"],
    },
}


def grouped_permutation(model, scored: pl.DataFrame, seed: int) -> list[dict]:
    task = model.task
    rng = np.random.default_rng(seed)
    groups = GROUPS["lead" if task == "lead" else "account"]
    months = scored["month"].to_numpy()
    blocks = [np.flatnonzero(months == month) for month in np.unique(months)]
    actual = scored["target"].to_numpy()
    metric = "mae" if task == "value" else "pr_auc"
    original = predictive_metrics(task, actual, scored["prediction"].to_numpy())[metric]
    if original is None:
        return []
    rows = []
    for group, columns in groups.items():
        deltas = []
        for _ in range(5):
            shuffled = np.arange(scored.height)
            for block in blocks:
                shuffled[block] = rng.permutation(block)
            permuted = scored.with_columns([scored[column].gather(shuffled) for column in columns])
            result = predictive_metrics(task, actual, model.predict(permuted))[metric]
            deltas.append(result - original if task == "value" else original - result)
        rows.append(
            {
                "feature_group": group,
                "metric": metric,
                "mean_degradation": float(np.mean(deltas)),
                "repeats": len(deltas),
            }
        )
    return sorted(rows, key=lambda row: -row["mean_degradation"])
