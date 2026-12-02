import polars as pl
import pytest

from customer_ml.evaluate import ranking_evidence
from customer_ml.policy import economics, ranked, selected_pair, sensitivity


@pytest.fixture
def cohort():
    return pl.DataFrame(
        {
            "month": [10, 10, 11, 10, 11],
            "entity_id": ["B", "A", "A", "C", "D"],
            "prediction": [0.6, 0.6, 0.4, 0.1, 0.2],
            "rule_score": [0.0, 0.0, 0.0, 1.0, 1.0],
            "target": [0.0, 1.0, 1.0, 0.0, 0.0],
        }
    )


def test_monthly_capacity_and_deterministic_ties(cohort):
    chosen = selected_pair(cohort, 1)
    assert chosen["Model"]["entity_id"].to_list() == ["A", "A"]
    assert chosen["Rule"]["entity_id"].to_list() == ["C", "D"]
    for capacity, totals in [(0, 0), (1, 2), (0.50, 3), (10, 5)]:
        pair = selected_pair(cohort, capacity)
        assert pair["Model"].height == pair["Rule"].height == totals
        assert (
            pair["Model"]
            .group_by("month")
            .len()
            .sort("month")
            .equals(pair["Rule"].group_by("month").len().sort("month"))
        )
    assert ranked(cohort, "prediction", 1).equals(ranked(cohort.reverse(), "prediction", 1))


def test_equal_capacity_metrics_and_policy_arithmetic(cohort):
    test = ranking_evidence("churn", cohort, 1)
    assert test["model"]["precision"] == 1
    assert test["model"]["lift"] == 2.5
    assert test["rule"]["precision"] == 0
    chosen = selected_pair(cohort, 1)
    lead = economics("lead", chosen["Model"], 0.05, 100, 4)
    assert lead == economics("lead", chosen["Rule"], 0.05, 100, 4)
    assert lead == {"net": 2.0, "contacts": 2, "break_even_effect": 0.04}
    risk = economics("churn", chosen["Model"], 0.2, 100, 4)
    assert risk == {"net": 12.0, "contacts": 2, "break_even_effect": 0.08}
    rule = economics("churn", chosen["Rule"], 0.2, 100, 4)
    assert rule["net"] == pytest.approx(-2.0)
    assert economics("churn", cohort.head(0), 0.1, 100, 4)["break_even_effect"] is None
    assert sensitivity(
        "churn",
        chosen["Model"],
        {"effect": [0.1, 0.2], "margin": [50, 100], "contact_cost": [4, 8]},
    ) == (-11.0, 12.0)
