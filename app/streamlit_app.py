"""Read-only local dashboard backed by the batch-scoring contract."""

import os
from math import ceil
from pathlib import Path

import polars as pl
import streamlit as st

from customer_ml.artifacts import digest, read_json
from customer_ml.policy import economics, selected_pair, sensitivity
from customer_ml.score import load_score_bundle

NAMES = {"lead": "Lead conversion", "churn": "Churn risk", "value": "Customer value"}
RULES = {
    "lead": "Trial actions plus half the number of trial requests",
    "churn": "30-day support requests minus 0.3 times 30-day workspace actions",
    "value": "Observed contribution margin in the preceding 90 days",
}
SCORE_LABELS = {
    "lead": "30-day conversion probability",
    "churn": "60-day cancellation risk",
    "value": "Forecast 12-month margin",
}


def money(value: float, decimals: int = 2) -> str:
    symbol = "−$" if value < 0 else "$"
    return f"{symbol}{abs(value):,.{decimals}f}"


@st.cache_data(show_spinner=False)
def load_run(summary_path: Path, summary_bytes: bytes):
    summary = read_json(summary_path)
    if summary_path.read_bytes() != summary_bytes or summary["status"] != "complete":
        raise ValueError("The run summary changed during read. Refresh to try again.")
    directory = summary_path.parent
    scores, manifest = load_score_bundle(directory / summary["paths"]["scores"])
    evaluation_path = directory / summary["paths"]["evaluation"]
    model_info = read_json(directory / summary["paths"]["model"] / "model-manifest.json")
    if (
        digest(evaluation_path.read_bytes()) != model_info["evaluation_sha256"]
        or manifest["model_version"] != summary["model_version"]
        or model_info["model_version"] != summary["model_version"]
        or manifest["score_version"] != summary["score_version"]
    ):
        raise ValueError("Run, score and evaluation versions disagree")
    return summary, scores, manifest, read_json(evaluation_path)


def data_table(rows, hide_index=True):
    st.dataframe(rows, hide_index=hide_index, width="stretch")


def scenario(task, chosen, ranges):
    st.subheader("Outreach economics")
    if task == "lead":
        effect_label = "Incremental conversion probability (%)"
        margin_label = "Margin per incremental conversion"
        st.caption("Assumed incremental conversion × margin per conversion − contact cost.")
    else:
        effect_label = "Share of otherwise-cancelling accounts saved (%)"
        margin_label = "Margin at risk per cancellation"
        st.caption(
            "Predicted cancellation risk × assumed save fraction × margin at risk − contact cost."
        )
    left, middle, right = st.columns(3)
    effect = left.number_input(
        effect_label, 0.0, 100.0, float(ranges["effect"][1] * 100), step=0.5, key=f"{task}-effect"
    )
    margin = middle.number_input(
        margin_label,
        min_value=0.0,
        value=float(ranges["margin"][1]),
        step=5.0,
        key=f"{task}-margin",
    )
    cost = right.number_input(
        "Cost per contact",
        min_value=0.0,
        value=float(ranges["contact_cost"][1]),
        step=1.0,
        key=f"{task}-cost",
    )
    rows = []
    for name, frame in chosen.items():
        result = economics(task, frame, effect / 100, margin, cost)
        low, high = sensitivity(task, frame, ranges)
        threshold = result["break_even_effect"]
        rows.append(
            {
                "Ranking": name,
                "Contacts": result["contacts"],
                "Net scenario": money(result["net"]),
                "Break-even effect": f"{threshold:.1%}" if threshold is not None else "Undefined",
                "Low net": money(low),
                "High net": money(high),
            }
        )
    data_table(rows)
    effects, margins, costs = (ranges[key] for key in ("effect", "margin", "contact_cost"))
    st.caption(
        f"Range uses the configured scenario grid. Effect {effects[0]:.1%}–{effects[-1]:.1%}, "
        f"margin {margins[0]:g}–{margins[-1]:g} dollars, "
        f"cost {costs[0]:g}–{costs[-1]:g} dollars. "
        "Effects are assumptions. A break-even effect above 100% is infeasible."
    )
    if task == "lead":
        st.caption(
            "A common conversion uplift gives both equal-capacity lists the same modeled "
            "economics. The historical ranking comparison measures observed conversion."
        )
    else:
        st.caption(
            "Both lists use each selected account’s calibrated cancellation risk "
            "to estimate exposure."
        )


def operations(task, cohort, slots, ranges):
    chosen = selected_pair(cohort, slots)
    overlap = set(chosen["Model"]["entity_id"]).intersection(chosen["Rule"]["entity_id"])
    st.caption(
        f"Business rule · {RULES[task]}. Both lists fill the same slots. "
        f"{len(overlap):,} selections overlap."
    )
    if task == "value":
        st.subheader("Margin represented by the selected accounts")
        columns = st.columns(2)
        for column, (name, frame) in zip(columns, chosen.items(), strict=True):
            column.metric(f"{name} · forecast margin", money(frame["prediction"].sum(), 0))
        st.caption(
            "These are forecasts of contribution margin represented by each shortlist. "
            "Use the locked-test tab for observed margin comparisons."
        )
    else:
        scenario(task, chosen, ranges)
    st.subheader("Selected accounts" if task != "lead" else "Selected leads")
    for section, (name, frame) in zip(st.tabs(list(chosen)), chosen.items(), strict=True):
        with section:
            config = {
                SCORE_LABELS[task]: st.column_config.NumberColumn(
                    format="dollar" if task == "value" else "percent"
                )
            }
            st.dataframe(
                frame.select("rank", "entity_id", "segment", "prediction", "rule_score").rename(
                    {
                        "rank": "Rank",
                        "entity_id": "Fictional ID",
                        "segment": "Segment",
                        "prediction": SCORE_LABELS[task],
                        "rule_score": "Rule score",
                    }
                ),
                column_config=config,
                hide_index=True,
                width="stretch",
            )


def locked_test(task, report):
    test = report["locked_test"]
    sel = report["selection"]
    metrics = test["metrics"]
    dates = report["cohort_audit"]["folds"]["test"]["months"]
    st.caption(
        f"Months {dates[0]}–{dates[1]} · {test['rows']:,} decisions · "
        f"{test['entities']:,} distinct entities · locked capacity {sel['capacity_rate']:.0%}"
    )
    columns = st.columns(3)
    if task == "value":
        columns[0].metric("Mean absolute error", money(metrics["mae"]))
        columns[1].metric("Signed bias", money(metrics["bias"]))
    else:
        columns[0].metric("PR-AUC (average precision)", f"{metrics['pr_auc']:.3f}")
        columns[1].metric("Outcome prevalence", f"{metrics['prevalence']:.1%}")
        columns[2].metric("Brier score", f"{metrics['brier']:.4f}")
    st.subheader("Observed ranking at equal monthly capacity")
    data_table(
        [{"Ranking": label, **test["rankings"][label.lower()]} for label in ("Model", "Rule")]
    )
    with st.expander("Observed monthly comparison"):
        data_table(test["rankings"]["monthly"])
    st.subheader("Predicted and observed by score decile")
    st.line_chart(
        pl.DataFrame(test["deciles"]),
        x="decile",
        y=["observed", "predicted"],
        x_label="Predicted decile",
        y_label="Contribution margin" if task == "value" else "Probability",
    )
    with st.expander("Calibration, uncertainty and model diagnostics"):
        data_table(test["deciles"])
        st.markdown("**95% entity bootstrap intervals**")
        data_table(
            [{"Metric": metric, **interval} for metric, interval in test["bootstrap_95"].items()]
        )
        st.markdown("**Segment results**")
        data_table(test["segments"])
        st.markdown("**Grouped feature permutation**")
        data_table(test["permutation"])
        st.markdown("**Candidate results on validation**")
        data_table([{"Model": name, **stats} for name, stats in sel["candidates"].items()])
        if sel["classification_threshold"] is not None:
            st.caption(
                f"Validation F1 selected threshold {sel['classification_threshold']:.0%}. "
                f"Locked-test F1 is {metrics['f1_at_locked_threshold']:.3f}."
            )
        st.markdown("**Fold and maturity audit**")
        audit = report["cohort_audit"]
        data_table([{"Fold": name, **counts} for name, counts in audit["folds"].items()])
        st.caption(f"Immature snapshots across the full simulation · {audit['immature_all']:,}.")
        if "stale_cancellation_test" in audit:
            st.caption(
                f"{audit['stale_cancellation_test']:,} locked-test snapshots had an effective "
                "cancellation that was still unreported at scoring."
            )
        st.markdown("**Shared entities across folds**")
        data_table([{"Later fold": name, **row} for name, row in audit["overlap"].items()])
        st.markdown("**Account-disjoint sensitivity**")
        disjoint = report["account_disjoint"]
        st.caption(
            f"{disjoint['entities']:,} entities · {disjoint['rows']:,} decisions · "
            f"{disjoint['overlap_with_fitting_folds']} with earlier-fold overlap."
        )
        data_table(
            [
                {"Fit": "Disjoint refit", **disjoint["disjoint_refit"]},
                {"Fit": "Primary on same slice", **disjoint["primary_on_same_slice"]},
            ]
        )


def main():
    st.set_page_config(page_title="Subscription decisions", page_icon="📊", layout="wide")
    st.title("Subscription decisions")
    st.caption("Fictional workspace subscriptions · synthetic data and economics")
    summary_path = Path(os.environ.get("CUSTOMER_ML_SUMMARY", "artifacts/run-summary.json"))
    try:
        summary, scores, manifest, reports = load_run(summary_path, summary_path.read_bytes())
    except (OSError, KeyError, ValueError, pl.exceptions.PolarsError) as error:
        st.error(f"Could not load a complete scoring run. Run `make demo` locally. {error}")
        return
    with st.sidebar:
        task = st.radio("Scoring task", list(NAMES), format_func=NAMES.get, key="task")
        metadata = manifest["tasks"][task]
        cohorts = {row["score_date"]: row for row in metadata["cohorts"]}
        score_date = st.selectbox(
            "Decision date", sorted(cohorts, reverse=True), key=f"{task}-date"
        )
        selected = cohorts[score_date]
        frame = scores[task].filter(pl.col("month") == selected["month"])
        default_rate = reports[task]["selection"]["capacity_rate"]
        default_slots = ceil(round(frame.height * default_rate, 12))
        slots = st.number_input(
            "Slots this month",
            min_value=0,
            max_value=frame.height,
            value=default_slots,
            step=1,
            key=f"{task}-{score_date}-slots",
        )
        st.caption(f"Validation default · {default_rate:.0%} of eligible entities")

    st.header(NAMES[task])
    first, second, third = st.columns(3)
    first.metric("Eligible", f"{frame.height:,}")
    second.metric("Score date", score_date)
    third.metric("Selected per ranking", f"{slots:,}")
    st.caption(metadata["eligibility"])
    st.caption(
        f"Model {metadata['model']} · {manifest['model_version']} · "
        f"Score artifact {manifest['score_version']} · Data through "
        f"{summary['availability_cutoff']}"
    )
    decision, evidence = st.tabs(["Decision", "Locked test"])
    with decision:
        operations(task, frame, slots, summary["resolved_config"]["policy"].get(task))
    with evidence:
        locked_test(task, reports[task])


main()
