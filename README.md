# Customer intelligence ML

A local portfolio project for a fictional collaborative workspace subscription. It ranks new leads for outreach, flags active subscriptions for retention triage, and forecasts twelve months of contribution margin. The Streamlit dashboard compares a model and a hand-written rule at the same monthly capacity.

## Run locally

Use Python 3.12 and uv 0.9.26. On macOS, install `libomp` if LightGBM cannot find it (`brew install libomp`).

```sh
uv sync --locked --python 3.12
make demo
make check
make dashboard
```

Dependency installation uses the public package index unless the cache already contains the locked packages. The Make targets run with uv offline and skip dependency synchronisation. `make check` lints, runs the test suite, then executes the smaller end-to-end profile. Everything runs on CPU. The dashboard launcher disables Streamlit usage statistics.

`make demo` prints the absolute path to `artifacts/run-summary.json`. The summary records completion, runtime, configuration and source fingerprints, input data hashes, measured results, and the paths to the generated evidence. Data and scores are recreated locally from the seed.

```mermaid
flowchart LR
    G[Seeded event generator] --> E[Typed Polars event tables]
    E --> S[Point-in-time eligible snapshots]
    S --> T[Mature labels and purged time folds]
    T --> M[Candidate fitting and calibration]
    M --> V[Validation choices and locked-test evidence]
    M --> B[Versioned batch scores]
    S --> B
    B --> D[Streamlit decision dashboard]
    V --> D
```

## Walk through three decisions

Open **Decision** and choose the latest date. The sidebar starts at the capacity selected on validation. In this seeded run the dates are in June 2024.

| Task | Monthly cohort | Decision at default capacity |
| --- | --- | --- |
| Lead conversion | 100 leads on June 8 | Review the 30-lead shortlist. With a 4.5 percentage-point conversion uplift, $155 margin and $5 contact cost, either list has $59.25 in modelled net value. Break-even uplift is 3.23 points. Use a randomised comparison to measure uplift before increasing spend. |
| Churn risk | 1,155 accounts on June 30 | Review 116 accounts per list. The model list breaks even at a 19.56% save fraction at $215 of assumed margin and $6 per contact. The rule found more cancellations in the locked test, so keep it as the comparator in any pilot. |
| Customer value | 1,155 accounts on June 30 | Review the 347 model-ranked accounts for account planning. Their forecast margin is $274,105 versus $264,907 for the rule list. Check the decile and segment errors before using forecasts for budgeting. |

Open **Locked test** for observed outcomes and model diagnostics. PR-AUC is reported as average precision.

| Task | Selected model | Locked-test performance | Observed model vs rule at equal capacity |
| --- | --- | --- | --- |
| Lead | Logistic | PR-AUC 0.518, prevalence 33.0%, Brier 0.205 | 238 vs 235 conversions in 480 lead selections |
| Churn | Logistic | PR-AUC 0.089, prevalence 5.63%, Brier 0.0531 | 167 vs 172 cancellations in 1,615 account selections |
| Value | Cohort mean | MAE $128.42, signed bias −$36.43 | $864.35 vs $848.93 realised margin per selected account-month across 1,164 selections |

These results describe a single simulated ledger. The churn result supports caution about replacing the rule. The value results show underprediction, and repeated account-month forecasts overlap. Scenario economics depend on assumed treatment effects and costs.

## Run a batch

The integrated demo uses the same generation, training and scoring functions as the separate commands. Each command prints its output path. The example captures the model directory from training for reuse.

```sh
uv run --offline --no-sync customer-ml generate --output artifacts/generated
model_dir=$(uv run --offline --no-sync customer-ml train --input artifacts/generated)
uv run --offline --no-sync customer-ml evaluate --model "$model_dir"
uv run --offline --no-sync customer-ml score --model "$model_dir" \
  --input artifacts/generated --months 76 77 78 --output artifacts/rescored
```

`evaluate` reads the existing locked result. `score` consumes a compatible local event bundle and rejects scoring dates at or before model validation-label maturity. The dashboard reads the score bundle referenced by `CUSTOMER_ML_SUMMARY` or the default demo summary. It uses Parquet and JSON.

## Evidence and project notes

- [Data card and generation manifest](docs/data-card.md)
- [Measured evaluation, calibration and overlap](docs/evaluation.md)
- [Commercial assumptions and sensitivity](docs/commercial-assumptions.md)
- Model cards for [lead conversion](docs/model-cards/lead.md), [churn risk](docs/model-cards/churn.md), and [customer value](docs/model-cards/value.md)
- [Architecture and local score contract](docs/architecture.md)
- [Contributing and seeded reproducibility](CONTRIBUTING.md)
- [Security](SECURITY.md) and [proposed MIT licence](LICENSE)

The MIT licence is proposed. The owner can fill in the copyright holder before distribution.

Survival modelling, SHAP, CRM integration, and live treatment-effect experiments are follow-on work.
