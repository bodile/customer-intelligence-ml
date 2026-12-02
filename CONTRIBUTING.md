# Contributing

Use Python 3.12 and uv 0.9.26. Sync with `uv sync --locked --python 3.12`, then run `make check`. Keep changes local and bring their tests with them when label windows, reporting clocks, or score schemas change. Update the lockfile with uv when editing dependencies.

Use original synthetic fixtures. Keep generated data, models and reports under `artifacts/`. Commit compact evidence in `docs/`. A temporal change should state its impact on eligibility, labels and split purging. Make model or policy choices on validation and describe the locked test results separately.

## Check a seeded repeat

Run the README setup and `make demo` in two clean checkouts of the same revision and Python patch version. Run `make check` in either checkout. When packages are already cached, set `UV_OFFLINE=1` for the setup as well. A shared `UV_CACHE_DIR` can reuse the same package cache.

```sh
uv run --offline --no-sync customer-ml compare \
  /path/to/first/artifacts/run-summary.json /path/to/second/artifacts/run-summary.json
```

The check requires exact configuration, logical data and source hashes, runtime metadata, artifact versions, cohort keys, dates and counts. Prediction floats, metric floats and scenario totals use absolute tolerance `1e-8` or relative tolerance `1e-10`. Elapsed time is recorded per run and varies. Cross-platform or cross-version byte identity is outside the repeatability claim.

The CI workflow installs the lockfile first. It then runs the checks as the runner user inside an isolated Linux network namespace with an empty inherited credential environment. The dashboard integration test uses Streamlit’s AppTest on a CI-profile score bundle produced by the batch pipeline.
