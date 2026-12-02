# Architecture and interfaces

| Boundary | Contract and failure handling |
| --- | --- |
| Generation → event bundle | Polars `Date` columns for event and availability, table-local integer event IDs, stable fictional entity IDs. The input reader verifies schemas, row counts, logical and file hashes, foreign IDs, duplicates, delays, transitions and signed ledger conventions. An invalid bundle fails before scoring. |
| Event bundle → snapshots | Polars filters on both clocks and emits one record per eligible task, month and entity. Lead entities occur once. Only task-specific feature allowlists reach the model. |
| Snapshots → locked evidence | Mature targets enter purged train, calibration, validation and test folds. Train fits the estimator, calibration estimates a probability sigmoid or value offset, validation locks model, threshold and capacity, and test measures those choices. A separate account holdback reruns the same procedure. |
| Models → batch scores | The batch command loads the versioned model from the original code and runtime. It checks the source, runtime, model file digest, input calendar and decision dates. Output includes three typed Parquet files and a manifest with eligibility, dates, counts and file digests. |
| Batch scores → dashboard | The dashboard verifies the score contract and evaluation version. It reads completed JSON and Parquet and uses the same ranking and policy code as the evaluation. A bad or absent bundle produces an error in the UI. |

`artifacts/inputs/` holds the event bundle. `artifacts/models/<version>/` contains the three fitted models, evaluation and model manifest. The model version fingerprints the resolved configuration, logical input data, pipeline source and runtime. `artifacts/scores/<version>/` contains the scoring contract. Its identity also includes the scoring input and requested months. Paths are relative to the run summary.

Each score row carries task, decision month and date, fictional entity ID, segment, prediction, rule score, model name, model version and score version. Probability fields use the unit interval. The value field uses nominal simulated dollars. Labels and future outcome information stay in evaluation. Score validation rejects nulls, non-finite scores, duplicate keys and mixed versions.

Publication stages files under the destination parent and renames a complete directory into place. A rerun verifies an existing immutable version. The demo updates its summary atomically after validating all score files. A failed stage exits with an error before publishing a new summary. A previously completed summary remains readable and points to its own versions.

The pipeline is a local CPU batch application. Event clocks, a feature allowlist, and the score schema are independent of Streamlit. The dashboard adjusts ranking and scenario inputs without refitting models or writing files.
