# Customer value model card

**Intended use.** Rank known-active fictional accounts for operational review based on the next twelve calendar months of realised contribution margin.

**Inputs and target.** The selected model uses plan and segment. The boosted challenger receives the observable account snapshot features used for churn. The target sums charges less refunds and variable direct costs in the forward window. Inactive months without ledger entries contribute zero.

**Estimator.** The plan-and-segment mean won on validation MAE. Groups with fewer than 12 training snapshots use the overall training mean. A calibration-fold additive offset corrects the average residual. Validation locks 30% monthly review capacity. The rule ranks trailing 90-day observed margin.

**Evidence.** Across 3,873 account-months, MAE was $128.42 and signed bias was −$36.43. The 95% entity bootstrap interval for MAE was $120.21–$135.34. At 1,164 selections, mean observed horizon margin was $864.35 for the model and $848.93 for the rule. The largest disclosed segment error was for shared studios. Account-disjoint MAE was $125.16 on 1,036 rows.

**Limitations.** Cohort means tie many scores and use entity ID for a stable order within ties. The early training window is small. A single calibration offset leaves higher-value deciles underpredicted. Account-month forecasts repeat and their horizons overlap. Use them for prioritisation with an error range. Budgeting and intervention decisions require validation in the intended environment.

[Full evaluation and value deciles](../evaluation.md) · [Value assumptions](../commercial-assumptions.md)
