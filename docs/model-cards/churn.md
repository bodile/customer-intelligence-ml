# Churn risk model card

**Intended use.** Surface fictional active accounts for retention triage at month-end. A known subscription start and absence of a known effective cancellation define eligibility. The target is an effective cancellation in the next 60 days.

**Inputs.** Acquisition context, tenure, trailing 30-day and 90-day workspace actions and support requests, and trailing 90-day contribution margin and refunds. The rule prioritises recent support requests adjusted for actions.

**Estimator.** Logistic regression selected over LightGBM on validation average precision, with a calibration-fold sigmoid. The validation-selected F1 threshold is 0.09. The selected review capacity is 10%, the smallest tested budget. Every tested budget fell short of the validation hurdle.

**Evidence.** On 16,077 account-months, prevalence was 5.63%, average precision was 0.089, and Brier was 0.0531. The 95% entity bootstrap interval for average precision was 0.076–0.102. The rule found 172 cancellations compared with 167 for the model at 1,615 selections. The account-disjoint refit gave average precision of 0.094 on its held-out slice.

**Limitations.** Repeated accounts have overlapping follow-up periods and can occur across time folds. Reporting delays occasionally leave effectively cancelled accounts in an eligible cohort. The score estimates cancellation risk. Retention sensitivity assumes a save fraction and margin at risk. Before adopting a replacement rule, test both shortlists and estimate incremental saves.

[Full evaluation](../evaluation.md) · [Retention assumptions](../commercial-assumptions.md)
