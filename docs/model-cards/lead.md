# Lead conversion model card

**Intended use.** Prioritise a fictional monthly lead intake for human outreach review. The eligible lead has a visible acquisition this month and no known subscription start at the gate. The target is a subscription start in the following 30 days.

**Inputs.** Observed acquisition channel, segment, intended plan, lead age, and visible trial actions and requests. The rule uses trial actions plus half the number of trial requests.

**Estimator.** A main-effects logistic model selected over a limited LightGBM classifier on validation average precision. The logit receives a separate-fold sigmoid. Validation selects 30% capacity and an F1 threshold of 0.26. The operating list uses capacity.

**Evidence.** On 1,600 held-out leads, prevalence was 33.0%, average precision was 0.518, and Brier was 0.205. At 480 total selections, model precision was 49.58% and rule precision was 48.96%. The entity bootstrap interval for average precision was 0.476–0.560. The disjoint analysis used 396 leads and gave average precision of 0.497.

**Limitations.** The gate and controlled signup calendar simplify real intake. Visible trial activity can omit delayed touches, and the scoring regime assumes a single acquisition. Conversion likelihood measures propensity. Contact uplift, eligibility rules from real channels, and behaviour outside the synthetic calendar need separate evidence.

[Full evaluation](../evaluation.md) · [Outreach assumptions](../commercial-assumptions.md)
