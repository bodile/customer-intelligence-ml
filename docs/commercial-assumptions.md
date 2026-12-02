# Commercial assumptions

The model and rule are ranked independently within each decision month. Both get the same capacity and break ties by ascending fictional ID. Capacity is a specified number of slots or the ceiling of a configured fraction of the eligible cohort. The dashboard accepts zero slots. The normal maximum is the eligible population.

## Validation and the operating decision

Default rates are selected from 10%, 20% and 30% on validation. For the chosen classification model, the capacity criterion is the number of observed positives less a hurdle per slot, 0.32 for lead and 0.12 for churn. For value it is selected observed margin less $220 per slot. The hurdle is a synthetic workload or opportunity proxy. The churn result favoured the smallest configured rate and every configured rate had negative validation surplus. That 10% rate serves as a review budget in the demo. A decision to contact needs an economic case.

The conversion and churn probability thresholds maximise F1 on validation. They are reported as classification diagnostics. Operational lists fill the chosen capacity by rank.

## Outreach economics

| Task | Per-contact scenario | Effect grid | Margin grid | Cost grid |
| --- | --- | --- | --- | --- |
| Lead | Incremental conversion probability × margin per incremental conversion − contact cost | 1.5%, 4.5%, 8.0% | $95, $155, $230 | $3, $5, $8 |
| Churn | Calibrated 60-day cancellation risk × share of would-be cancellations saved × margin at risk − contact cost | 8%, 20%, 35% | $120, $215, $360 | $3, $6, $10 |

For lead, break-even uplift is cost divided by margin. A constant effect gives identical scenario economics for equal-size model and rule lists. Their held-out conversion counts can still differ. The user can set the [marginal effect inputs](../configs/demo.yaml) to explore the economics of a trial.

For churn, both lists use the same calibrated risk estimates for their selected accounts. Break-even save fraction is total cost divided by margin at risk times the sum of those risks. Risk estimates are predictive and cannot identify who would respond to an intervention. Zero exposure or margin makes break-even undefined. A fraction above one lies outside the feasible set.

The range shows the minimum and maximum across the Cartesian product of the listed grid. The edited dashboard inputs give a separate point scenario. The grid describes assumptions, with no sampling or confidence interpretation. For the latest lead cohort at 30 slots, the range is −$197.25 to $462.00 for either list. For churn at 116 slots, the model range is approximately −$1,001 to $1,737 and the rule range is −$1,013 to $1,577. Those swings can dominate any apparent ranking advantage.

## Value prioritisation

Value ranks account-months by forecast cumulative contribution margin. The rule ranks them by recent realised margin. Score sums describe the accounts selected for review. The underlying future contribution can occur without action. Repeated month-end snapshots can cover the same future revenue, so totals across decisions are evaluation aggregates and should never enter a revenue forecast. Costs of outreach, fixed overhead, discounting and capacity COGS beyond the simulated ledger are outside this task.

All figures and effects are fictional. Test outcomes describe the prior simulated behaviour. Quantifying intervention effects would require a randomised or otherwise defensible causal design, including rules on repeated contacts.
