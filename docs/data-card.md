# Synthetic event data

The simulator creates 78 calendar months from January 2018 through June 2024. The full profile acquires 100 leads each month. The CI profile acquires 28. Both use the same generator, eligibility definitions, model families and batch contract, with different profile sizes and bootstrap budgets.

`configs/demo.yaml` contains the seed, calendar, windows, delay buffer, capacity options and scenario grid. The generated `generation-manifest.json` records the resolved configuration, generator version, simulation cutoff, schemas, row counts, delayed records and SHA-256 fingerprints of logical rows and Parquet files. Follow `paths.inputs` from the demo summary.

| Full-profile event table | Rows | Reported after event day | Available after June 30, 2024 |
| --- | ---: | ---: | ---: |
| Acquisition | 7,800 | 5,130 | 0 |
| Engagement | 84,937 | 25,566 | 30 |
| Subscription | 5,434 | 771 | 3 |
| Billing | 127,169 | 38,167 | 52 |

Every record and identifier is generated locally. A synthetic entity keeps one ID from acquisition through its single subscription lifecycle. Channels, segments, packages and economics were invented for this project. The generator uses latent propensity and account health to create signal and noise. The event schemas exclude those values, and the models use explicit allowlists of observable context, activity and billing features. The simulator contains no reactivation, plan migration, external benchmarking, or intervention.

## Clock and eligibility

- Dates represent end-of-day decision and reporting times in one simulated calendar.
- Leads enter during the first five days of the month. Acquisition arrives within two days. The common day-eight intake gate scores an observed lead once with its visible trial activity. Signups start after the gate. The generator also allows later signups outside the 30-day label.
- Churn and value score accounts whose start is known and whose effective cancellation is unknown at month-end. Delayed cancellations can temporarily keep an effectively closed account eligible. The audit quantifies those rows using subsequent event visibility.
- Both `event_at` and `available_at` must be on or before the snapshot for a record to affect a score. Account activity and billing use trailing 30-day or 90-day windows. Delays range from zero to 30 days. Pending reports from late in the simulation are retained for audit and excluded from point-in-time queries.

## Labels and censoring

A label window starts the day after a decision and includes its final day. Lead conversion is an effective subscription start by day 30. Churn is an effective cancellation by day 60. Value sums charges less refunds and variable direct costs booked over the next twelve calendar months. Months with no ledger activity contribute zero. A refund books on its own event date. Value can be negative, and the simulator charges on each active billing period's opening date.

The global availability cutoff must cover the last day of the horizon plus the complete 30-day reporting buffer. Even already observed positives remain censored until the full window matures. Immature outcomes remain null, including the latest operating decisions. An earlier fold drops any row whose maturity date reaches the next fold’s first decision date.

The maturity rule assumes complete reporting within the bound. A real feed with outages, corrections beyond 30 days or incomplete refunds would require a data-quality gate and revised evaluation.
