# Measured evaluation

Full profile, seed 712903, data available through 30 June 2024. This report is rounded from the initial seeded evaluation. The run summary points to the exact `evaluation.json` with monthly outcomes, score deciles, segment diagnostics, grouped permutation and uncertainty. All outcomes are synthetic.

## Chronological folds

Intervals show indexed decision months. Counts show mature rows retained after purging.

| Task | Train | Calibration | Validation | Locked test |
| --- | --- | --- | --- | --- |
| Lead | 1–28 · 2,700 | 29–38 · 1,000 | 42–52 · 1,100 | 57–72 · 1,600 |
| Churn | 5–27 · 10,277 | 29–38 · 7,235 | 43–52 · 9,889 | 57–72 · 16,077 |
| Value | 7–9 · 814 | 24–28 · 3,421 | 43–46 · 3,748 | 61–64 · 3,873 |

The pipeline purged 100 lead rows and 693 churn rows from training. The value windows have sufficient gaps without any additional purge. There were 200 immature lead, 3,459 immature churn and 14,194 immature value snapshots across all decision months, with zero immature rows inside the specified fold windows. Delayed cancellations affected 111 eligible snapshots in the full account cohort, including 15 churn and 5 value locked-test rows in their respective windows.

## Validation selection

| Task | Candidate | Validation PR-AUC | Brier | MAE | Selected |
| --- | --- | ---: | ---: | ---: | --- |
| Lead | Logistic | 0.6134 | 0.2022 | — | Yes |
| Lead | LightGBM | 0.6072 | 0.2055 | — | |
| Churn | Logistic | 0.0927 | 0.0551 | — | Yes |
| Churn | LightGBM | 0.0825 | 0.0555 | — | |
| Value | Plan/segment mean | — | — | $115.96 | Yes |
| Value | LightGBM | — | — | $121.47 | |

All probability models use a sigmoid fitted on calibration after training. The value estimators receive a calibration-fold additive offset. PR-AUC is average precision. The validation-selected F1 thresholds are 0.26 for lead and 0.09 for churn.

## Locked classification test

| Task | Rows | Prevalence | PR-AUC | 95% bootstrap PR-AUC | Brier | F1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Lead | 1,600 | 0.3300 | 0.5182 | 0.4762–0.5598 | 0.2047 | 0.5381 |
| Churn | 16,077 | 0.0563 | 0.0886 | 0.0763–0.1017 | 0.0531 | 0.1427 |

| Task | Rate per month | Slots across test | Model positives | Rule positives | Model precision / lift | Rule precision / lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lead | 30% | 480 | 238 | 235 | 49.58% / 1.503× | 48.96% / 1.484× |
| Churn | 10% | 1,615 | 167 | 172 | 10.34% / 1.837× | 10.65% / 1.892× |

Lift divides shortlist precision by pooled cohort prevalence. The trial-activity rule was close to the fitted lead list. The churn rule gave higher observed precision in the capacity range selected on validation. These are descriptive leaderboard differences from one simulation.

## Locked value test

MAE was **$128.42** on 3,873 account-months, with a 95% entity bootstrap interval of **$120.21 to $135.34**. Mean predicted minus observed margin was **−$36.43** with an interval of **−$47.65 to −$23.20**. At the locked 30% monthly rate, both lists contain 1,164 account-months. The model list covers $1,006,104.84 of observed horizon margin ($864.35 per slot). The rule list covers $988,160.33 ($848.93 per slot). Account horizons overlap across months.

| Predicted decile | Rows | Mean prediction | Mean observed margin |
| ---: | ---: | ---: | ---: |
| 1 | 388 | $137.94 | $151.82 |
| 2 | 387 | $137.94 | $153.47 |
| 3 | 387 | $137.94 | $158.16 |
| 4 | 388 | $183.38 | $186.36 |
| 5 | 387 | $398.51 | $451.48 |
| 6 | 387 | $427.79 | $433.21 |
| 7 | 388 | $428.70 | $449.70 |
| 8 | 387 | $586.44 | $694.51 |
| 9 | 387 | $869.41 | $958.19 |
| 10 | 387 | $913.30 | $948.91 |

The model gives identical scores to accounts with the same plan and segment. Decile boundaries break ties by month and ID. Observed differences between tied groups are sampling variation. Segment MAE ranged from $66.90 for 1,526 solo-desk snapshots to $220.88 for 831 shared-studio snapshots. The upper deciles show material underprediction.

## Repeat entities and sensitivity

| Task | Unique test entities | Also in train | Also in calibration | Also in validation | Disjoint test entities / rows | Primary vs disjoint refit on the same slice |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Lead | 1,600 | 0 | 0 | 0 | 396 / 396 | PR-AUC 0.4983 vs 0.4973 |
| Churn | 1,565 | 231 | 436 | 834 | 400 / 4,244 | PR-AUC 0.1006 vs 0.0941 |
| Value | 1,078 | 49 | 219 | 575 | 289 / 1,036 | MAE $125.89 vs $125.16 |

The overlap columns are pairwise entity counts, so the sets can intersect. The account-disjoint fit reserves a deterministic quarter of IDs by seeded hash, filters them out of all fitting and selection folds, and evaluates only those accounts in the locked test interval. The disjoint fits had zero test-account overlap with earlier folds. This comparison combines the effect of removing shared accounts with reduced fitting data.

The 95% intervals are percentile intervals from 160 resamples of whole entities, conditional on the fitted estimators and time windows. They reflect variation across synthetic entities and do not capture month-level drift, generator uncertainty or model training variance. Grouped permutation shuffles each feature block together within a held-out decision month across five repetitions. It is descriptive, especially where blocks correlate. Coefficient or permutation results cannot establish causal drivers.

[Commercial scenario inputs and decisions](commercial-assumptions.md) are reported independently of these outcomes.
