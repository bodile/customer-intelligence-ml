# Separate evaluation dates from operating scores

Each task anchors decisions to a day on the calendar. Short horizon folds use wider windows for sample size. Long horizon folds use the specified month-end windows and let a full year and reporting buffer elapse between stages. Fold purging uses the maturity date, which allows late reports to enter a mature label without adding future observations to features.

Recurring subscriptions appear at multiple decision dates because that matches the monthly review. The primary evidence measures this population. The seeded account holdback measures a separate fit where locked-test accounts have never entered training, calibration or validation. Whole-entity bootstrap resampling keeps repeated account rows together.

The most recent three eligible months are batch-scored for the dashboard even when the outcome is immature. Evidence for those decisions is limited to the prediction and stated scenario inputs. This design allows the dashboard to show the operational state while keeping locked-test results fixed and auditable.
