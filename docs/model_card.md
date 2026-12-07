# Model Card: Banking Loan Propensity Analytics

## Model Overview

This model predicts the probability that a retail banking customer will accept a personal loan offer. It is designed as a **campaign prioritization and analytical decision-support model**, not as an automated credit approval, decline, pricing, or eligibility model.

| Item | Description |
|---|---|
| Project | Bank Loan Propensity Model with a Flask API and MLOps Pipeline |
| Business use case | Personal loan campaign prioritization |
| Model type | Binary classification |
| Target variable | `LoanOnCard` |
| Champion model | Gradient Boosting classifier (200 trees, learning rate 0.1, depth 4), chosen by 5-fold cross-validation |
| Classification threshold | 0.56, chosen on out-of-fold training predictions |
| Primary users | Banking analytics, marketing analytics, campaign strategy, data science teams |
| Intended output | Loan acceptance probability and high/low propensity label |

---

## Intended Use

The model is intended to support marketing and analytics teams by ranking customers based on estimated likelihood of accepting a personal loan offer. The output can help prioritize outreach for customers with higher predicted propensity.

Appropriate uses:

- Campaign targeting and prioritization
- Customer-level propensity scoring
- Marketing list segmentation
- Sales outreach planning
- Analytical comparison of customer segments
- Portfolio-level campaign planning

---

## Out-of-Scope Use

This model should **not** be used as-is for real banking production decisions.

It is not intended for:

- Automated loan approval or decline
- Credit eligibility decisions
- Pricing, limit setting, or underwriting decisions
- Customer-facing explanations
- Regulatory reporting
- Production use without independent validation and approval

---

## Dataset Summary

| Item | Value |
|---|---:|
| Initial records | 5,000 |
| Final cleaned records | 4,980 |
| Training customers (acceptors) | 3,984 (384) |
| Test customers (acceptors), scored once | 996 (96) |
| Problem type | Binary classification |
| Business use case | Personal loan propensity prediction |

Raw data, processed datasets, and model artifacts are intentionally excluded from version control.

---

## Model Performance Summary

| Metric | Test set, scored once | 5-fold CV on training customers (mean ± sd) | Original holdout (model and threshold chosen on it) |
|---|---:|---:|---:|
| Precision | 97.89% | 97.16% ± 1.20 | 94.95% |
| Recall | 96.88% | 87.77% ± 3.32 | 97.92% |
| F1 Score | 0.974 | 0.922 ± 0.016 | 0.964 |
| ROC-AUC | 0.9993 | 0.9976 ± 0.0008 | 0.9991 |
| PR-AUC | 0.9946 | 0.9810 ± 0.0067 | not reported |
| True Positives | 93 | | 94 |
| False Positives | 2 | | 5 |
| False Negatives | 3 | | 2 |
| Actual Positives | 96 | | 96 |

Source: `reports/results.json` (new) and `reports/baseline_original_pipeline_output.txt` (original). Treat the cross-validation F1 of about 0.92 as expected performance: the single test score is above all five folds (0.894 to 0.940), so these 96 test acceptors are an easier-than-average sample.

### Business Interpretation

On the untouched test set the model identified **93 of 96 actual loan customers**. It missed **3 actual loan customers** and incorrectly targeted **2 non-loan customers**.

For a loan marketing campaign, this trade-off supports targeted outreach while limiting unnecessary customer contact.

---

## Threshold Strategy

The saved threshold is **0.56**, the best F1 in a 0.05–0.95 scan of out-of-fold predictions on the training customers (`reports/oof_threshold_scan.csv`). The test set played no part in choosing it. In a real campaign the threshold should be set from outreach capacity and cost per contact.

---

## Key Model Drivers

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | Level | 0.364 |
| 2 | HighestSpend | 0.354 |
| 3 | HiddenScore | 0.139 |
| 4 | MonthlyAverageSpend | 0.083 |
| 5 | FixedDepositAccount | 0.019 |
| 6 | SpendPerCustomerYear | 0.010 |

The top four features account for 94% of importance; the six engineered features together account for less than 3% (source: `reports/separability.json`). Column names are anonymized, so the business meaning of `Level` and `HiddenScore` needs confirming with the data owner.

### Leakage Sensitivity: `FixedDepositAccount`

When `FixedDepositAccount` was recorded is unknown; a deposit opened together with the loan would leak the outcome. Re-running the champion's cross-validation without it and the two engineered features built from it (training customers only, `reports/sensitivity_fixed_deposit.json`) lowers F1 from 0.922 ± 0.016 to 0.915 ± 0.018 and PR-AUC from 0.981 to 0.978. The change is within fold-to-fold noise, so the column is kept, on the stated assumption that it is recorded before the offer.

### Governance Note on `HiddenScore`

`HiddenScore` is an anonymized attribute (four values, 1–4) assumed to be available before campaign decisioning. In a real banking environment, this field would require lineage review to confirm that it does not leak the target outcome or encode restricted/proxy information.

---

## Validation and Governance Considerations

Because this is a banking analytics use case, the model should be evaluated beyond accuracy alone.

Key validation considerations:

- Precision, recall, F1, and ROC-AUC review
- Confusion matrix interpretation
- False positive and false negative business impact
- Class imbalance awareness
- Threshold selection documentation
- Feature importance interpretation
- Reproducible train-test workflow
- API prediction contract validation

---

## Model Risk Notes

The high scores reflect how easily this single dataset separates (a two-question rule on HighestSpend and Level already reaches ROC-AUC 0.956 in cross-validation; see `reports/separability.json`), not expected performance on a real campaign. Before real banking use, the model would require additional controls and independent review.

Required production controls would include:

- Leakage review (a sensitivity check for `FixedDepositAccount` is done; attribute timing still needs confirming)
- Out-of-time validation
- Fairness and bias testing
- Privacy and consent review
- Data quality monitoring
- Model drift monitoring
- Periodic recalibration or retraining
- Business owner sign-off
- Model risk approval

---

## Monitoring Recommendations

If implemented in a real banking environment, the model should be monitored for:

| Monitoring Area | Example Checks |
|---|---|
| Data quality | Missing fields, invalid values, schema changes |
| Score stability | Shift in predicted probability distribution |
| Model drift | Feature distribution changes over time |
| Business performance | Campaign response rate by score band |
| Threshold performance | Precision, recall, false positives, false negatives |
| Fairness | Segment-level outcome and error-rate review |
| Operational use | Review of how scores are used by business teams |

---

## Responsible Use Statement

This model has not been independently validated or approved. It should not be used for real customer decisioning without formal validation, controls and approval.
