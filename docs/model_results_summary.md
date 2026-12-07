# Model Results Summary

## Project Context

This project predicts which retail banking customers are most likely to accept a personal loan offer. The goal is to support targeted campaign planning by ranking customers according to estimated loan acceptance probability.

The model is framed as a **marketing and campaign prioritization solution**, not as a credit decisioning model.

---

## Dataset Overview

| Item | Value |
|---|---:|
| Initial records | 5,000 |
| Final cleaned records | 4,980 |
| Training customers (acceptors) | 3,984 (384) |
| Test customers (acceptors), scored once | 996 (96) |
| Target variable | `LoanOnCard` |
| Problem type | Binary classification |
| Business use case | Personal loan propensity prediction |

---

## Model Development Summary

The modelling process compared several baseline and candidate models, including:

- Dummy classifier (always predicts "no")
- Logistic regression
- Class-weighted logistic regression
- Gaussian naive Bayes
- Decision tree (6 settings)
- Random forest (9 settings)
- Gradient boosting (18 settings)

All 37 candidates were compared with stratified 5-fold cross-validation on the training customers and ranked by PR-AUC (`reports/cv_model_comparison.csv`). The test set was not used for any choice.

---

## Champion Model

| Item | Value |
|---|---|
| Champion model | Gradient Boosting classifier (200 trees, learning rate 0.1, depth 4) |
| Saved threshold | 0.56 |
| Selection logic | Highest cross-validated PR-AUC; threshold is the best F1 in a 0.05–0.95 scan of out-of-fold training predictions |

---

## Performance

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

---

## Confusion Matrix Interpretation

| Error Type | Meaning | Business Impact |
|---|---|---|
| True Positive | Customer predicted as high-propensity and accepted the loan | Correctly prioritized campaign opportunity |
| False Positive | Customer predicted as high-propensity but did not accept the loan | Extra campaign outreach cost |
| False Negative | Customer predicted as low-propensity but accepted the loan | Missed conversion opportunity |
| True Negative | Customer predicted as low-propensity and did not accept the loan | Correctly avoided unnecessary outreach |

On the test set the model correctly identified **93 of 96 actual loan customers** and missed **3**. It incorrectly targeted **2 non-loan customers**.

---

## Business Interpretation

For a personal loan marketing campaign, recall and precision should be interpreted through a business lens.

- High recall helps reduce missed revenue opportunities.
- Strong precision helps avoid overloading campaign teams with low-propensity customers.
- False positives represent additional outreach cost.
- False negatives represent customers who may have accepted an offer but were not prioritized.

The selected model supports a targeted outreach strategy by prioritizing customers with stronger loan acceptance probability while keeping unnecessary contact volume low.

---

## Feature Importance Summary

Gradient boosting feature importance:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | Level | 0.364 |
| 2 | HighestSpend | 0.354 |
| 3 | HiddenScore | 0.139 |
| 4 | MonthlyAverageSpend | 0.083 |
| 5 | FixedDepositAccount | 0.019 |
| 6 | SpendPerCustomerYear | 0.010 |

The top four features account for 94% of importance; the six engineered features together account for less than 3% (source: `reports/separability.json`). Column names are anonymized, so the business meaning of `Level` and `HiddenScore` needs confirming with the data owner.

### Governance Note

Feature importance should be used for model understanding, not as automatic customer-facing explanation. In production, anonymized features such as `HiddenScore` would require lineage and leakage review.

---

## Threshold

The threshold, 0.56, maximises F1 on out-of-fold predictions for the training customers (`reports/oof_threshold_scan.csv`), so the test set played no part in choosing it. The threshold is ultimately a campaign-capacity decision; for a larger or smaller outreach budget, pick the threshold that matches the number of customers the team can contact.

In the original version the model and the threshold were both chosen on the same 996-customer holdout that produced the reported figures, which made those figures optimistic.

---

## Model Risk and Limitations

The high scores should be interpreted carefully. They reflect how easily this single dataset separates, not expected real-world performance: a two-question rule on HighestSpend and Level already reaches ROC-AUC 0.956 in cross-validation (`reports/separability.json`).

Before real banking use, the model would require:

- Leakage review
- Out-of-time validation
- Fairness and bias testing
- Privacy and consent review
- Data quality monitoring
- Model drift monitoring
- Independent validation
- Business owner approval
- Model risk governance sign-off

---

## Summary

The Gradient Boosting champion reaches F1 0.92 ± 0.02 in cross-validation and 0.974 on the untouched test set, and translates model output into a practical campaign prioritization workflow. A single depth-4 decision tree comes within 0.02 cross-validated F1 of the champion and is the natural rule-based challenger if explainability matters most.
