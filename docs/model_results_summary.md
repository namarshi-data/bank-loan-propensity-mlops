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
| Holdout actual loan customers | 96 |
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
- Decision tree (depth 6)
- Random forest
- Gradient boosting

The champion model was selected using both statistical performance and business interpretation.

---

## Champion Model

| Item | Value |
|---|---|
| Champion model | Gradient Boosting classifier |
| Saved threshold | 0.49 |
| Selection logic | Best F1 in a 0.05–0.95 threshold scan on the holdout; 0.49 gives the same confusion matrix as 0.50 |

---

## Holdout Performance

| Metric | Result |
|---|---:|
| ROC-AUC | 99.91% |
| Precision | 94.95% |
| Recall | 97.92% |
| F1 Score | 96.41% |
| True Positives | 94 |
| False Positives | 5 |
| False Negatives | 2 |
| Actual Positives | 96 |

---

## Confusion Matrix Interpretation

| Error Type | Meaning | Business Impact |
|---|---|---|
| True Positive | Customer predicted as high-propensity and accepted the loan | Correctly prioritized campaign opportunity |
| False Positive | Customer predicted as high-propensity but did not accept the loan | Extra campaign outreach cost |
| False Negative | Customer predicted as low-propensity but accepted the loan | Missed conversion opportunity |
| True Negative | Customer predicted as low-propensity and did not accept the loan | Correctly avoided unnecessary outreach |

The model correctly identified **94 of 96 actual loan customers** and missed only **2**. It incorrectly targeted **5 non-loan customers**.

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
| 1 | Level | 0.372 |
| 2 | HighestSpend | 0.361 |
| 3 | HiddenScore | 0.146 |
| 4 | MonthlyAverageSpend | 0.070 |
| 5 | ValueSegmentScore | 0.021 |
| 6 | FixedDepositAccount | 0.017 |

The top four features account for 95% of importance; the six engineered features together account for less than 3% (source: `screenshots/feature_importance.png`). Column names are anonymized, so the business meaning of `Level` and `HiddenScore` needs confirming with the data owner.

### Governance Note

Feature importance should be used for model understanding, not as automatic customer-facing explanation. In production, anonymized features such as `HiddenScore` would require lineage and leakage review.

---

## Threshold

A scan of thresholds from 0.05 to 0.95 found F1 flat around 0.50: the saved 0.49 threshold gives exactly the same confusion matrix as the default. The threshold is a campaign-capacity decision; for a larger or smaller outreach budget, pick the threshold that matches the number of customers the team can contact.

Both the model and the threshold were chosen on the same 996-customer holdout, so the reported figures are optimistic. Cross-validation on the training data is the next step.

---

## Model Risk and Limitations

The high ROC-AUC should be interpreted carefully. It reflects this dataset and a holdout that was also used to choose the model and threshold, not expected real-world performance.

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

The Gradient Boosting champion model achieved strong holdout performance and translated model output into a practical campaign prioritization workflow. A single depth-6 decision tree comes within 0.02 F1 of the champion and is the natural rule-based challenger if explainability matters more than four extra missed acceptors.
