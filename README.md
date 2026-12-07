# Bank Loan Propensity Model with a Flask API and MLOps Pipeline

**Finds the customers most likely to accept a personal loan offer. The model and its cut-off were chosen by cross-validation on 80% of customers, and the other 996 were scored once at the end: contacting the 95 customers the model flags reaches 93 of the 96 who accepted. Cross-validation puts expected F1 at 0.92 ± 0.02. Packaged as a Flask API with Docker, GitHub Actions CI, and Kubernetes and Terraform templates.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Gradient%20Boosting-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/API-Flask%20%2B%20Gunicorn-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

[Model results](docs/model_results_summary.md) · [Model card](docs/model_card.md) · [Deployment guide](docs/deployment_guide.md) · [Saved results](reports/) · [Changelog](CHANGELOG.md)

![What drives loan acceptance (gradient boosting feature importance)](screenshots/feature_importance.png)

*Four customer attributes account for 94% of the model's feature importance. The six engineered features add less than 3% (`reports/separability.json`).*

---

## At a glance

| | |
|---|---|
| **Business problem** | A loan campaign that contacts everyone wastes outreach: only about 1 in 10 customers accepts. Which customers should the bank contact first? |
| **What I built** | Data joining and cleaning, EDA, feature engineering, 37 model settings compared with 5-fold cross-validation, a threshold chosen on out-of-fold predictions, a model card, and a Flask scoring API with Docker, CI and deployment templates. |
| **Data** | 5,000 customers of a U.S. retail bank, supplied as two files joined on customer ID. After cleaning, 4,980 customers remain, of whom 9.6% accepted the loan offer. The raw data isn't stored in this repo. |
| **Result** | Gradient boosting, scored once on the untouched 996-customer test set: 93 of 96 acceptors found with 2 false positives (precision 97.9%, recall 96.9%, F1 0.974, PR-AUC 0.995). Cross-validation on the training customers gives F1 0.922 ± 0.016, the better guide to expected performance. |
| **Intended use** | Ranking customers for a marketing campaign. Not credit approval, pricing or eligibility decisions. |
| **Tools** | Python, pandas, scikit-learn, Flask, Gunicorn, Docker, GitHub Actions, Kubernetes, Terraform, pytest |

---

## What the analysis shows

| Finding | What it means |
|---|---|
| **Targeting beats a mass campaign by about 10×.** On the test set the model flags 95 of 996 customers, and 93 of them accepted: 98% precision against a 9.6% base rate. | For the same 93 conversions, the campaign makes about a tenth of the contacts a mass mailing would. |
| **Acceptance follows a few thresholds, not straight lines.** In cross-validation, tree models beat logistic regression by about 20 F1 points (gradient boosting 0.917, decision tree 0.904, logistic regression 0.709, all at a 0.50 cut-off). | The signal sits in cut-offs and combinations, such as high spend together with a higher level. A single depth-4 tree comes within 0.02 F1 of the champion and can be read as a set of rules, so it's the natural challenger if explainability matters most. |
| **A handful of attributes drive the decision.** Level, HighestSpend, HiddenScore and MonthlyAverageSpend make up 94% of feature importance. Fixed-deposit holders accept at 46.4%, against 7.3% for everyone else. Customers at Levels 2 and 3 accept at 13.0–13.7%, against 4.5% at Level 1. | These are usable segment rules for campaign planning even without a model. Age has almost no relationship with acceptance (correlation −0.01). |
| **The raw data needed fixing before modelling.** 52 customers had negative tenure, now set to 0, and 20 had no recorded outcome and were removed. Age and tenure are 0.99 correlated, so one of them is redundant. | Cleaning rules are unit-tested, so the same fixes apply every time the pipeline runs. |

---

## Model results

### How the numbers were produced

In plain English: the model never saw, and was never tuned on, the customers it is graded on. 20% of customers (996, of whom 96 accepted) were set aside first. Every choice was made on the other 80%: which model, its settings and the probability cut-off. The set-aside customers were scored once, at the very end.

Technically: a stratified 80/20 split (seed 42, the same 996 customers as the original version); stratified 5-fold cross-validation on the 3,984 training customers over 37 candidates (seven model families, with small grids for the three tree models), ranked by PR-AUC; the cut-off that maximises F1 on out-of-fold predictions (0.56); a refit on all training customers; one score on the test set. Every figure below is in [`reports/results.json`](reports/results.json) and [`reports/cv_model_comparison.csv`](reports/cv_model_comparison.csv), written by `scripts/run_pipeline.py`.

### Old and new results

| | Precision | Recall | F1 | ROC-AUC | PR-AUC | Flagged | Missed acceptors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original: holdout, model and cut-off chosen on it | 94.9% | 97.9% | 0.964 | 0.999 | not reported | 99 | 2 |
| Original: 5-fold CV of the same model, run but not reported (mean ± sd) | 95.3% ± 1.9 | 88.0% ± 3.2 | 0.915 ± 0.014 | 0.997 ± 0.001 | not reported | | |
| **New: test set, scored once** | **97.9%** | **96.9%** | **0.974** | **0.999** | **0.995** | **95** | **3** |
| New: 5-fold CV on training customers (mean ± sd) | 97.2% ± 1.2 | 87.8% ± 3.3 | 0.922 ± 0.016 | 0.998 ± 0.001 | 0.981 ± 0.007 | | |

Original figures are from [`reports/baseline_original_pipeline_output.txt`](reports/baseline_original_pipeline_output.txt), the original pipeline (before the fix) re-run on the same data. Its CV figures use a 0.50 cut-off; the new CV figures use the chosen 0.56.

### How to read these results

- **Quote the cross-validation figure, F1 about 0.92, as expected performance.** It averages five separate checks. The single test score (F1 0.974) is higher than all five folds (0.894 to 0.940, [`reports/cv_fold_metrics.csv`](reports/cv_fold_metrics.csv)). That means these 96 test acceptors happen to be easier than average, not that the model improved.
- **Why the old 0.999 was optimistic:** the same 96 acceptors were used to pick the model and the cut-off and then to grade them, so the score rewarded choices fitted to that sample. On this data the test score did not fall, because the data is very easy to separate (see below), but the old method could not have shown a fall if there had been one.
- **With only 96 acceptors, one or two customers move recall by 1 to 2 points.** Small differences between models are noise.
- **ROC-AUC stays near 0.999 because 9 in 10 customers are easy "no"s.** PR-AUC and recall are the more informative measures for a rare outcome.

### Model comparison (5-fold CV on training customers, best setting per family)

| Model | PR-AUC | ROC-AUC | F1 at 0.50 | Precision at 0.50 | Recall at 0.50 |
|---|---:|---:|---:|---:|---:|
| **Gradient boosting (200 trees, learning rate 0.1, depth 4): champion** | **0.981 ± 0.007** | **0.998** | **0.917** | **95.6%** | **88.3%** |
| Random forest (no depth limit) | 0.974 ± 0.009 | 0.996 | 0.902 | 97.1% | 84.4% |
| Decision tree (depth 4) | 0.959 ± 0.009 | 0.996 | 0.904 | 95.3% | 86.2% |
| Logistic regression | 0.812 ± 0.035 | 0.957 | 0.709 | 81.5% | 62.8% |
| Logistic regression, class-weighted | 0.793 ± 0.039 | 0.959 | 0.613 | 47.0% | 88.3% |
| Naive Bayes | 0.546 ± 0.072 | 0.925 | 0.520 | 45.9% | 60.2% |
| Dummy (always predicts "no") | 0.096 | 0.500 | 0.000 | — | 0.0% |

All 37 settings are in [`reports/cv_model_comparison.csv`](reports/cv_model_comparison.csv). The top twelve are all gradient boosting settings, within 0.005 PR-AUC of each other.

### Why the scores are so high on this dataset

The outcome follows two or three customer attributes almost mechanically ([`reports/separability.json`](reports/separability.json), training customers only):

- **HighestSpend draws a near-hard line.** Of 1,871 training customers with HighestSpend of 60 or less, 1 accepted. Above 140, 47% accepted.
- **Level and fixed deposits add most of the rest.** Level 1 customers accept at 4.4%, against 13.1% and 13.7% at Levels 2 and 3. Fixed-deposit holders accept at 48.6%, against 7.0% for everyone else.
- **A two-question rule already gets most of the way.** "HighestSpend above 114.5 and Level 2 or 3" scores precision 95%, recall 65% and ROC-AUC 0.956 in the same cross-validation. The full model mainly recovers the acceptors that rule misses.

A real campaign would score lower. This is one historical snapshot from a single campaign with a clean yes/no outcome. Real responses also depend on things this data doesn't hold, such as offer terms, timing, channel, competing offers and whether the customer needs credit right now. Some attributes may also have been recorded after the offer, for example a fixed deposit opened alongside the loan, which would leak the outcome; the anonymized column names can't rule that out. Expect performance to drop on a later campaign or another bank's customers until the model is validated there.

### Leakage check: FixedDepositAccount

The data doesn't say when `FixedDepositAccount` was recorded. If customers opened a fixed deposit together with the loan, the column would leak the outcome. So the pipeline re-runs the champion's cross-validation without it, and without the two engineered features built from it (`RelationshipProductCount` and `ValueSegmentScore`), on training customers only ([`reports/sensitivity_fixed_deposit.json`](reports/sensitivity_fixed_deposit.json)):

| 5-fold CV (mean ± sd) | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| With FixedDepositAccount (champion, cut-off 0.56) | 97.2% ± 1.2 | 87.8% ± 3.3 | 0.922 ± 0.016 | 0.998 ± 0.001 | 0.981 ± 0.007 |
| Without it (cut-off 0.67) | 97.0% ± 2.6 | 86.7% ± 4.3 | 0.915 ± 0.018 | 0.997 ± 0.001 | 0.978 ± 0.006 |

Dropping it lowers F1 by 0.007, less than half the fold-to-fold spread, so the results don't rest on this column and it stays in the model. The assumption, that it is recorded before the offer, still needs confirming with the data owner. The test set wasn't used for this check, so it is still scored only once.

---

## Pipeline and deployment

```mermaid
flowchart LR
    A["Data1.csv +<br/>Data2.csv"] --> B["Join on ID,<br/>clean"]
    B --> C["Feature<br/>engineering"]
    C --> D["5-fold CV on 80%:<br/>choose model,<br/>settings, threshold"]
    D --> T["Score held-out<br/>20% once"]
    T --> E["Save model,<br/>features, threshold,<br/>reports/"]
    E --> F["Flask /predict<br/>(Gunicorn)"]
    F --> G["Docker image"]
    G --> H["Kubernetes and<br/>Terraform templates"]
```

| Component | What it does |
|---|---|
| `scripts/run_pipeline.py` | Runs cleaning, the train/test split, feature engineering, cross-validated model selection, the single test score, artifact export, the separability report and the FixedDepositAccount leakage check, writing everything to `reports/`, in one command (about 3 minutes) |
| Flask API | `GET /` health check; `POST /predict` returns a propensity score and a flag for one customer |
| Docker | Serves the API with Gunicorn on port 5000 |
| GitHub Actions | On every push, compiles the code, runs the unit tests and builds the Docker image |
| Kubernetes | Deployment (2 replicas) and service manifests |
| Terraform | An AWS ECR repository with image scanning, for publishing the container |

The Kubernetes and Terraform files are templates. Nothing is deployed to a live cloud environment.

---

## How to run

Requires Python 3.11.

```bash
git clone https://github.com/namarshi-data/bank-loan-propensity-mlops.git
cd bank-loan-propensity-mlops
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place `Data1.csv` and `Data2.csv` in `data/raw/` (not included in the repo), then train. The trained model is saved to `flask_app/model/`, and the results are rewritten in `reports/`.

```bash
python scripts/run_pipeline.py
```

Start the API and score the sample customer:

```bash
python -m flask_app.app
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d @flask_app/sample_request.json
```

Or run the API in Docker, after training:

```bash
docker build -f docker/Dockerfile -t bank-loan-propensity-api .
docker run -p 5000:5000 bank-loan-propensity-api
```

Run the tests with `pytest`. Kubernetes and Terraform steps are in the [deployment guide](docs/deployment_guide.md).

---

## Repository structure

```text
├── src/                  cleaning, feature engineering, training, evaluation, prediction
├── scripts/              run_pipeline.py
├── notebooks/            01–06: data understanding to cross-validated model selection and governance
├── flask_app/            API, sample request; trained artifacts are written to model/
├── docker/               Dockerfile
├── kubernetes/           deployment and service manifests
├── terraform/            AWS ECR repository template
├── tests/                preprocessing, feature-contract, split and evaluation tests
├── reports/              saved CV, test and separability results behind every README figure
└── docs/                 model card, results summary, deployment guide
```

---

## Scope and limitations

- This is a single 5,000-customer dataset from one campaign. Results don't show how the model would perform on another bank or a later campaign.
- The test set has 96 acceptors, so each test figure carries a few points of sampling noise. The cross-validation spread (F1 0.894 to 0.940 across folds) shows the range.
- The data has no dates, so an out-of-time test isn't possible here.
- Column names are anonymized (for example `HiddenScore` and `Level`), so the business meaning of some drivers, and whether any were recorded after the offer, needs confirming with the data owner.
- The model is for campaign prioritization only. Production use would need fairness testing, privacy and consent review, drift monitoring and model-risk approval.

## Next steps

1. Confirm with the data owner when each attribute was recorded. The sensitivity check shows the model doesn't depend on `FixedDepositAccount`, but every attribute should be confirmed as known before the offer.
2. Validate on a later campaign (out-of-time) before quoting any figure as expected performance.
3. Set the cut-off from campaign capacity and cost per contact, not F1 alone: for example, rank customers by score and contact as many as the team can handle.
4. Compare the champion with the depth-4 tree on explainability, since the tree gives up little accuracy and can be read as rules.
5. Check calibration, so scores can be read as probabilities when sizing campaigns.

---

## About the author

**Namarshi Palit**, Data Analyst in Toronto, focused on banking analytics, BI reporting, data quality and reconciliation.

[GitHub](https://github.com/namarshi-data) · [LinkedIn](https://www.linkedin.com/in/namarshi-palit-1a9534186) · namarshi.palit.official@gmail.com
