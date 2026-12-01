# Bank Loan Propensity Model with a Flask API and MLOps Pipeline

**Finds the customers most likely to accept a personal loan offer. On a 996-customer holdout, contacting the 10% the model flags would reach 94 of the 96 customers who accepted. Packaged as a Flask API with Docker, GitHub Actions CI, and Kubernetes and Terraform templates.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Gradient%20Boosting-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/API-Flask%20%2B%20Gunicorn-000000?logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED?logo=docker&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

[Model results](docs/model_results_summary.md) · [Model card](docs/model_card.md) · [Deployment guide](docs/deployment_guide.md)

![What drives loan acceptance (gradient boosting feature importance)](screenshots/feature_importance.png)

*Four customer attributes account for 95% of the model's decisions. The six engineered features add less than 3%.*

---

## At a glance

| | |
|---|---|
| **Business problem** | A loan campaign that contacts everyone wastes outreach: only about 1 in 10 customers accepts. Which customers should the bank contact first? |
| **What I built** | Data joining and cleaning, EDA, feature engineering, seven models compared, a threshold scan, a model card, and a Flask scoring API with Docker, CI and deployment templates. |
| **Data** | 5,000 customers of a U.S. retail bank, supplied as two files joined on customer ID. After cleaning, 4,980 customers remain, of whom 9.6% accepted the loan offer. The raw data isn't stored in this repo. |
| **Result** | Gradient boosting on the 996-customer holdout: 94 of 96 acceptors found with 5 false positives (precision 94.9%, recall 97.9%, ROC-AUC 0.999). |
| **Intended use** | Ranking customers for a marketing campaign. Not credit approval, pricing or eligibility decisions. |
| **Tools** | Python, pandas, scikit-learn, Flask, Gunicorn, Docker, GitHub Actions, Kubernetes, Terraform, pytest |

---

## What the analysis shows

| Finding | What it means |
|---|---|
| **Targeting beats a mass campaign by about 10×.** The model flags 99 of 996 holdout customers, and 94 of them accepted: 95% precision against a 9.6% base rate. | For the same 94 conversions, the campaign makes about a tenth of the contacts a mass mailing would. |
| **Acceptance follows a few thresholds, not straight lines.** Tree models beat logistic regression by about 30 F1 points (gradient boosting 0.964, decision tree 0.942, logistic regression 0.667). | The signal sits in cut-offs and combinations, such as high spend together with a higher level. A single depth-6 tree comes within 0.02 F1 of the champion and can be read as a set of rules, so it's the natural challenger if explainability matters more than four extra misses. |
| **A handful of attributes drive the decision.** Level, HighestSpend, HiddenScore and MonthlyAverageSpend make up 95% of feature importance. Fixed-deposit holders accept at 46.4%, against 7.3% for everyone else. Customers at Levels 2 and 3 accept at 13.0–13.7%, against 4.5% at Level 1. | These are usable segment rules for campaign planning even without a model. Age has almost no relationship with acceptance (correlation −0.01). |
| **The raw data needed fixing before modelling.** 52 customers had negative tenure, now set to 0, and 20 had no recorded outcome and were removed. Age and tenure are 0.99 correlated, so one of them is redundant. | Cleaning rules are unit-tested, so the same fixes apply every time the pipeline runs. |

---

## Model results

All models were scored on the same 996-customer holdout (96 acceptors) at a 0.49 threshold.

| Model | Precision | Recall | F1 | ROC-AUC | False positives | Missed acceptors |
|---|---:|---:|---:|---:|---:|---:|
| **Gradient boosting (champion)** | **94.9%** | **97.9%** | **0.964** | **0.999** | 5 | 2 |
| Decision tree (depth 6) | 94.7% | 93.8% | 0.942 | 0.982 | 5 | 6 |
| Random forest | 80.2% | 96.9% | 0.877 | 0.995 | 23 | 3 |
| Logistic regression | 76.0% | 59.4% | 0.667 | 0.962 | 18 | 39 |
| Logistic regression, class-weighted | 45.6% | 90.6% | 0.606 | 0.961 | 104 | 9 |
| Naive Bayes | 41.6% | 49.0% | 0.450 | 0.912 | 66 | 49 |
| Dummy (always predicts "no") | — | 0.0% | 0.000 | 0.500 | 0 | 96 |

- **No sign of overfitting:** accuracy is 99.4% on training data and 99.3% on the holdout.
- **The threshold makes no difference:** F1 peaks around 0.50, and the saved 0.49 threshold gives the same confusion matrix as the default.
- **How to read 0.999:** the model and the threshold were both chosen on this same 96-acceptor holdout, so treat the figures as optimistic. Cross-validation is the next step before quoting them as expected performance.

---

## Pipeline and deployment

```mermaid
flowchart LR
    A["Data1.csv +<br/>Data2.csv"] --> B["Join on ID,<br/>clean"]
    B --> C["Feature<br/>engineering"]
    C --> D["Train and compare<br/>7 models"]
    D --> E["Save model,<br/>features, threshold"]
    E --> F["Flask /predict<br/>(Gunicorn)"]
    F --> G["Docker image"]
    G --> H["Kubernetes and<br/>Terraform templates"]
```

| Component | What it does |
|---|---|
| `scripts/run_pipeline.py` | Runs cleaning, feature engineering, training and artifact export in one command |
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

Place `Data1.csv` and `Data2.csv` in `data/raw/` (not included in the repo), then train. The trained model is saved to `flask_app/model/`.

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
├── notebooks/            01–06: data understanding to model selection and governance
├── flask_app/            API, sample request; trained artifacts are written to model/
├── docker/               Dockerfile
├── kubernetes/           deployment and service manifests
├── terraform/            AWS ECR repository template
├── tests/                preprocessing and feature-contract tests
└── docs/                 model card, results summary, deployment guide
```

---

## Scope and limitations

- This is a single 5,000-customer dataset from one campaign. Results don't show how the model would perform on another bank or a later campaign.
- The model and threshold were selected on the holdout, so cross-validation and an out-of-time test are needed before relying on the reported figures.
- Column names are anonymized (for example `HiddenScore` and `Level`), so the business meaning of some drivers needs confirming with the data owner.
- The model is for campaign prioritization only. Production use would need fairness testing, privacy and consent review, drift monitoring and model-risk approval.

---

## About the author

**Namarshi Palit**, Data Analyst in Toronto, focused on banking analytics, BI reporting, data quality and reconciliation.

[GitHub](https://github.com/namarshi-data) · [LinkedIn](https://www.linkedin.com/in/namarshi-palit-1a9534186) · namarshi.palit.official@gmail.com
