# Telco Customer Churn Prediction

End-to-end machine-learning project that predicts which telecom customers are likely to churn: exploratory notebooks, a reproducible training pipeline, a REST API, a web app and a Docker image.

## Overview

**Stack:** Python, scikit-learn, Optuna, MLflow, Great Expectations, FastAPI, Gradio, Docker.

- **Data:** the Telco customer churn dataset (7,043 customers, 21 columns, ~26.5% churn).
- **Model:** Random Forest, tuned with Optuna and optimised for **F2** (recall counts more than precision, because a missed churner costs more than a false alarm).
- **Decision threshold:** chosen on the validation set only; the test set is used once, at the end.
- **Data quality:** the raw data is validated with Great Expectations before anything reaches the model.
- **Experiment tracking:** every run is logged to a local MLflow store.
- **Serving:** FastAPI service and a Gradio web app, both reading the model saved in `artifacts/`.

## Results (held-out test set, threshold 0.50)

| ROC-AUC | PR-AUC | Recall | Precision | F2 |
|---|---|---|---|---|
| 0.843 | 0.649 | 0.896 | 0.449 | 0.747 |

Customers the model scores 0.8-1.0 actually churned 62.6% of the time, against 1.8% for the 0-0.2 band. Targeting the customers scored above 0.6 (629 of the 1,409 test customers, about 45%) captures about 82% of the customers who actually churn. The scores come from a class-weighted model, so they rank customers well but are **not calibrated probabilities**; read them through the risk bands.

Full metrics are in [`artifacts/metrics.json`](artifacts/metrics.json).

## Project structure

```
.
├── data/
│   ├── raw_data/            # original CSV (never modified)
│   └── cleaned_data/        # cleaned data and train / validation / test splits
├── notebooks/               # 01-11: cleaning, EDA, model selection, tuning, interpretation
├── src/
│   ├── data/                # load, validate, clean, split, preprocess
│   ├── models/              # train, tune, evaluate, explain, save
│   ├── api/                 # FastAPI service, Gradio app, example client
│   └── utils/               # config, logging, MLflow tracking
├── models_eda/              # tuned parameters and threshold from the notebooks
├── artifacts/               # trained model, metrics and threshold used by the apps
├── main.py                  # pipeline orchestration
├── run_pipeline.py          # command-line entry point
├── Dockerfile
├── requirements.txt         # full development environment
└── requirements-docker.txt  # slim runtime dependencies
```

## Setup

Requires Python 3.12 or newer.

```bash
git clone [<repo-url>](https://github.com/ducloser90/Churn_Project.git)
cd Churn_Project

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Train the model

```bash
python run_pipeline.py
```

This runs the whole pipeline:

1. Validates the raw data against the expected schema with Great Expectations.
2. Cleans it and makes a stratified 60/20/20 train / validation / test split.
3. Trains a baseline Random Forest.
4. Tunes the hyperparameters with Optuna (60 trials by default).
5. Picks the decision threshold on the validation set.
6. Evaluates once on the test set.
7. Saves the model, metrics and threshold to `artifacts/`.

Options:

| Command | What it does |
|---|---|
| `python run_pipeline.py --trials 10` | Quick run with fewer tuning trials (good for testing) |
| `python run_pipeline.py --trials 100` | Longer, more thorough search |
| `python run_pipeline.py --params path/to/params.json` | Skip the search and train with known hyperparameters |

Outputs in `artifacts/`:

| File | Content |
|---|---|
| `churn_model.joblib` | Fitted model plus metadata the apps need |
| `metrics.json` | Baseline, tuned-validation and test metrics, and risk bands |
| `threshold.json` | Selected decision threshold |
| `pipeline.log` | Run log (not committed) |
| `mlflow.db` | Local MLflow experiment store (not committed) |

### Browse the experiments (MLflow)

```bash
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

Open http://127.0.0.1:5000 (experiment name: `churn-random-forest`).

## Run the API

```bash
uvicorn src.api.api:app --reload
```

Interactive documentation: http://127.0.0.1:8000/docs

| Endpoint | Description |
|---|---|
| `GET /health` | Service status |
| `GET /model-info` | Model metadata and metrics |
| `POST /predict` | Score one customer |
| `POST /predict/batch` | Score many customers in one request |

Example:

```bash
curl http://127.0.0.1:8000/health
python -m src.api.client          # sends a sample customer to /predict
```

Every field is validated; requests with missing, invalid or extra fields are rejected.

## Run the web app

```bash
python -m src.api.app
```

Open http://localhost:7860. The app scores a single customer or a whole CSV and explains each prediction.

## Run with Docker

```bash
docker build -t churn-app .
docker run -p 7860:7860 churn-app
```

Open http://localhost:7860. The image contains only the app and the trained model in `artifacts/`; it does not train anything.

## Run the notebooks

The notebooks in `notebooks/` document every modelling decision. They run **in order** (`01` to `11`), because each one reads files written by the previous ones.

```bash
pip install -r requirements.txt     # if not done already
```

Open them in VS Code or Jupyter and choose **Restart kernel and Run All**.

| # | Notebook | Purpose |
|---|---|---|
| 01 | Setup, loading, cleaning | Cleaned dataset |
| 02 | Train / validation / test split | Stratified, seeded split |
| 03-05 | EDA | Univariate, bivariate and multivariate analysis |
| 06 | Encoding and VIF | Feature encoding, multicollinearity check |
| 07 | Model comparison | Four tree-based models compared on validation |
| 08 | Hyperparameter tuning | Optuna search, writes `models_eda/best_params.json` |
| 09 | Threshold tuning | Writes `models_eda/best_threshold.json` |
| 10 | Final results | One-time evaluation on the test set |
| 11 | Interpretation | Permutation importance, risk bands, summary |

## Reproducibility

- Fixed random seed (`42`) for splits and tuning.
- Raw data is never modified; all transformations are code.
- Threshold selection uses validation data only.
- Dependencies are pinned in `requirements.txt`.

Optuna's best trial can differ slightly between machines, so retraining may give metrics that differ a little from those above.

## Limitations

- The model is class-weighted, so its scores are not calibrated probabilities; use the risk bands together with their observed churn rates.
- Single public dataset, no drift monitoring.
- The 0.50 threshold favours recall: expect more false alarms (precision 0.45) in exchange for catching about 90% of churners.
