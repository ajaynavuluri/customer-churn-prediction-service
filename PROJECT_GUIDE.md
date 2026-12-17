# Customer Churn Prediction Service: Project Guide

This guide explains the purpose of the project, what happens from training to
prediction, how to explore it, and why each technology is used. It is written
for someone new to machine learning and APIs.

## 1. The project in one sentence

This project learns patterns from a public sample of telecom customers and
provides an API that estimates whether a customer with similar characteristics
may leave the company (churn).

It is an educational, end-to-end machine-learning example. It is not a
production retention system, and it does not contact customers, recommend
offers, or guarantee that a customer will leave.

## 2. What problem are we demonstrating?

Businesses often want to understand which customers may stop using a service.
If a model identifies a higher-risk group, a business might investigate
customer experience or evaluate a retention program. This project demonstrates
the technical steps needed to build such a prediction workflow:

1. Load and prepare historical labeled data.
2. Train multiple classification algorithms.
3. Compare them on data held out from training.
4. Record the experiments and register the selected model.
5. Serve that model through an HTTP API.
6. Compare a future dataset with a reference dataset for feature drift.

The project itself stops at predictions and a drift report. A person must decide
what, if anything, to do with those results.

## 3. Dataset and prediction basis

The training data is the publicly available Telco Customer Churn CSV, commonly
attributed to IBM and downloaded from a public GitHub mirror. It contains
customer attributes such as tenure, contract type, subscribed services,
payment method, monthly charges, total charges, and a historical `Churn` label.

- **One row** represents one customer in the source dataset.
- **Inputs (features)** describe the customer and their service relationship.
- **Target** is `Churn`: `Yes` is converted to 1 and `No` to 0.
- **`customerID`** is removed from the model inputs because it identifies a row
  rather than describing a reusable customer characteristic.
- Blank/non-numeric `TotalCharges` values are converted to missing values and
  imputed during model preprocessing instead of discarding those customers.

The project downloads the CSV on the first training run and saves it at
`data/raw/telco_customer_churn.csv`. It uses a reproducible, stratified 80/20
train/test split with a fixed random seed. Stratification preserves roughly the
same churn/non-churn proportions in both portions.

### Engineered features

The preprocessing pipeline derives:

- **`tenure_group`**: tenure buckets `0-12`, `13-24`, `25-48`, and `49+`
  months.
- **`service_count`**: count of the listed service columns whose value is
  `Yes`.
- **`charges_per_tenure`**: monthly charges divided by tenure, using 1 as the
  minimum denominator for a zero-month tenure.

Numeric values have missing values filled with the training median and are
standardized. Categorical values have missing values filled with the most
frequent training value and are one-hot encoded. Unseen categories at
prediction time are safely ignored by the encoder. These steps live in the
same scikit-learn pipeline as the classifier, so the API applies the same
transformations learned during training.

## 4. How training and serving work

```text
Public CSV
   |
   v
Load, validate, encode churn target, remove customerID
   |
   v
Stratified train/test split (80% / 20%)
   |
   +--> Logistic regression ----+
   +--> Random forest ----------+--> compare test metrics
   +--> Gradient boosting ------+
                                  |
                                  v
                   choose highest ROC AUC
                      |               |
                      v               v
          MLflow run/model logs   joblib model file
                                      |
                                      v
Customer JSON --> FastAPI --> saved preprocessing + model
                                      |
                                      v
                     churn label, probability, version
```

### Training sequence

`python -m churn_service.train` loads the dataset, creates the split, then fits
each candidate pipeline on the training rows. Each fitted model predicts the
held-out rows. The code records ROC AUC, accuracy, and F1, and selects the
candidate with the highest ROC AUC.

The selected pipeline is saved as `artifacts/churn_model.joblib`; the summary
is saved as `artifacts/training_metrics.json`; and the selected run is
registered as `customer-churn-classifier` in MLflow.

### Prediction sequence

The API loads the saved joblib pipeline once and reuses it. A caller submits
the required customer fields to `POST /predict`. The API creates a one-row
table, runs the pipeline, and returns the churn probability. If the probability
is at least 0.5, the returned class is 1; otherwise it is 0.

The API currently returns a prediction only. It does **not** save customer
requests or prediction history. The `model_version` response field defaults
to `local`; it is not automatically looked up from the MLflow registry.

## 5. The models and the measured result

The project compares three binary classifiers:

| Model | ROC AUC | Accuracy | F1 |
|---|---:|---:|---:|
| Logistic regression | 0.8468 | 0.7388 | 0.6134 |
| Random forest | 0.8340 | 0.7651 | 0.6208 |
| Gradient boosting | 0.8434 | 0.8048 | 0.5889 |

These are the results from the current saved training run. They may change if
the dataset, library versions, split, or model settings change.

The selected model is **logistic regression**, because the code explicitly
selects by ROC AUC. It was not selected for highest accuracy: gradient
boosting had the highest accuracy in this run. This illustrates why a team
should decide which metric best fits the real business problem before choosing
a model.

- **Accuracy**: fraction of all predictions that were correct. It can hide poor
  performance on a smaller class.
- **F1**: balances precision and recall for the positive class at the chosen
  threshold.
- **ROC AUC**: measures how well the model ranks positive examples above
  negative examples across probability thresholds. It does not choose the
  operational threshold for a business.

The API uses a threshold of 0.5. That is a simple demonstration default, not a
threshold tuned to intervention costs, customer impact, or business capacity.
The evaluation uses one held-out split; it is not a full production validation
or a guarantee of future performance.

## 6. Technologies used and why

| Technology | Role here | Why it fits this project | Alternatives and trade-offs |
|---|---|---|---|
| **Python** | Training, data preparation, API, and scripts | One language covers the complete workflow and has a mature data/ML ecosystem. | R is strong for statistics; Java or C# can fit an existing enterprise stack. Python is a practical choice here, not the only choice. |
| **pandas** | Read and prepare tabular CSV data | Convenient operations for customer rows, columns, and missing values. | Polars can be faster on some workloads; SQL is useful when the data already lives in a database. |
| **scikit-learn** | Preprocessing pipelines, train/test split, classifiers, and metrics | Provides consistent estimators and pipelines for classic tabular ML. | XGBoost/LightGBM can provide more specialized boosting; deep-learning frameworks are usually unnecessary for this small tabular demonstration. |
| **MLflow** | Log training runs, parameters, metrics, and model versions | Makes comparisons visible and preserves training history in a local UI. | Weights & Biases is a hosted experiment-tracking service; DVC emphasizes data/model versioning; a spreadsheet is simpler but less reproducible. |
| **FastAPI** | HTTP prediction service and input validation | Type-driven request validation and automatic interactive OpenAPI docs at `/docs`. | Flask is lightweight and flexible but needs more manual schema/docs work; Django REST Framework is a larger framework suited to broader web applications. |
| **Uvicorn** | Runs the FastAPI ASGI application | Standard lightweight ASGI server for local use and containers. | Gunicorn with ASGI workers or other ASGI servers may suit different deployment needs. |
| **joblib** | Saves and loads the locally served fitted pipeline | Common serialization option for scikit-learn objects. | MLflow model loading can serve directly from the registry; serialized Python models should only be loaded from trusted sources. |
| **Evidently** | Creates an HTML report comparing reference/current feature distributions | Adds a practical drift-analysis report without implementing statistical comparisons by hand. | WhyLogs or custom statistical checks are alternatives; dashboards/monitoring services add operational infrastructure. |
| **pytest** | Automated behavior tests | Simple, widely used test runner for Python. | `unittest` is built into Python; either can test this project. |
| **Docker Compose** | Builds and runs the API with a mounted model artifact | Makes the runtime packaging repeatable on a machine with Docker. | A direct virtual environment is simpler for local learning; Kubernetes is for orchestrating larger deployments and is not needed here. |
| **GitHub Actions** | Runs tests on pushes and pull requests | Provides a basic automated quality check in a GitHub repository. | GitLab CI, Azure Pipelines, or Jenkins can perform similar CI jobs. |

The choices are for a small, approachable tabular-ML service. They are not
claims that these tools are universally better than their alternatives.

## 7. Repository map

| Path | Purpose |
|---|---|
| `src/churn_service/data.py` | Download, validate, and split dataset columns into features and target. |
| `src/churn_service/features.py` | Feature engineering, preprocessing, and model candidates. |
| `src/churn_service/train.py` | Train models, calculate metrics, save the winner, and register it with MLflow. |
| `src/churn_service/api.py` | FastAPI health, single-customer, and batch prediction routes. |
| `src/churn_service/schemas.py` | Validated request/response field definitions. |
| `src/churn_service/drift.py` | Compare reference/current CSV feature distributions and produce an HTML report. |
| `tests/` | Focused tests for feature generation, prediction, validation, and missing-model behavior. |
| `.github/workflows/ci.yml` | Runs pytest on GitHub Actions for pushes and pull requests. |
| `Dockerfile`, `docker-compose.yml` | Package and run the already-trained API model in Docker. |
| `data/raw/` | Downloaded source dataset (not committed). |
| `artifacts/` | Locally saved model and training-metrics JSON (not committed). |
| `mlflow.db`, `mlruns/` | Local MLflow tracking database and run artifacts. The current `customer-churn` experiment stores artifacts under `mlruns/1/`. |
| `reports/` | Generated drift report (not committed). |

## 8. Run and explore it on Windows

Open PowerShell in the project folder:

```powershell
cd "D:\AJAY\Projets\Customer Churn Prediction Service"
```

The current environment already has `.venv` and a trained model. To train
again, activate the environment and run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m churn_service.train
```

To run the prediction API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn churn_service.api:app --host 127.0.0.1 --port 8000
```

Keep that terminal open while using the API. Open
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), expand `POST
/predict`, choose **Try it out**, fill in the sample request shown there, and
choose **Execute**. The response includes a class, probability, and version.
An HTTP API request is not the same as typing a web address: prediction needs a
POST request with JSON in its body.

Useful routes:

| Route | What it does |
|---|---|
| `GET /health` | Returns service status and whether the model file exists. It is a status check, not an information dashboard. |
| `POST /predict` | Predicts for one customer JSON object. |
| `POST /predict/batch` | Predicts for a JSON object with a `customers` list (up to 500 records). |
| `GET /docs` | Interactive API documentation and a browser-based way to try requests. |

To explore the recorded training runs, use another terminal:

```powershell
.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000) and select the
`customer-churn` experiment. The UI shows the training runs and metrics. It
does not show prediction requests because this API does not log or persist
them.

To run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

To generate a drift report, supply a reference CSV and a new CSV with the
expected Telco columns:

```powershell
.\.venv\Scripts\python.exe -m churn_service.drift --reference data/raw/telco_customer_churn.csv --current "path\to\current.csv"
```

The HTML file is created at `reports/data_drift.html`. Comparing a file with
itself is useful only as a basic execution check; it is not meaningful evidence
of real-world stability.

Docker commands are optional and require Docker Desktop or another Docker
Engine:

```powershell
docker compose up --build
```

The model must already exist in `artifacts/`. The container serves the API on
port 8000 and does not train a model during image build.

## 9. Example input and output

The API requires all fields in the request schema. Example:

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.0,
  "TotalCharges": 840.0
}
```

For the trained model in this workspace, this example returned:

```json
{
  "churn_prediction": 0,
  "churn_probability": 0.4513593282449304,
  "model_version": "local"
}
```

`0` means predicted no churn and `1` means predicted churn. The probability is
the estimated probability of churn. It is an estimate, not certainty or a
causal explanation. A different trained model may return a different result.

Invalid/missing fields are rejected by FastAPI/Pydantic with a validation
response. The API accepts only the schema's listed fields; it does not accept a
customer ID.

## 10. Skills demonstrated

- Python project structure, virtual environments, and dependency management.
- Data loading, cleaning, target preparation, and feature engineering.
- Supervised binary classification and model comparison.
- Train/test splitting, metrics, probability thresholds, and class imbalance.
- scikit-learn transformations and end-to-end pipelines.
- Experiment tracking and model registry concepts with MLflow.
- HTTP APIs, JSON, schema validation, and interactive API documentation.
- Unit/integration testing with pytest.
- Docker packaging and continuous integration concepts.
- Basic input data drift analysis with Evidently.

## 11. Important limitations and responsible use

- The public sample dataset is not a company's live or current customer base.
- A model learns statistical associations; it does not explain why a particular
  customer will leave and does not prove that an intervention will help.
- A single random split and three metrics are a starting point, not enough to
  establish production reliability, fairness, calibration, or business value.
- The default 0.5 threshold was not selected using the costs of false alarms
  and missed churn.
- The drift script compares input feature distributions. It does not monitor
  live API traffic, store requests, compare prediction outcomes, or retrain
  automatically.
- The API does not persist requests. Adding storage would require an explicit
  privacy/security design, access controls, retention policy, and suitable
  customer consent/legal basis.
- The prediction API has no authentication. The supplied Docker Compose
  configuration binds to localhost to avoid exposing it to other machines by
  default; do not make it publicly reachable without adding authentication,
  TLS, and appropriate network controls.
- The API loads the model with `joblib`, which is Python object
  deserialization. Only load model files from trusted sources and protect
  write access to the model artifact.
- Docker packaging and CI configuration are included, but Docker was not
  available in the development environment for a local container build.
- Joblib model files are Python serialization artifacts and must only be
  loaded from trusted sources.

Before real business use, validate on representative and recent data, evaluate
the model by relevant customer groups, choose a threshold with business
stakeholders, monitor actual outcomes and drift, and establish privacy,
security, governance, and rollback procedures.

## 12. Quick glossary

- **Churn**: a customer ending or not renewing a service relationship.
- **Feature**: an input column used by a model.
- **Target/label**: the known outcome the model learns to predict.
- **Training**: fitting model parameters using examples with known outcomes.
- **Inference**: using a fitted model to make a prediction for new input.
- **Pipeline**: an ordered chain of feature transformations and a classifier.
- **Experiment/run**: an MLflow record of one model training attempt and its
  settings, results, and artifacts.
- **Model registry**: a named collection of model versions tracked by MLflow.
- **Drift**: a change in input data distributions compared with a reference.
- **CI**: automatically running checks, such as tests, when code changes.
