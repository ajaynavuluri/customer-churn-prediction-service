# Customer Churn Prediction Service

A reproducible machine-learning project that trains and compares logistic
regression, random forest, and gradient boosting models on IBM's public Telco
Customer Churn dataset. It tracks experiments and registers the selected model
with MLflow, serves predictions with FastAPI, and can create Evidently data
drift reports. The CSV is fetched from a public
[Telco churn dataset mirror](https://github.com/alexeygrigorev/mlbookcamp-code/tree/master/chapter-03-churn-prediction);
the original dataset is commonly attributed to IBM.

For a beginner-friendly explanation of the purpose, workflow, model results,
technology choices, API usage, and limitations, see the
[complete project guide](PROJECT_GUIDE.md).

## Requirements

- Python 3.10+
- Docker (optional)
- Internet access the first time the training command downloads the dataset

## Install and train

From the project root, create and activate a virtual environment, then install
the project:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Train all three models, compare held-out ROC AUC, save the selected pipeline to
`artifacts/churn_model.joblib`, and register it in the local MLflow registry:

```powershell
python -m churn_service.train
```

The CSV is downloaded to `data/raw/telco_customer_churn.csv` on first run.
Training metrics are stored in the `mlflow.db` SQLite database, with MLflow
model files in the local `mlruns/` directory.
The selected model is also saved for the API at `artifacts/churn_model.joblib`.
Open the experiment UI in another terminal with:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then visit `http://127.0.0.1:5000`.

To use a local dataset or change output locations, set `DATASET_PATH`,
`ARTIFACT_DIR`, or `MLFLOW_TRACKING_URI`.

## Run the API

Train the model first, then start the server:

```powershell
uvicorn churn_service.api:app --reload
```

- `GET /health` reports whether a model artifact is available.
- `POST /predict` predicts one customer.
- `POST /predict/batch` predicts up to 500 customers.
- `GET /docs` opens the interactive API documentation.

Example request body for `/predict`:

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

Responses include a binary churn prediction, its estimated probability, and
the configured `MODEL_VERSION` (default: `local`).

## Docker

Train once on the host, then build and run the API container:

```powershell
python -m churn_service.train
docker compose up --build
```

The compose service mounts `artifacts/` read-only and serves on
`http://localhost:8000`. The image intentionally does not download data or
train at build time.

## Data drift report

Supply a reference CSV and a current CSV with the same Telco dataset columns.
The report excludes the target and customer identifier:

```powershell
python -m churn_service.drift --reference data/raw/telco_customer_churn.csv --current path\to\current.csv
```

The HTML report is written to `reports/data_drift.html` by default. Override
the destination with `--output`.

## Tests

```powershell
python -m pytest
```

GitHub Actions runs the test suite on pushes and pull requests.
