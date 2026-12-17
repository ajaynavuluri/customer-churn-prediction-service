import pandas as pd

from churn_service.data import split_features_target
from churn_service.features import build_pipeline, engineer_features
from sklearn.linear_model import LogisticRegression


def sample_customers() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "gender": ["Female", "Male", "Female", "Male"],
            "SeniorCitizen": [0, 1, 0, 0],
            "Partner": ["Yes", "No", "Yes", "No"],
            "Dependents": ["No", "No", "Yes", "No"],
            "tenure": [1, 13, 30, 60],
            "PhoneService": ["Yes"] * 4,
            "MultipleLines": ["No", "Yes", "No", "Yes"],
            "InternetService": ["DSL", "Fiber optic", "DSL", "No"],
            "OnlineSecurity": ["No", "Yes", "Yes", "No internet service"],
            "OnlineBackup": ["Yes", "No", "Yes", "No internet service"],
            "DeviceProtection": ["No", "Yes", "No", "No internet service"],
            "TechSupport": ["No", "No", "Yes", "No internet service"],
            "StreamingTV": ["No", "Yes", "No", "No internet service"],
            "StreamingMovies": ["No", "Yes", "Yes", "No internet service"],
            "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month"],
            "PaperlessBilling": ["Yes", "No", "Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check", "Credit card (automatic)", "Mailed check"],
            "MonthlyCharges": [70.0, 90.0, 55.0, 20.0],
            "TotalCharges": [70.0, 1170.0, 1650.0, 1200.0],
        }
    )


def test_feature_engineering_adds_expected_aggregates():
    result = engineer_features(sample_customers())

    assert result["tenure_group"].tolist() == ["0-12", "13-24", "25-48", "49+"]
    assert result["service_count"].tolist() == [2, 6, 5, 2]
    assert result["charges_per_tenure"].iloc[0] == 70.0


def test_pipeline_fits_and_predicts_probabilities():
    customers = sample_customers()
    pipeline = build_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(customers, [0, 1, 0, 1])

    probabilities = pipeline.predict_proba(customers)
    assert probabilities.shape == (4, 2)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_missing_total_charges_is_preserved_for_pipeline_imputation():
    frame = sample_customers()
    frame["Churn"] = [0, 1, 0, 1]
    frame.loc[0, "TotalCharges"] = float("nan")

    features, target = split_features_target(frame)

    assert len(features) == 4
    assert len(target) == 4
    assert pd.isna(features.loc[0, "TotalCharges"])
