import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def fit_predict_isolation_forest(
        features: pd.DataFrame,
        contamination: float = 0.05,
) -> tuple[pd.Series, pd.Series]:
    """
    Fits an Isolation Forest model to the given features and returns the anomaly predictions.

    Args:
        features (pd.DataFrame): The input DataFrame containing the features for anomaly detection.
        contamination (float): The proportion of anomalies in the dataset.

    Returns:
        pd.Series: A Series containing the anomaly predictions (1 for anomaly, 0 for normal).
        IsolationForest: The fitted Isolation Forest model.
    """
    ignore_cols = {
        "window_start",
        "is_anomaly_window",
        "anomaly_count",
    }

    feature_cols = [col for col in features.columns if col not in ignore_cols]

    X = features[feature_cols].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=30
    )

    raw_preds = model.fit_predict(X_scaled)
    scores = -model.score_samples(X_scaled)

    preds = pd.Series((raw_preds == -1).astype(int), index=features.index)
    score_series = pd.Series(scores, index=features.index)

    return preds, score_series
