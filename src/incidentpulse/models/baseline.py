import pandas as pd

def predict_zscore_anomalies(
        features: pd.DataFrame, 
        threshold: float = 3.0,
) -> pd.Series:
    """
    flags windows where the logs_zscore exceeds the given threshold as anomalies.
    """
    if "logs_zscore" not in features.columns:
        raise ValueError("Missing required column: logs_zscore")
    
    return (features["logs_zscore"].abs() > threshold).astype(int)