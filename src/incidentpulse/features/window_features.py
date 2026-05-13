import pandas as pd

def build_window_features(df: pd.DataFrame, window: str = "5min") -> pd.DataFrame:
    """
    Builds window features for the given DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame containing log data.
        window (str): The size of the window to use for feature extraction.

    Returns:
        pd.DataFrame: A DataFrame containing the extracted window features.
    """
    if df.empty:
        return pd.DataFrame()

    required = {"ts", "is_anomaly", "template"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    temp = df.copy()
    temp = temp.set_index("ts")

    base = temp.resample(window).agg(
        total_logs=("message", "count"),
        anomaly_count=("is_anomaly", "sum"),
        unique_templates=("template", "nunique"),
    )

    base["is_anomaly_window"] = (base["anomaly_count"] > 0).astype(int)

    template_counts = (
        temp.groupby([pd.Grouper(freq=window), "template"])
        .size()
        .unstack(fill_value=0)
    )

    top_templates = template_counts.sum().sort_values(ascending=False).head(50).index
    template_counts = template_counts[top_templates]
    template_counts.columns = [f"template_count_{i}" for i in range(len(template_counts.columns))]

    features = base.join(template_counts, how="left").fillna(0)

    features["logs_rolling_mean_1h"] = features["total_logs"].rolling(12, min_periods=1).mean()
    features["logs_rolling_std_1h"] = features["total_logs"].rolling(12, min_periods=1).std().fillna(0)

    features["logs_zscore"] = (
        (features["total_logs"] - features["logs_rolling_mean_1h"])
        / features["logs_rolling_std_1h"].replace(0, 1)
    )

    features = features.reset_index().rename(columns={"ts": "window_start"})
    return features
