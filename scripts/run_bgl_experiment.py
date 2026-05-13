from pathlib import Path
import argparse

from incidentpulse.data.bgl_loader import load_bgl
from incidentpulse.features.window_features import build_window_features
from incidentpulse.models.baseline import predict_zscore_anomalies
from incidentpulse.models.isolation_forest import fit_predict_isolation_forest
from incidentpulse.models.evaluate import evaluate_predictions, false_positives_per_hour
from incidentpulse.features.log_template import normalize_log_message

def main():
    args = argparse.ArgumentParser(description="Run BGL anomaly detection experiment")

    args.add_argument("--bgl_path", type=str, required=True, help="Path to the BGL dataset file")
    args.add_argument("--window_size", type=str, default="5min", help="Window size for feature extraction (e.g., '5min', '1h')")
    args.add_argument("--contamination", type=float, default=0.05, help="Contamination level for Isolation Forest (proportion of anomalies)")   

    parsed_args = args.parse_args()
    print("Loading BGL dataset...")
    df = load_bgl(parsed_args.bgl_path)

    print(f"Loaded {len(df):,} log rows")
    print(f"Anomaly rows: {df['is_anomaly'].sum():,}")


    print("Extracting templates...")
    df["template"] = df["message"].apply(normalize_log_message)

    print("Building window features...")

    features = build_window_features(df, window="5min")

    y_true = features["is_anomaly_window"]

    print("Running Z-score baseline...")
    z_preds = predict_zscore_anomalies(features, threshold=3.0)
    z_metrics = evaluate_predictions(y_true, z_preds)
    z_metrics["false_positives_per_hour"] = false_positives_per_hour(features, y_true, z_preds)

    print("Z-score baseline metrics:")
    print(z_metrics)

    print("Running Isolation Forest...")
    iso_preds, iso_scores = fit_predict_isolation_forest(features, contamination=parsed_args.contamination)
    iso_metrics = evaluate_predictions(y_true, iso_preds)
    iso_metrics["false_positives_per_hour"] = false_positives_per_hour(features, y_true, iso_preds)
    
    print("Isolation Forest metrics:")
    print(iso_metrics)

    features["zscore_pred"] = z_preds
    features["isolation_forest_pred"] = iso_preds
    features["isolation_forest_score"] = iso_scores

    output_path = Path("data/processed/bgl_window_features.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False)

    print(f"\nSaved predictions to {output_path}")

if __name__ == "__main__":
    main()
    