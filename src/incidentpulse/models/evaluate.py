import pandas as pd

from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

def evaluate_predictions(
        y_true: pd.Series,
        y_pred: pd.Series,
) -> dict:
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }

def false_positives_per_hour(
        features: pd.DataFrame,
        y_true: pd.Series,
        y_pred: pd.Series,
) -> float:
    false_positives = ((y_true == 0) & (y_pred == 1)).sum()
    start = features["window_start"].min()
    end= features["window_start"].max()

    hours = max((end - start).total_seconds() / 3600, 1)

    return round(float(false_positives / hours), 4)

