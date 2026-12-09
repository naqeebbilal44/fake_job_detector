import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from text_utils import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "fake_job_postings.csv"
MODEL_PATH = BASE_DIR / "model" / "model.pkl"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

TEXT_COLUMNS = ["title", "company_profile", "description",
                "requirements", "benefits"]


def load_data():
    if not DATASET_PATH.exists():
        raise SystemExit(f"Dataset not found at {DATASET_PATH}. "
                         "Download fake_job_postings.csv and place it there.")

    df = pd.read_csv(DATASET_PATH)
    print(f"Loaded {len(df)} postings")
    print(f"Genuine: {(df['fraudulent'] == 0).sum()}, "
          f"Fraudulent: {(df['fraudulent'] == 1).sum()}")

    # Join the text columns into one string per posting, then clean it
    combined = df[TEXT_COLUMNS].fillna("").apply(" ".join, axis=1)
    texts = combined.apply(clean_text)
    labels = df["fraudulent"]
    return texts, labels


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
            min_df=3,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
        )),
    ])


def get_top_words(pipeline, count=15):
    """Words with the largest positive/negative weights in the model."""
    words = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = pipeline.named_steps["classifier"].coef_[0]
    ranked = sorted(zip(words, weights), key=lambda pair: pair[1])
    fraud_words = [word for word, _ in ranked[-count:][::-1]]
    genuine_words = [word for word, _ in ranked[:count]]
    return fraud_words, genuine_words


def main():
    texts, labels = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    matrix = confusion_matrix(y_test, predictions)
    fraud_words, genuine_words = get_top_words(pipeline)

    metrics = {
        "total_postings": int(len(texts)),
        "fraudulent_postings": int((labels == 1).sum()),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "accuracy": round(accuracy_score(y_test, predictions), 4),
        "precision": round(precision_score(y_test, predictions), 4),
        "recall": round(recall_score(y_test, predictions), 4),
        "f1_score": round(f1_score(y_test, predictions), 4),
        "confusion_matrix": matrix.tolist(),
        "top_fraud_words": fraud_words,
        "top_genuine_words": genuine_words,
    }

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n--- Results on the test set (fraud = positive class) ---")
    print(f"Accuracy : {metrics['accuracy']}")
    print(f"Precision: {metrics['precision']}")
    print(f"Recall   : {metrics['recall']}")
    print(f"F1-score : {metrics['f1_score']}")
    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print("            Genuine  Fraud")
    print(f"Genuine     {matrix[0][0]:7d}  {matrix[0][1]:5d}")
    print(f"Fraud       {matrix[1][0]:7d}  {matrix[1][1]:5d}")
    print("\nWords the model links most to fraud:", ", ".join(fraud_words))
    print("Words the model links most to genuine:", ", ".join(genuine_words))
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
