
import json
from pathlib import Path
from collections import Counter

import spacy
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "aiml_labelled_samples.json"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

with open(DATA_PATH, "r", encoding="utf-8") as file:
    records = json.load(file)

df = pd.DataFrame(records)

required_columns = {"text", "intent", "confidence"}
if not required_columns.issubset(df.columns):
    raise ValueError("Dataset is missing required columns.")

if df[["text", "intent"]].isnull().any().any():
    raise ValueError("Text or intent contains missing values.")

df["text"] = (
    df["text"].astype(str).str.strip().str.lower()
    .str.replace(r"\s+", " ", regex=True)
)
df["intent"] = df["intent"].astype(str).str.strip()

df = df[(df["text"] != "") & (df["intent"] != "")].copy()

original_count = len(df)
df = df.drop_duplicates(
    subset=["text", "intent"]
).reset_index(drop=True)

nlp = spacy.blank("en")

def spacy_tokenizer(text):
    doc = nlp.make_doc(text)
    return [token.text for token in doc if not token.is_space]

X = df["text"]
y = df["intent"]
class_counts = Counter(y)

if min(class_counts.values()) < 3:
    raise ValueError("At least three examples per intent are required.")

# Keep vectorization inside the pipeline to prevent CV leakage.
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            tokenizer=spacy_tokenizer,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    ),
])

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42,
)

predictions = cross_val_predict(
    pipeline,
    X,
    y,
    cv=cv,
)

metrics = {
    "dataset": "aiml_labelled_samples.json",
    "dataset_version": "provided_sample_data",
    "original_records": original_count,
    "records_after_cleaning": len(df),
    "duplicates_removed": original_count - len(df),
    "number_of_intents": len(class_counts),
    "target": "intent",
    "input_feature": "text",
    "excluded_field": "confidence",
    "model": "TF-IDF and Logistic Regression",
    "tokenizer": "spaCy blank English tokenizer",
    "evaluation": "3-fold stratified cross-validation",
    "random_state": 42,
    "accuracy": accuracy_score(y, predictions),
    "macro_precision": precision_score(
        y, predictions, average="macro", zero_division=0
    ),
    "macro_recall": recall_score(
        y, predictions, average="macro", zero_division=0
    ),
    "macro_f1": f1_score(
        y, predictions, average="macro", zero_division=0
    ),
    "class_distribution": dict(class_counts),
}

with open(RESULTS_DIR / "week8_baseline_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

pd.DataFrame([metrics]).to_csv(
    RESULTS_DIR / "week8_metric_table.csv",
    index=False,
)

with open(
    RESULTS_DIR / "week8_classification_report.txt", "w"
) as file:
    file.write(
        classification_report(y, predictions, zero_division=0)
    )

print("WEEK 8 SPACY BASELINE")
print("---------------------")
print(f"Original records: {original_count}")
print(f"Clean records: {len(df)}")
print(f"Duplicates removed: {original_count - len(df)}")
print(f"Intent categories: {len(class_counts)}")
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Macro Precision: {metrics['macro_precision']:.4f}")
print(f"Macro Recall: {metrics['macro_recall']:.4f}")
print(f"Macro F1: {metrics['macro_f1']:.4f}")
print("\nClass distribution:")

for label, count in sorted(class_counts.items()):
    print(f"{label}: {count}")

print("\nResults saved in the results/ folder.")
