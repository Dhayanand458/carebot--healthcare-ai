"""Train and evaluate the CareBot baseline diagnosis classifier."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "aiml_healthcare_symptoms.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"

TARGET = "Diagnosis"
DROP_COLUMNS = ["Patient_ID", TARGET]


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # 1. Load and validate data
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().copy()

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found.")

    if df[TARGET].isna().any():
        raise ValueError("Target contains missing values.")

    # 2. Separate features and target; exclude patient identifier
    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET]

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()
    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # 3. Preprocess categorical features
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("numeric", "passthrough", numeric_features),
        ]
    )

    # 4. Build baseline classifier
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # 5. Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 6. Train and predict
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # 7. Evaluate
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(
        y_test, predictions, labels=model.classes_
    )

    metrics = {
        "dataset_records": len(df),
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "number_of_features": X.shape[1],
        "diagnosis_categories": sorted(y.unique().tolist()),
        "model": "RandomForestClassifier",
        "n_estimators": 100,
        "random_state": 42,
        "accuracy": accuracy,
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],
        "classification_report": report,
    }

    # 8. Save outputs
    with open(RESULTS_DIR / "baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    pd.DataFrame(
        matrix,
        index=model.classes_,
        columns=model.classes_,
    ).to_csv(RESULTS_DIR / "confusion_matrix.csv")

    joblib.dump(model, MODELS_DIR / "baseline_model.joblib")

    # 9. Generate baseline report
    report_text = f"""# CareBot Healthcare AI — Baseline Model Report

## Dataset
- Source: `data/aiml_healthcare_symptoms.csv`
- Records after duplicate removal: {len(df)}
- Training records: {len(X_train)}
- Testing records: {len(X_test)}
- Diagnosis categories: {len(model.classes_)}
- Patient_ID excluded from model features.

## Methodology
- Train/test split: 80/20
- Stratification: Yes
- Random state: 42
- Model: RandomForestClassifier
- Number of trees: 100
- Categorical preprocessing: OneHotEncoder
- Evaluation: Accuracy, macro precision, macro recall,
  macro F1-score and confusion matrix.

## Results
- Accuracy: {accuracy:.4f}
- Macro precision: {report['macro avg']['precision']:.4f}
- Macro recall: {report['macro avg']['recall']:.4f}
- Macro F1-score: {report['macro avg']['f1-score']:.4f}

## Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
"""

    for label in model.classes_:
        row = report[str(label)]
        report_text += (
            f"| {label} | {row['precision']:.4f} "
            f"| {row['recall']:.4f} | {row['f1-score']:.4f} "
            f"| {int(row['support'])} |\n"
        )

    report_text += """
## Limitations and Responsible Use
This is an experimental baseline using the supplied structured
symptom dataset. It is not a clinical decision system and must
not be used to diagnose or treat patients.

The dataset does not contain doctor voice transcripts or clinical
notes. Therefore, this experiment does not implement the
clinical-note summarisation requirement. Further validation on
appropriate, approved clinical-note test data is required.
"""

    (RESULTS_DIR / "baseline_report.md").write_text(
        report_text, encoding="utf-8"
    )

    print("\nCAREBOT BASELINE MODEL")
    print("=" * 45)
    print(f"Dataset records: {len(df)}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro precision: {report['macro avg']['precision']:.4f}")
    print(f"Macro recall: {report['macro avg']['recall']:.4f}")
    print(f"Macro F1-score: {report['macro avg']['f1-score']:.4f}")
    print("\nConfusion matrix:")
    print(matrix)
    print("\nSaved:")
    print("- results/baseline_metrics.json")
    print("- results/confusion_matrix.csv")
    print("- results/baseline_report.md")
    print("- models/baseline_model.joblib")


if __name__ == "__main__":
    main()
