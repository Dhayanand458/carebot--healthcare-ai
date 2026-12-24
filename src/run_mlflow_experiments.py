
"""Run and log three CareBot Random Forest experiments with MLflow."""

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# --------------------------------------------------
# Paths and MLflow configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "aiml_healthcare_symptoms.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
TRACKING_DB = ROOT / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB}")
mlflow.set_experiment("CareBot-RandomForest-Experiments")


# --------------------------------------------------
# Experiment configurations
# --------------------------------------------------

CONFIGS = {
    "A_baseline": {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_leaf": 1,
    },
    "B_balanced": {
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_leaf": 2,
    },
    "C_deeper": {
        "n_estimators": 500,
        "max_depth": 20,
        "min_samples_leaf": 1,
    },
}


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():

    RESULTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # 1. Load and validate dataset
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates().copy()

    if "Diagnosis" not in df.columns:
        raise ValueError("Diagnosis target column is missing.")

    if df["Diagnosis"].isna().any():
        raise ValueError("Diagnosis target contains missing values.")

    # 2. Separate features and target
    X = df.drop(columns=["Patient_ID", "Diagnosis"])
    y = df["Diagnosis"]

    categorical_features = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    # 3. Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("CAREBOT MLflow EXPERIMENTS")
    print("=" * 55)
    print(f"Dataset records: {len(df)}")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Features: {X.shape[1]}")
    print(f"MLflow database: {TRACKING_DB}")

    results = []

    # 4. Train and log each configuration
    for name, params in CONFIGS.items():

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_features,
                ),
                (
                    "numeric",
                    "passthrough",
                    numeric_features,
                ),
            ]
        )

        model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        **params,
                        random_state=42,
                        class_weight="balanced",
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        with mlflow.start_run(run_name=name) as run:

            print(f"\nRunning experiment: {name}")

            # Train
            model.fit(X_train, y_train)

            # Predict
            predictions = model.predict(X_test)

            # Evaluate
            metrics = {
                "accuracy": float(
                    accuracy_score(y_test, predictions)
                ),
                "precision_macro": float(
                    precision_score(
                        y_test,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "recall_macro": float(
                    recall_score(
                        y_test,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )
                ),
                "f1_macro": float(
                    f1_score(
                        y_test,
                        predictions,
                        average="macro",
                        zero_division=0,
                    )
                ),
            }

            # Log hyperparameters.
            # Convert None to a string because MLflow parameters
            # must have string-compatible values.
            logged_params = {
                key: str(value) if value is None else value
                for key, value in params.items()
            }

            logged_params.update({
                "random_state": 42,
                "class_weight": "balanced",
                "test_size": 0.20,
                "training_records": len(X_train),
                "testing_records": len(X_test),
                "dataset": DATA_PATH.name,
                "feature_count": X.shape[1],
            })

            mlflow.log_params(logged_params)
            mlflow.log_metrics(metrics)

            # Classification report
            report = classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            )

            # Confusion matrix
            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=model.classes_,
            )

            report_path = (
                RESULTS_DIR / f"{name}_classification_report.json"
            )

            matrix_path = (
                RESULTS_DIR / f"{name}_confusion_matrix.csv"
            )

            report_path.write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

            pd.DataFrame(
                matrix,
                index=model.classes_,
                columns=model.classes_,
            ).to_csv(matrix_path)

            # Log evaluation artifacts
            mlflow.log_artifact(str(report_path))
            mlflow.log_artifact(str(matrix_path))

            # Log the trained model.
            # Trust only the specific scikit-learn tree type
            # required by this locally trained Random Forest.
            mlflow.sklearn.log_model(
                model,
                name="model",
                skops_trusted_types=[
                    "sklearn.tree._tree.Tree"
                ],
            )

            # Store run information
            result = {
                "run_name": name,
                "run_id": run.info.run_id,
                **params,
                **metrics,
            }

            results.append(result)

            print(f"Run ID: {run.info.run_id}")

            for metric_name, metric_value in metrics.items():
                print(f"{metric_name}: {metric_value:.4f}")

    # 5. Compare experiments
    summary = pd.DataFrame(results)

    summary = summary.sort_values(
        by="f1_macro",
        ascending=False,
    )

    summary_path = RESULTS_DIR / "mlflow_experiment_summary.csv"

    summary.to_csv(summary_path, index=False)

    # 6. Save the best model information
    best_result = summary.iloc[0].to_dict()

    best_run_id = best_result["run_id"]

    best_model = mlflow.sklearn.load_model(
        f"runs:/{best_run_id}/model"
    )

    joblib.dump(
        best_model,
        MODELS_DIR / "best_mlflow_model.joblib",
    )

    best_result_path = RESULTS_DIR / "best_mlflow_run.json"

    best_result_path.write_text(
        json.dumps(best_result, indent=2, default=str),
        encoding="utf-8",
    )

    # 7. Display final results
    print("\n" + "=" * 65)
    print("MLFLOW EXPERIMENT COMPARISON")
    print("=" * 65)

    print(summary.to_string(index=False))

    print("\nBEST CONFIGURATION")
    print("-" * 40)
    print(f"Experiment: {best_result['run_name']}")
    print(f"Run ID: {best_run_id}")
    print(f"Macro F1: {best_result['f1_macro']:.4f}")
    print(f"Accuracy: {best_result['accuracy']:.4f}")

    print("\nSAVED OUTPUTS")
    print("-" * 40)
    print("results/mlflow_experiment_summary.csv")
    print("results/best_mlflow_run.json")
    print("models/best_mlflow_model.joblib")
    print("mlflow.db")

    print("\nAll three MLflow experiments completed.")


if __name__ == "__main__":
    main()
