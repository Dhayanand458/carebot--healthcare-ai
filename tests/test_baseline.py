import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_has_expected_records():
    df = pd.read_csv(ROOT / "data/aiml_healthcare_symptoms.csv")
    assert len(df) == 800


def test_baseline_training_runs():
    result = subprocess.run(
        [sys.executable, "-m", "src.train_baseline"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Accuracy:" in result.stdout


def test_baseline_metrics_are_saved():
    path = ROOT / "results/baseline_metrics.json"
    assert path.exists()
    metrics = json.loads(path.read_text())
    assert metrics["training_records"] == 640
    assert metrics["testing_records"] == 160
    assert 0 <= metrics["accuracy"] <= 1


def test_confusion_matrix_is_saved():
    path = ROOT / "results/confusion_matrix.csv"
    assert path.exists()
    matrix = pd.read_csv(path, index_col=0)
    assert matrix.shape == (8, 8)
    assert matrix.to_numpy().sum() == 160


def test_trained_model_is_saved():
    path = ROOT / "models/baseline_model.joblib"
    assert path.exists()
    model = joblib.load(path)
    assert hasattr(model, "predict")


def test_baseline_report_is_saved():
    path = ROOT / "results/baseline_report.md"
    assert path.exists()
    report = path.read_text()
    assert "Accuracy: 0.8250" in report
    assert "Limitations and Responsible Use" in report
