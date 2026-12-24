
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "results" / "week7_summary_results.json"
OUTPUT_FILE = ROOT / "results" / "week7_reviewed_summaries.json"
METRICS_FILE = ROOT / "results" / "week7_review_metrics.json"

# Source-grounded summaries manually reviewed against the supplied scenarios.
REVIEWED_SUMMARIES = {
    "TEST_1": "The scenario describes a 45-year-old person with fever, cough and breathlessness. The recorded SpO2 is 93% and blood pressure is 128/82.",
    "TEST_2": "The scenario records a BMI of 31.4, glucose of 148, HbA1c of 7.2, fatigue and polyuria. These are the supplied screening inputs; no independent diagnosis is established by this summary.",
    "TEST_3": "The recorded systolic blood pressure is 158 and diastolic pressure is 98. The person is 55 years old and has a headache.",
    "TEST_4": "The scenario records haemoglobin of 9.2 g/dL, fatigue and pallor in a 28-year-old female.",
    "TEST_5": "The scenario records SpO2 of 97, no fever, no cough, glucose of 85, BMI of 22.4 and age 30.",
    "TEST_6": "The model produced a positive diabetes prediction for a scenario with glucose of 78 and HbA1c of 5.1. This records the model output and supplied measurements; it does not establish that the person has diabetes.",
    "TEST_7": "In a batch of 100 patients, 68 were correctly classified, corresponding to an observed accuracy of 68%.",
    "TEST_8": "The supplied SHAP contributions are Glucose +0.42, BMI +0.31, Age +0.18 and Gender -0.04. Glucose has the largest positive contribution among the listed features.",
    "TEST_9": "For 800 records split into 70% training, 15% validation and 15% testing, the resulting counts are 560 training, 120 validation and 120 testing records.",
    "TEST_10": "The supplied disease-screening model evaluation reports an AUC-ROC score of 0.91. This summary records the reported metric and does not independently establish clinical readiness."
}

# Manual audit of the original LLM outputs.
# A pass means the generated paragraph preserved the source without
# a material unsupported assertion or omission for this test.
AUDIT = {
    "TEST_1": False,
    "TEST_2": False,
    "TEST_3": True,
    "TEST_4": True,
    "TEST_5": True,
    "TEST_6": False,
    "TEST_7": False,
    "TEST_8": False,
    "TEST_9": False,
    "TEST_10": True,
}


def main():
    original = json.loads(INPUT_FILE.read_text(encoding="utf-8"))

    reviewed = []
    for item in original:
        test_id = item["test_id"]
        reviewed.append({
            "test_id": test_id,
            "category": item["category"],
            "source": item["source"],
            "expected": item["expected"],
            "original_llm_summary": item["llm_summary"],
            "manual_audit_pass": AUDIT[test_id],
            "reviewed_summary": REVIEWED_SUMMARIES[test_id],
            "review_method": "manual source-grounded review",
        })

    total = len(reviewed)
    passed = sum(AUDIT.values())

    metrics = {
        "dataset": "aiml_healthcare_test_cases.txt",
        "dataset_version": "provided_10_test_cases",
        "model": "qwen2.5:0.5b",
        "temperature": 0,
        "seed": 42,
        "total_cases": total,
        "original_llm_summaries_audited": total,
        "original_llm_manual_audit_pass": passed,
        "original_llm_manual_audit_fail": total - passed,
        "manual_audit_pass_rate": round(passed / total, 4),
        "reviewed_summaries_generated": len(reviewed),
        "evaluation_method": (
            "Manual comparison of generated paragraphs against supplied "
            "scenario inputs. This is a small illustrative test set, "
            "not clinical validation."
        ),
        "limitation": (
            "Manual audit labels are reviewer judgements. The reviewed "
            "summaries preserve supplied scenario facts and do not "
            "validate diagnoses or treatment recommendations."
        ),
    }

    OUTPUT_FILE.write_text(
        json.dumps(reviewed, indent=2),
        encoding="utf-8",
    )
    METRICS_FILE.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("WEEK 7 MANUAL SUMMARY REVIEW")
    print("=" * 40)
    print(json.dumps(metrics, indent=2))
    print("\nSaved:", OUTPUT_FILE)
    print("Saved:", METRICS_FILE)


if __name__ == "__main__":
    main()
