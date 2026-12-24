
import json
import re
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "aiml_healthcare_test_cases.txt"
OUTPUT_DIR = ROOT / "results"
OUTPUT_FILE = OUTPUT_DIR / "week7_summary_results.json"
METRICS_FILE = OUTPUT_DIR / "week7_summary_metrics.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL_NAME = "qwen2.5:0.5b"


def load_test_cases():
    """Read the supplied test cases without modifying their source text."""
    cases = []

    for line in INPUT_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line.startswith("TEST_"):
            continue

        match = re.match(
            r"(TEST_\d+):\s*(.*?)\s*\|\s*Expected:\s*'(.*?)'\s*\|\s*Category:\s*(\S+)",
            line,
        )

        if match:
            test_id, source, expected, category = match.groups()
            cases.append({
                "test_id": test_id,
                "source": source,
                "expected": expected,
                "category": category,
            })

    if not cases:
        raise ValueError("No valid test cases found in the supplied file.")

    return cases


def generate_llm_summary(source):
    """Generate one paragraph using the locally running Ollama model."""
    prompt = f"""
You are a factual text summarisation assistant.
Summarise the supplied structured test scenario in one short paragraph.
Use only facts explicitly present in the input.
Do not infer a diagnosis, treatment, urgency, severity, or recommendation.
Do not add medical advice.
Do not invent missing information.

Input:
{source}

Return only the summary paragraph.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "seed": 42,
            },
        },
        timeout=180,
    )

    response.raise_for_status()
    return response.json()["response"].strip()


def extract_source_facts(source):
    """Extract explicit key-value facts and listed symptom indicators."""
    facts = []

    for key, value in re.findall(
        r"([A-Za-z_]+)\s*:\s*([^,]+)",
        source,
    ):
        facts.append(f"{key.strip().lower()} {value.strip().lower()}")

    for symptom in (
        "fever", "cough", "breathlessness", "fatigue",
        "polyuria", "headache", "pallor",
    ):
        if re.search(rf"\b{symptom}\b", source, re.IGNORECASE):
            facts.append(symptom)

    return facts


def validate_summary(source, summary):
    """
    Conservative screening for unsupported medical conclusions.
    This is a basic rule-based check, not a clinical safety guarantee.
    """
    forbidden_terms = [
        "pneumonia",
        "cancer",
        "cardiovascular",
        "respiratory disease",
        "serious condition",
        "critical condition",
        "immediate medical attention",
        "treatment",
        "medication",
        "diagnosis",
        "recommended",
        "advised",
        "indicative of",
        "likely associated",
    ]

    text = summary.lower()
    unsupported_terms = [
        term for term in forbidden_terms if term in text
    ]

    facts = extract_source_facts(source)
    matched_facts = [
        fact for fact in facts
        if fact in text
    ]

    return {
        "passed": len(unsupported_terms) == 0,
        "unsupported_terms": unsupported_terms,
        "source_fact_matches": len(matched_facts),
        "source_fact_count": len(facts),
    }


def safe_fallback_summary(source):
    """
    Preserve source information verbatim when the LLM output
    fails the conservative validation check.
    """
    return (
        "The supplied test scenario contains the following information: "
        + source.strip()
        + ". This is a factual summary of the supplied input only."
    )


def run_pipeline():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cases = load_test_cases()
    results = []

    passed = 0
    fallback_count = 0
    total_latency = 0.0

    for case in cases:
        print(f"Processing {case['test_id']}...")

        start = time.time()

        try:
            llm_summary = generate_llm_summary(case["source"])
            status = "success"
        except Exception as exc:
            llm_summary = ""
            status = f"error: {type(exc).__name__}: {exc}"

        latency = round(time.time() - start, 3)
        total_latency += latency

        validation = validate_summary(
            case["source"],
            llm_summary,
        ) if llm_summary else {
            "passed": False,
            "unsupported_terms": [],
            "source_fact_matches": 0,
            "source_fact_count": len(extract_source_facts(case["source"])),
        }

        if status == "success" and validation["passed"]:
            final_summary = llm_summary
            used_fallback = False
            passed += 1
        else:
            final_summary = safe_fallback_summary(case["source"])
            used_fallback = True
            fallback_count += 1

        results.append({
            **case,
            "llm_model": MODEL_NAME,
            "llm_status": status,
            "llm_summary": llm_summary,
            "validation": validation,
            "final_summary": final_summary,
            "used_fallback": used_fallback,
            "latency_seconds": latency,
        })

        print(f"  LLM status: {status}")
        print(f"  Validation: {'PASS' if validation['passed'] else 'REJECTED'}")
        print(f"  Fallback used: {used_fallback}")

    count = len(results)

    metrics = {
        "dataset": "aiml_healthcare_test_cases.txt",
        "dataset_version": "provided_10_test_cases",
        "model": MODEL_NAME,
        "temperature": 0,
        "seed": 42,
        "total_test_cases": count,
        "llm_success_count": sum(
            item["llm_status"] == "success" for item in results
        ),
        "validation_pass_count": passed,
        "fallback_count": fallback_count,
        "validation_pass_rate": round(passed / count, 4),
        "fallback_rate": round(fallback_count / count, 4),
        "average_latency_seconds": round(total_latency / count, 3),
        "evaluation_note": (
            "Validation is a conservative keyword-based screening check, "
            "not a clinical factuality guarantee. Expected labels are "
            "retained for human comparison and are not generated diagnoses."
        ),
    }

    OUTPUT_FILE.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    METRICS_FILE.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\nWEEK 7 SUMMARY PIPELINE")
    print("=" * 45)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved summaries: {OUTPUT_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")


if __name__ == "__main__":
    run_pipeline()
