
# CareBot Healthcare AI — Week 7
## LLM Summary Paragraph Generation

### 1. Objective
Generate concise summary paragraphs from the supplied healthcare test scenarios using a local Large Language Model (LLM).

### 2. Dataset
- Source: data/aiml_healthcare_test_cases.txt
- Dataset version: provided 10 test cases
- Total scenarios: 10
- Categories: healthcare triage, diabetes screening, hypertension, anaemia, healthy baseline, model validation, model evaluation, explainability and data split validation.

### 3. Model and Configuration
- LLM: Qwen 2.5 (0.5B)
- Runtime: Ollama
- Temperature: 0
- Seed: 42
- Input: Structured healthcare test scenarios
- Output: One concise summary paragraph per scenario.

### 4. Results

| Metric | Result |
|---|---:|
| Test cases processed | 10 |
| Successful LLM calls | 10 |
| Original summaries manually audited | 10 |
| Original summaries passing audit | 4 |
| Original summaries failing audit | 6 |
| Manual audit pass rate | 40% |
| Reviewed summaries generated | 10 |
| Average LLM latency | 2.045 seconds |

### 5. Evaluation
Generated paragraphs were manually compared with the original scenario inputs.

Six original outputs contained unsupported interpretations, omitted important calculations or misrepresented the supplied information.

A second set of ten source-grounded summaries was prepared and reviewed. These summaries preserve the supplied scenario facts without independently asserting diagnoses or treatment recommendations.

### 6. Deliverables
- src/summarize_with_llm.py
- src/review_week7_summaries.py
- results/week7_summary_results.json
- results/week7_summary_metrics.json
- results/week7_reviewed_summaries.json
- results/week7_review_metrics.json

### 7. Limitations
The dataset contains ten structured test scenarios, not real clinical notes or doctor voice transcripts.

The manual audit is based on a small illustrative dataset and is not clinical validation. The keyword-based validation check is not a guarantee of factual accuracy. Human review remains necessary before any healthcare use.

### 8. Conclusion
The Qwen 2.5 0.5B model successfully generated paragraphs for all ten scenarios. Manual evaluation identified factuality and completeness limitations, with four of ten original summaries passing the audit. Ten reviewed, source-grounded summaries were subsequently prepared.

The work demonstrates an experimental LLM summarisation pipeline with documented evaluation, reproducibility settings and limitations.

