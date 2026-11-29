# CareBot Healthcare AI

## Project Overview

CareBot Healthcare AI is an AI/ML project focused on healthcare-related data processing, machine learning, Natural Language Processing (NLP), and clinical information summarisation.

The project aims to develop a structured healthcare AI system using the datasets and requirements provided for the internship.

## Project Objectives

- Explore and preprocess healthcare datasets.
- Develop symptom-based classification approaches.
- Explore chatbot intent recognition.
- Investigate clinical information extraction.
- Explore LLM-based clinical note summarisation.
- Evaluate system performance using suitable metrics and test cases.
- Follow responsible AI practices for healthcare applications.

## Dataset Description

The project uses three supplied datasets:

1. `aiml_healthcare_symptoms.csv` — Healthcare records containing symptoms and patient measurements.
2. `aiml_healthcare_test_cases.txt` — Ten predefined healthcare test cases.
3. `aiml_labelled_samples.json` — Labelled healthcare chatbot text examples.

Detailed dataset information is available in `data/README.md`.

## Proposed System Architecture

The initial architecture consists of:

1. Data input and loading.
2. Data preprocessing.
3. Symptom-based classification.
4. Chatbot intent recognition.
5. Clinical information extraction.
6. Proposed clinical note summarisation.
7. Output validation and evaluation.

The clinical information extraction and summarisation components are proposed based on the project brief and require suitable clinical-note data for implementation.

## Evaluation Metrics

The proposed evaluation metrics include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Entity extraction evaluation.
- JSON output validation.
- Summary factual consistency and human review.

Detailed architecture and evaluation information is available in `docs/architecture.md`.

## Repository Structure

```text
carebot-healthcare-ai/
│
├── README.md
├── .gitignore
│
├── data/
│   ├── aiml_healthcare_symptoms.csv
│   ├── aiml_healthcare_test_cases.txt
│   ├── aiml_labelled_samples.json
│   └── README.md
│
├── docs/
│   ├── research_review.md
│   └── architecture.md
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── extract_entities.py
│   ├── pipeline.py
│   └── train_baseline.py
│
├── models/
│   └── baseline_model.joblib
│
├── results/
│   ├── baseline_metrics.json
│   ├── baseline_report.md
│   └── confusion_matrix.csv
│
└── tests/
    ├── test_pipeline.py
    └── test_baseline.py
```

## Technologies

### Used in the current implementation

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Pytest
- Git and GitHub

### Planned or explored

- spaCy
- MedSpaCy
- Natural Language Processing (NLP)
- Large Language Models (LLMs)
- Matplotlib
- Seaborn

## Responsible AI

- Use the supplied project datasets.
- Avoid real patient-identifiable information.
- Do not treat experimental predictions as medical diagnoses.
- Validate generated information against available input data.
- Keep human healthcare professionals responsible for clinical decisions.

**Project:** CareBot Healthcare AI  
**Internship:** AI/ML Internship — Cynaris Solutions

---

## Week 3: Baseline Model and Evaluation

### Data Preparation

- Loaded and validated the supplied healthcare symptoms dataset.
- Used an 80/20 stratified train-test split.
- Training records: 640.
- Testing records: 160.
- Excluded `Patient_ID` from model features.
- Applied one-hot encoding to categorical features.

### Baseline Model

- Algorithm: Random Forest Classifier.
- Number of trees: 100.
- Random state: 42.
- Class weighting: balanced.

### Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 82.50% |
| Macro Precision | 82.85% |
| Macro Recall | 82.50% |
| Macro F1-score | 82.33% |

### Generated Artifacts

- `models/baseline_model.joblib` — Trained baseline model.
- `results/baseline_metrics.json` — Evaluation metrics.
- `results/confusion_matrix.csv` — Confusion matrix.
- `results/baseline_report.md` — Detailed baseline evaluation report.

### Automated Testing

All 15 automated tests passed successfully.

The tests cover dataset validation, baseline model training, saved evaluation metrics, confusion matrix generation, model artifact creation, and baseline report generation.

### Scope and Limitations

The current baseline model classifies the supplied symptom dataset.

The supplied project files do not include doctor voice transcripts or clinical-note records. Therefore, this experiment does not yet implement or validate the requested clinical-note summarisation pipeline.

The baseline model is experimental and must not be used for clinical diagnosis or treatment decisions. Further development requires suitable clinical-note data and appropriate validation.
