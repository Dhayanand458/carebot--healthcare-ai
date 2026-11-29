# CareBot Healthcare AI — Baseline Model Report

## Dataset
- Source: `data/aiml_healthcare_symptoms.csv`
- Records after duplicate removal: 800
- Training records: 640
- Testing records: 160
- Diagnosis categories: 8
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
- Accuracy: 0.8250
- Macro precision: 0.8285
- Macro recall: 0.8250
- Macro F1-score: 0.8233

## Classification Report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Anaemia | 0.8421 | 0.8000 | 0.8205 | 20 |
| Gastroenteritis | 0.7500 | 0.7500 | 0.7500 | 20 |
| Healthy | 0.7826 | 0.9000 | 0.8372 | 20 |
| Hypertension | 0.6800 | 0.8500 | 0.7556 | 20 |
| Influenza | 0.8235 | 0.7000 | 0.7568 | 20 |
| Migraine | 0.7500 | 0.6000 | 0.6667 | 20 |
| Pneumonia | 1.0000 | 1.0000 | 1.0000 | 20 |
| Type2Diabetes | 1.0000 | 1.0000 | 1.0000 | 20 |

## Limitations and Responsible Use
This is an experimental baseline using the supplied structured
symptom dataset. It is not a clinical decision system and must
not be used to diagnose or treat patients.

The dataset does not contain doctor voice transcripts or clinical
notes. Therefore, this experiment does not implement the
clinical-note summarisation requirement. Further validation on
appropriate, approved clinical-note test data is required.
