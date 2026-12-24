
# CareBot Healthcare AI — Week 8
## No Real Patient Data Used: Data Preparation and Baseline

### 1. Objective
Prepare the supplied labelled sample dataset, explore its intent categories, and establish a reproducible NLP baseline using spaCy.

### 2. Data and Privacy
- Source: `data/aiml_labelled_samples.json`
- Original records: 42
- Clean records: 40
- Duplicate text-intent pairs removed: 2
- Intent categories: 6
- No real patient records were intentionally collected or used in this exercise.
- The supplied sample data is used as provided for this educational baseline.

### 3. Data Preparation
- Converted text to lowercase.
- Removed leading/trailing whitespace.
- Normalised repeated whitespace.
- Removed duplicate text-intent pairs.
- Preserved the original dataset.
- Used spaCy's blank English tokenizer.

### 4. Target and Model
- Input: `text`
- Target: `intent`
- Excluded field: `confidence`
- Feature extraction: TF-IDF with unigrams and bigrams.
- Classifier: Logistic Regression with balanced class weights.
- Evaluation: 3-fold stratified cross-validation.
- Random state: 42.

### 5. Baseline Metrics

| Metric | Result |
|---|---:|
| Accuracy | 0.7000 |
| Macro precision | 0.7138 |
| Macro recall | 0.6984 |
| Macro F1 | 0.7032 |

Primary metric to improve: Macro F1 (0.7032).

### 6. Class Distribution

| Intent | Records |
|---|---:|
| cold_flu | 7 |
| diabetes | 7 |
| fever | 7 |
| general_query | 6 |
| hypertension | 6 |
| malaria | 7 |

### 7. No-Real-Patient-Data Checklist
- [x] Use the supplied labelled sample dataset.
- [x] Do not import real patient records.
- [x] Do not use identifiable patient names, phone numbers, addresses, or medical record numbers.
- [x] Preserve the original supplied dataset.
- [ ] Check future inputs for personally identifiable information before processing.
- [ ] Confirm that future test notes are synthetic or appropriately de-identified.
- [ ] Check that logs and exported results do not expose personal information.

### 8. Limitations
- The dataset contains only 40 unique text-intent pairs after cleaning.
- It contains intent labels, not diagnosis, medication, or follow-up entity annotations.
- The baseline is an intent classifier, not a clinical named-entity recognition system.
- Cross-validation results on this small dataset may not generalise to real-world inputs.
- No clinical validation has been performed.

### 9. Conclusion
A reproducible spaCy-tokenized intent-classification baseline has been established. The initial macro F1 is 0.7032. Future experiments can attempt to improve this score while maintaining privacy and documenting limitations.
