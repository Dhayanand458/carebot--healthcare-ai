
# CareBot Healthcare AI — Week 8
## No Real Patient Data Used: Data Preparation and Baseline

### 1. Objective
Prepare the supplied labelled sample dataset, explore its intent categories, and establish a reproducible NLP baseline using spaCy.


### 2. Dataset Origin and Data Provenance

- Dataset: `aiml_labelled_samples.json`
- Source: Official CareBot Healthcare AI project data pack supplied through the Cynaris Solutions internship portal.
- Official source URL: https://cynarissolutions.com/candidate/client-project-pack/aiml-healthcare/aiml_labelled_samples.json
- The dataset was supplied as labelled sample data for this project. The mentor's AI review also identified it as a synthetic/labelled sample dataset.
- Original records: 42.
- Fields: `text`, `intent`, and `confidence`.
- The records contain short example text phrases and intent labels, rather than full clinical notes.
- No real patient records were independently collected or added by me.
- The supplied file does not include a separate provenance certificate or explicit data-generation statement. Therefore, its synthetic origin is documented based on the official project-pack source and mentor review, not an independent forensic verification.

### 3. Data Privacy Checks

- [x] Used the dataset supplied through the official project pack.
- [x] Inspected the dataset fields and sample records.
- [x] Confirmed the supplied records are short labelled text examples.
- [x] Did not add external patient records or personal medical records.
- [x] Preserved the original dataset.
- [ ] Obtain explicit written confirmation from the project provider that the supplied examples are entirely synthetic and contain no real patient data.
- [ ] Check future inputs for personally identifiable information before processing.
- [ ] Confirm future test notes are synthetic or appropriately de-identified.
- [ ] Check logs and exported results for personal information.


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
