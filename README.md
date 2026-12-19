# Intelligent Clinical Decision Support System for Early CKD Detection

A machine-learning system that screens patients for Chronic Kidney Disease (CKD), explains every prediction with SHAP, estimates GFR and CKD stage, and gives doctors a web app to manage patients and visits.

> Decision support only. Not a substitute for a doctor.

## What it does
- Predicts CKD risk (Low / Moderate / High) from 10 lab values using a Random Forest.
- Explains each prediction with SHAP (which values pushed the risk up or down).
- Calculates eGFR with the CKD-EPI equation and assigns a KDIGO stage (1 to 5).
- Doctor login, patient records, visit history and visit comparison (SQLite).
- What-if simulator and a recommendation engine that finds the smallest changes that lower the risk.
- Downloadable PDF report and CSV export for each patient.

## Project structure
| Folder / file | Purpose |
|---|---|
| `module1_preprocessing.ipynb` | Data cleaning, missing values, feature selection |
| `module2_models/` | Model training and comparison |
| `module4_shap/` | SHAP explainability |
| `models/` | Saved model (`rf_model.pkl`), `features.json`, `config.json` |
| `module5_whatif/app.py` | Streamlit application |
| `module5_whatif/db.py` | SQLite database layer (doctors, patients, assessments) |
| `module5_whatif/seed_patients.py` |

## Method
1. **Data:** UCI CKD dataset.
2. **Preprocessing:** missing-value imputation, encoding, 10 features chosen with SelectKBest (chi-square): age, albumin, sugar, random glucose, urea, creatinine, haemoglobin, PCV, WBC count, hypertension.
3. **Split:** stratified 80:20 train/test split.
4. **Class balance:** SMOTE applied only to the training data, inside a pipeline, so the test set stays untouched.
5. **Models compared:** Random Forest, SVM, Gradient Boosting.
6. **Explainability:** SHAP TreeExplainer.
7. **Risk levels:** Low below 0.3, Moderate 0.3 to 0.6, High 0.6 or above.

## Results (leak-free evaluation)
| Model | CV accuracy | Test accuracy | CKD precision | CKD recall |
|---|---|---|---|---|
| Random Forest | 97.2% | 93.8% | 0.98 | 0.92 |
| SVM | 97.8% | 93.8% | 1.00 | 0.90 |
| Gradient Boosting | 97.8% | 97.5% | 0.98 | 0.98 |

Random Forest is used in the app because its accuracy is comparable, it works with SHAP TreeExplainer, and the pipeline was built around it. The test set has 80 patients, so one patient is about 1.25 percentage points.

## How to run
```bash
pip install streamlit pandas numpy scikit-learn imbalanced-learn shap fpdf2 matplotlib
cd module5_whatif
streamlit run app.py
```
Demo login: username `doctor`, password `ckd@123`.

To load demo patients (invented data):
```bash
python seed_patients.py
```
The database file `ckd.db` is created automatically on first run and is not stored in this repository.


## Tech stack
Python, scikit-learn, imbalanced-learn, SHAP, Streamlit, SQLite, FPDF2, pandas, matplotlib.

