"""Add 20 dummy demo patients (some with several visits) to the app database.

Run once from the module5_whatif folder:
    python seed_patients.py

All names, phone numbers and lab values are invented for demonstration. The risk level is
calculated live by YOUR trained model, so nothing in the doctor's notes depends on it.
Run it again safely: patients that already exist are skipped.
"""
import json
import pickle
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

import db

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent / "models"
with open(MODELS / "features.json") as f:
    features = json.load(f)
with open(MODELS / "config.json") as f:
    threshold = json.load(f)["threshold"]
with open(MODELS / "rf_model.pkl", "rb") as f:
    model = pickle.load(f)


def estimate_gfr(sc, age):
    return round(141 * min(sc / 0.9, 1) ** -0.411 * max(sc / 0.9, 1) ** -1.209 * 0.993 ** age, 1)


def stage_of(gfr):
    if gfr >= 90: return "Stage 1"
    if gfr >= 60: return "Stage 2"
    if gfr >= 30: return "Stage 3"
    if gfr >= 15: return "Stage 4"
    return "Stage 5"


def v(age, al, su, bgr, bu, sc, hemo, pcv, wbcc, htn):
    return dict(age=age, al=al, su=su, bgr=bgr, bu=bu, sc=sc, hemo=hemo, pcv=pcv, wbcc=wbcc, htn=htn)


# name, gender, phone, [(days_ago, values, doctor's note), ...]  (oldest visit first)
PATIENTS = [
 ("Rohan Mehta", "Male", "9000000101", [(0, v(28, 0, 0, 92, 14, 0.9, 15.2, 46, 6800, 0),
   "Routine health check. No symptoms. All values within reference range. Advised annual review and adequate hydration.")]),
 ("Ananya Iyer", "Female", "9000000102", [(0, v(34, 0, 0, 98, 16, 0.8, 13.4, 41, 7200, 0),
   "Pre-employment screening. Normal renal profile. Continue balanced diet and regular exercise.")]),
 ("Suresh Naidu", "Male", "9000000103", [(0, v(45, 0, 0, 105, 18, 1.0, 14.8, 44, 7600, 0),
   "Family history of diabetes. Fasting values satisfactory. Advised weight control and repeat screening in 12 months.")]),
 ("Kavitha Rao", "Female", "9000000104", [(0, v(52, 0, 0, 110, 19, 1.0, 12.8, 39, 8000, 0),
   "Mild fatigue reported. Haemoglobin at lower end of normal. Dietary iron advised; repeat blood count in 3 months.")]),
 ("Imran Sheikh", "Male", "9000000105", [(0, v(39, 1, 0, 118, 24, 1.2, 14.0, 42, 8200, 0),
   "Trace albuminuria on dipstick with otherwise normal values. Likely transient. Repeat urine albumin in 4 to 6 weeks.")]),
 ("Lakshmi Devi", "Female", "9000000106", [(0, v(58, 1, 1, 165, 28, 1.1, 13.0, 40, 8800, 1),
   "Known hypertension, borderline glycaemic control. Blood pressure and sugar optimisation advised. Review in 3 months.")]),
 ("Prakash Kumar", "Male", "9000000107", [(0, v(61, 2, 2, 190, 34, 1.4, 12.2, 38, 9400, 1),
   "Type 2 diabetes with hypertension for 10 years. Persistent albuminuria. Consider renin-angiotensin blockade; tighten glycaemic control.")]),
 ("Meena Krishnan", "Female", "9000000108", [(0, v(47, 3, 2, 150, 45, 1.6, 11.0, 34, 9800, 1),
   "Ankle swelling for two weeks. Moderate albuminuria with early anaemia. Low-salt diet advised; repeat renal function in 4 weeks.")]),
 ("Arjun Reddy", "Male", "9000000109", [(0, v(66, 2, 1, 140, 52, 1.9, 10.8, 33, 10200, 1),
   "Long-term analgesic use. Reduced renal function. Advised to stop NSAIDs; nephrology opinion requested.")]),
 ("Farah Khan", "Female", "9000000110", [(0, v(54, 3, 3, 210, 60, 2.1, 10.2, 31, 11000, 1),
   "Poorly controlled diabetes with significant proteinuria. Anaemia work-up started. Early nephrology referral advised.")]),
 ("Gopal Verma", "Male", "9000000111", [(0, v(71, 3, 0, 128, 78, 2.8, 9.6, 29, 10400, 1),
   "Elderly patient with markedly raised urea and creatinine. Dietary protein review and medication reconciliation. Monitor fortnightly.")]),
 ("Savitha Menon", "Female", "9000000112", [(0, v(63, 4, 2, 175, 85, 3.2, 9.0, 27, 11800, 1),
   "Heavy proteinuria, anaemia and hypertension. Evaluate for secondary causes. Refer to nephrology for co-management.")]),
 ("Ramesh Babu", "Male", "9000000113", [(0, v(57, 4, 3, 220, 96, 4.1, 8.4, 25, 12600, 1),
   "Advanced diabetic kidney disease. Fluid and electrolyte monitoring advised. Discuss renal replacement planning with the nephrologist.")]),
 ("Nirmala Shetty", "Female", "9000000114", [(0, v(69, 4, 1, 160, 110, 5.2, 7.8, 23, 13400, 1),
   "Severely reduced renal function with symptomatic anaemia. Urgent nephrology review. Avoid nephrotoxic drugs.")]),
 ("Harish Gowda", "Male", "9000000115", [(0, v(49, 4, 3, 240, 120, 6.8, 7.2, 22, 14200, 1),
   "Kidney failure range. Urgent admission and dialysis assessment advised. Family counselled.")]),
 ("Deepa Nair", "Female", "9000000116", [(0, v(31, 3, 0, 100, 20, 0.8, 10.5, 32, 7400, 0),
   "Young patient with normal creatinine but heavy albuminuria and anaemia. Filtration is preserved, so repeat urine tests and investigate the cause.")]),
 ("Vikram Singh", "Male", "9000000117", [(0, v(42, 4, 1, 115, 22, 0.9, 11.0, 33, 7800, 1),
   "Normal creatinine but newly detected hypertension with marked albuminuria. Early kidney damage cannot be excluded; close follow-up arranged.")]),
 ("Sunita Patil", "Female", "9000000118", [
   (180, v(55, 3, 2, 200, 62, 2.0, 9.8, 30, 10800, 1),
    "First visit: uncontrolled diabetes and hypertension with raised creatinine. Insulin regimen revised, antihypertensive started, diet counselling given."),
   (90, v(55, 2, 1, 160, 44, 1.6, 11.0, 34, 9400, 1),
    "Follow-up: good adherence. Sugar and creatinine improving. Continue current treatment."),
   (0, v(55, 1, 0, 130, 32, 1.3, 12.2, 37, 8600, 1),
    "Marked improvement over six months. Albuminuria reduced and haemoglobin recovering. Continue treatment; review in 3 months.")]),
 ("Anil Joshi", "Male", "9000000119", [
   (180, v(60, 1, 0, 130, 30, 1.2, 13.2, 40, 8200, 0),
    "Baseline visit. Values acceptable apart from trace albuminuria. Lifestyle advice given."),
   (90, v(60, 2, 1, 150, 42, 1.7, 11.8, 36, 9200, 1),
    "Deterioration since last visit with new hypertension. Medication review and repeat tests advised."),
   (0, v(60, 3, 2, 185, 66, 2.6, 10.2, 31, 10800, 1),
    "Continued decline in renal function. Nephrology referral made; avoid nephrotoxic medicines and tighten blood pressure control.")]),
 ("Pooja Hegde", "Female", "9000000120", [
   (120, v(36, 1, 0, 150, 26, 1.1, 13.0, 40, 8600, 0),
    "Borderline glucose with trace albuminuria. Lifestyle changes advised: diet, daily walking, weight reduction."),
   (0, v(36, 0, 0, 105, 18, 0.9, 14.0, 43, 7400, 0),
    "Good response to lifestyle changes. Glucose normalised and albuminuria resolved. Continue and review annually.")]),
]

db.init()
doctor = db.verify("doctor", "ckd@123")
if doctor is None:
    raise SystemExit("Demo doctor account not found. Log in once or create the 'doctor' account first.")

now = datetime.now()
added = 0
for name, gender, phone, visits in PATIENTS:
    if db.patient_exists(doctor["id"], name, phone):
        continue
    first = visits[0][1]
    pid = db.add_patient(doctor["id"], name, first["age"], gender, phone)
    for days_ago, vals, note in visits:
        values = {f: vals[f] for f in features}
        prob = float(model.predict_proba(pd.DataFrame([values], columns=features))[0][1])
        gfr = estimate_gfr(values["sc"], values["age"])
        stage = stage_of(gfr)
        db.save_assessment(pid, values, prob, prob >= threshold, gfr, stage, note)
        when = (now - timedelta(days=days_ago)).isoformat(timespec="seconds")
        with db._conn() as c:
            c.execute("UPDATE assessments SET taken_at=? WHERE id=(SELECT MAX(id) FROM assessments WHERE patient_id=?)",
                      (when, pid))
            if days_ago == visits[0][0]:
                c.execute("UPDATE patients SET created_at=? WHERE id=?", (when, pid))
        print(f"{name:16s} {when[:10]}  eGFR {gfr:6.1f}  {stage}  model risk {prob:.2f}")
    added += 1
print(f"Added {added} demo patients.")