import io
import json
import pickle
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import re

import streamlit as st
from fpdf import FPDF

import db

MODELS = Path(__file__).resolve().parent.parent / "models"

st.set_page_config(page_title="CKD Decision Support", layout="wide")
db.init()


@st.cache_resource
def load_artifacts():
    with open(MODELS / "rf_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS / "features.json") as f:
        features = json.load(f)
    with open(MODELS / "config.json") as f:
        threshold = json.load(f)["threshold"]
    return model, shap.TreeExplainer(model), features, threshold


model, explainer, features, threshold = load_artifacts()

FULL = {
    "age": "Age (years)", "al": "Urine albumin (0-5)", "su": "Urine sugar (0-5)",
    "bgr": "Blood glucose random (mg/dL)", "bu": "Blood urea (mg/dL)",
    "sc": "Serum creatinine (mg/dL)", "hemo": "Haemoglobin (g/dL)",
    "pcv": "Packed cell volume (%)", "wbcc": "WBC count (cells/cumm)",
    "htn": "Hypertension (0 = No, 1 = Yes)",
}
RANGES = {  # min, max, default, step
    "age": (2, 90, 55, 1), "al": (0.0, 5.0, 1.0, 0.1), "su": (0.0, 5.0, 0.0, 0.1),
    "bgr": (22, 490, 120, 1), "bu": (2, 300, 40, 1),
    "sc": (0.4, 20.0, 1.2, 0.1), "hemo": (3.0, 18.0, 13.0, 0.1),
    "pcv": (9, 54, 40, 1), "wbcc": (2200, 26000, 8000, 100), "htn": (0.0, 1.0, 0.0, 0.05),
}


# ---------------- clinical logic ----------------
def estimate_gfr(sc, age):
    # CKD-EPI creatinine equation, male coefficients (dataset has no sex column)
    return round(141 * min(sc / 0.9, 1) ** -0.411 * max(sc / 0.9, 1) ** -1.209 * 0.993 ** age, 1)


def stage_of(gfr):
    if gfr >= 90: return "Stage 1", "Kidney damage with normal function"
    if gfr >= 60: return "Stage 2", "Mild loss of function"
    if gfr >= 30: return "Stage 3", "Moderate loss of function"
    if gfr >= 15: return "Stage 4", "Severe loss of function"
    return "Stage 5", "Kidney failure range"


def risk_level(prob):
    if prob < threshold:
        return "Low"
    return "Moderate" if prob < 0.6 else "High"


def recommendation(flagged, gfr):
    if not flagged:
        return ["Continue routine health checkups.", "Monitor blood pressure regularly."]
    if gfr < 15:
        return ["Immediate nephrology referral.", "Evaluate for kidney replacement therapy."]
    if gfr < 30:
        return ["Urgent nephrology referral.", "Monitor blood pressure and creatinine closely."]
    if gfr < 60:
        return ["Schedule nephrology consultation.", "Dietary changes and medication review."]
    return ["Regular monitoring every 3 months.", "Lifestyle modifications."]


def analyse(values):
    df = pd.DataFrame([values], columns=features)
    prob = float(model.predict_proba(df)[0][1])
    sv = explainer.shap_values(df)
    if isinstance(sv, list):
        vals, base = sv[1][0], explainer.expected_value[1]
    elif getattr(sv, "ndim", 2) == 3:
        vals, base = sv[0, :, 1], explainer.expected_value[1]
    else:
        vals, base = sv[0], explainer.expected_value
    exp = shap.Explanation(values=vals, base_values=base,
                           data=df.iloc[0].values, feature_names=features)
    return prob, exp


def result_of(values):
    prob, exp = analyse(values)
    flagged = prob >= threshold
    gfr = estimate_gfr(values["sc"], values["age"])
    stage, desc = stage_of(gfr)
    return prob, exp, flagged, gfr, stage, desc


def waterfall_png(exp):
    plt.figure()
    shap.waterfall_plot(exp, show=False)
    fig = plt.gcf()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf


def top_drivers(exp, n=5):
    rows = sorted(zip(features, exp.values), key=lambda r: abs(r[1]), reverse=True)[:n]
    return [(FULL[f], "increases risk" if v > 0 else "decreases risk") for f, v in rows]


PDF_NAME = {"age": "Age", "al": "Urine albumin", "su": "Urine sugar", "bgr": "Blood glucose (random)",
            "bu": "Blood urea", "sc": "Serum creatinine", "hemo": "Haemoglobin",
            "pcv": "Packed cell volume (PCV)", "wbcc": "WBC count", "htn": "Hypertension"}
UNIT = {"al": "grade 0-5", "su": "grade 0-5", "bgr": "mg/dL", "bu": "mg/dL", "sc": "mg/dL",
        "hemo": "g/dL", "pcv": "%", "wbcc": "cells/cumm", "htn": "Yes / No"}
RISK_RGB = {"Low": (22, 140, 70), "Moderate": (217, 119, 6), "High": (200, 40, 40)}
STAGE_RGB = [(22, 163, 74), (132, 204, 22), (234, 179, 8), (249, 115, 22), (220, 38, 38)]


def _t(s):
    """Helvetica only knows latin-1, so replace anything else."""
    return str(s).encode("latin-1", "replace").decode("latin-1")


def _clip(s, n):
    s = _t(s)
    return s if len(s) <= n else s[:n - 3] + "..."


class ReportPDF(FPDF):
    def footer(self):
        self.set_y(-14)
        self.set_draw_color(180, 190, 200)
        self.set_line_width(0.2)
        self.line(12, self.get_y(), 198, self.get_y())
        self.set_font("Helvetica", "", 8)
        self.set_text_color(110, 120, 130)
        self.cell(140, 7, "CKD Clinical Decision Support  |  Nephrology screening report", new_x="RIGHT", new_y="TOP")
        self.cell(0, 7, f"Page {self.page_no()} of {{nb}}", align="R")


def lab_flag(f, v):
    if f == "htn":
        return ("PRESENT", "high") if v >= 0.5 else ("Normal", "ok")
    n_lo, n_hi = NORMAL[f]
    if v > n_hi:
        return "HIGH", "high"
    if v < n_lo:
        return "LOW", "low"
    return "Normal", "ok"


def ref_text(f):
    if f == "htn":
        return "No"
    n_lo, n_hi = NORMAL[f]
    return "0 (none)" if n_hi == 0 else f"{n_lo:g} - {n_hi:g}"


def make_pdf(patient, doctor, taken_at, values, prob, flagged, gfr, stage, desc, exp, hist=None, visit_no=1):
    NAVY, TEAL, GREY = (20, 56, 99), (15, 118, 110), (90, 100, 115)
    lvl = risk_level(prob)
    rgb = RISK_RGB[lvl]
    report_no = f"CKD-{patient['id']:04d}-{visit_no:02d}"
    pdf = ReportPDF(format="A4")
    pdf.set_margins(12, 12, 12)
    pdf.set_auto_page_break(True, 20)
    pdf.alias_nb_pages()
    pdf.add_page()
    W = 186

    def txt(size=10, style="", color=(30, 30, 30)):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*color)

    def section(title):
        pdf.ln(4)
        pdf.set_fill_color(*NAVY)
        txt(10, "B", (255, 255, 255))
        pdf.cell(W, 7, "  " + _t(title.upper()), fill=True, new_x="LMARGIN", new_y="NEXT")
        txt()
        pdf.ln(1.5)

    # letterhead
    pdf.set_fill_color(*TEAL)
    pdf.rect(0, 0, 210, 5, "F")
    pdf.set_xy(12, 11)
    txt(18, "B", NAVY)
    pdf.cell(115, 8, "CKD Clinical Decision Support Centre")
    pdf.set_xy(12, 20)
    txt(9, "", GREY)
    pdf.cell(115, 5, "Nephrology screening and risk assessment")
    pdf.set_xy(130, 11)
    txt(8, "B", GREY)
    pdf.cell(68, 4, "REPORT NO.", align="R")
    pdf.set_xy(130, 15.5)
    txt(12, "B", NAVY)
    pdf.cell(68, 6, report_no, align="R")
    pdf.set_xy(130, 22)
    txt(8, "", GREY)
    pdf.cell(68, 4, f"Date: {taken_at}", align="R")
    pdf.set_draw_color(*TEAL)
    pdf.set_line_width(0.6)
    pdf.line(12, 30, 198, 30)
    pdf.set_line_width(0.2)
    pdf.set_draw_color(190, 198, 208)
    pdf.set_y(34)
    txt(13, "B", NAVY)
    pdf.cell(W, 8, "CLINICAL RISK ASSESSMENT REPORT", align="C", new_x="LMARGIN", new_y="NEXT")

    # patient information
    section("Patient information")

    def kv(l1, v1, l2, v2):
        for lab, val in ((l1, v1), (l2, v2)):
            pdf.set_fill_color(240, 244, 248)
            txt(9, "B", GREY)
            pdf.cell(30, 7, " " + _t(lab), border=1, fill=True, new_x="RIGHT", new_y="TOP")
            txt(10, "", (20, 20, 20))
            pdf.cell(63, 7, " " + _clip(val, 32), border=1, new_x="RIGHT", new_y="TOP")
        pdf.ln(7)

    kv("Patient name", patient["name"], "Patient ID", f"P-{patient['id']:04d}")
    kv("Age / Gender", f"{values['age']} years / {patient['gender']}", "Phone", patient["phone"] or "-")
    kv("Report date", taken_at, "Visit no.", str(visit_no))
    kv("Examined by", f"Dr. {doctor}", "Report no.", report_no)

    # laboratory table
    section("Laboratory findings")
    cols = [("Test", 70), ("Result", 30), ("Unit", 28), ("Reference range", 32), ("Flag", 26)]
    pdf.set_fill_color(226, 234, 244)
    txt(9, "B", NAVY)
    for h, w in cols:
        pdf.cell(w, 7, " " + h, border=1, fill=True, new_x="RIGHT", new_y="TOP")
    pdf.ln(7)
    flag_color = {"high": (190, 30, 30), "low": (30, 80, 190), "ok": (22, 120, 60)}
    for n, f in enumerate([x for x in features if x != "age"]):
        v = values[f]
        shown = ("Yes" if v >= 0.5 else "No") if f == "htn" else f"{v:g}"
        flag, kind = lab_flag(f, v)
        pdf.set_fill_color(247, 249, 252)
        fill = n % 2 == 1
        txt(10, "", (30, 30, 30))
        pdf.cell(70, 7, " " + PDF_NAME[f], border=1, fill=fill, new_x="RIGHT", new_y="TOP")
        txt(10, "B", (20, 20, 20))
        pdf.cell(30, 7, " " + shown, border=1, fill=fill, new_x="RIGHT", new_y="TOP")
        txt(9, "", GREY)
        pdf.cell(28, 7, " " + UNIT[f], border=1, fill=fill, new_x="RIGHT", new_y="TOP")
        pdf.cell(32, 7, " " + ref_text(f), border=1, fill=fill, new_x="RIGHT", new_y="TOP")
        txt(9, "B" if kind != "ok" else "", flag_color[kind])
        pdf.cell(26, 7, " " + flag, border=1, fill=fill, new_x="RIGHT", new_y="TOP")
        pdf.ln(7)

    # impression
    section("Impression")
    status = {"Low": "NO CKD DETECTED", "Moderate": "CKD SUSPECTED - REVIEW ADVISED", "High": "CKD DETECTED"}[lvl]
    pdf.set_fill_color(*rgb)
    txt(13, "B", (255, 255, 255))
    pdf.cell(W, 10, "  " + status, fill=True, new_x="LMARGIN", new_y="NEXT")
    y0 = pdf.get_y() + 2
    bw = W / 3
    boxes = [("RISK LEVEL", lvl, "model assessment", rgb),
             ("ESTIMATED GFR", f"{gfr}", "mL/min/1.73 m2 (CKD-EPI)", NAVY),
             ("CKD STAGE", stage, _clip(desc, 36), NAVY)]
    for i, (lab, val, sub, col) in enumerate(boxes):
        x = 12 + i * bw
        pdf.set_fill_color(246, 248, 251)
        pdf.rect(x, y0, bw, 21, "DF")
        pdf.set_xy(x, y0 + 2)
        txt(8, "B", GREY)
        pdf.cell(bw, 4, lab, align="C")
        pdf.set_xy(x, y0 + 7)
        txt(16, "B", col)
        pdf.cell(bw, 7, _t(val), align="C")
        pdf.set_xy(x, y0 + 15)
        txt(8, "", GREY)
        pdf.cell(bw, 4, _t(sub), align="C")
    pdf.set_y(y0 + 25)
    sw = W / 5
    y1 = pdf.get_y()
    for i, (s, r) in enumerate([("Stage 1", ">= 90"), ("Stage 2", "60 - 89"), ("Stage 3", "30 - 59"),
                                ("Stage 4", "15 - 29"), ("Stage 5", "< 15")]):
        x = 12 + i * sw
        pdf.set_xy(x, y1)
        if s == stage:
            pdf.set_fill_color(*STAGE_RGB[i])
            txt(9, "B", (255, 255, 255))
        else:
            pdf.set_fill_color(236, 239, 243)
            txt(9, "", GREY)
        pdf.cell(sw, 6.5, s, border=1, align="C", fill=True)
        pdf.set_xy(x, y1 + 6.5)
        pdf.cell(sw, 6, r + " mL/min", border=1, align="C", fill=True)
    pdf.set_y(y1 + 14)

    # previous visits
    if hist is not None and len(hist) > 1:
        section("Previous visits")
        cols2 = [("Date", 62), ("Creatinine (mg/dL)", 36), ("eGFR", 26), ("Stage", 28), ("Risk level", 34)]
        pdf.set_fill_color(226, 234, 244)
        txt(9, "B", NAVY)
        for h, w in cols2:
            pdf.cell(w, 6.5, " " + h, border=1, fill=True, new_x="RIGHT", new_y="TOP")
        pdf.ln(6.5)
        for pos, (_, r) in enumerate(hist.iterrows(), 1):
            if pos <= len(hist) - 6:
                continue
            cur = pos == visit_no
            pdf.set_fill_color(255, 249, 219)
            txt(9, "B" if cur else "", (30, 30, 30))
            vals = [r["taken_at"] + ("  (this report)" if cur else ""), f"{r['values']['sc']:g}",
                    f"{r['gfr']}", r["stage"], risk_level(r["probability"])]
            for (h, w), v in zip(cols2, vals):
                pdf.cell(w, 6.5, " " + _clip(v, 30), border=1, fill=cur, new_x="RIGHT", new_y="TOP")
            pdf.ln(6.5)

    # key factors
    section("Key contributing factors")
    rows = sorted(zip(features, exp.values), key=lambda r: abs(r[1]), reverse=True)[:5]
    for f, v in rows:
        up = v > 0
        txt(10, "", (30, 30, 30))
        pdf.cell(100, 6, "   " + PDF_NAME[f], new_x="RIGHT", new_y="TOP")
        txt(10, "B", (190, 30, 30) if up else (22, 120, 60))
        pdf.cell(0, 6, "raises risk" if up else "lowers risk", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(2)
    txt(8, "", GREY)
    pdf.multi_cell(W, 4.5, "Red bars push the result towards CKD and blue bars push it away, compared "
                           "with the average patient in the training data.", new_x="LMARGIN", new_y="NEXT")
    pdf.image(waterfall_png(exp), x=30, w=150)

    # advice
    section("Advice and recommendations")
    for i, r in enumerate(recommendation(flagged, gfr), 1):
        txt(10, "", (30, 30, 30))
        pdf.cell(8, 6, f"{i}.", new_x="RIGHT", new_y="TOP")
        pdf.multi_cell(0, 6, _t(r), new_x="LMARGIN", new_y="NEXT")

    # signature
    if pdf.get_y() > 238:
        pdf.add_page()
    y = pdf.get_y() + 16
    pdf.set_draw_color(*GREY)
    pdf.line(130, y, 198, y)
    pdf.set_xy(130, y + 1)
    txt(10, "B", NAVY)
    pdf.cell(68, 5, _clip(f"Dr. {doctor}", 34), align="C")
    pdf.set_xy(130, y + 6.5)
    txt(8, "", GREY)
    pdf.cell(68, 4, "Consulting physician - signature and stamp", align="C")
    pdf.set_xy(12, y + 1)
    pdf.cell(100, 4, f"Report generated on {datetime.now():%d-%m-%Y %H:%M}")

    return bytes(pdf.output())


def export_df(patient, hist):
    rows = []
    for _, r in hist.iterrows():
        d = {"Patient ID": patient["id"], "Name": patient["name"], "Gender": patient["gender"],
             "Date": r["taken_at"]}
        for f in features:
            d[FULL[f]] = r["values"][f]
        d.update({"Risk level": risk_level(r["probability"]), "GFR": r["gfr"],
                  "Stage": r["stage"], "Notes": r["notes"] or ""})
        rows.append(d)
    return pd.DataFrame(rows)


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8-sig")  # utf-8-sig so Excel opens it cleanly


# ---------------- look and feel ----------------
ICON = {"age": "🎂", "al": "🧪", "su": "🍬", "bgr": "🩸", "bu": "⚗️",
        "sc": "🧬", "hemo": "❤️", "pcv": "🔬", "wbcc": "🦠", "htn": "💓"}
NORMAL = {  # approximate adult reference ranges, used only for the Normal/High badge
    "al": (0, 0), "su": (0, 0), "bgr": (70, 140), "bu": (7, 20), "sc": (0.6, 1.3),
    "hemo": (12, 17), "pcv": (36, 50), "wbcc": (4000, 11000),
}

st.markdown("""
<style>
.hero{background:linear-gradient(90deg,#0f766e,#2563eb);padding:18px 26px;border-radius:16px;
      color:#fff;margin-bottom:18px}
.hero h1{margin:0;font-size:1.8rem;color:#fff;padding:0}
.hero p{margin:4px 0 0;opacity:.92}
div[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.28);border-radius:14px;padding:12px 16px}
.ticks{display:flex;justify-content:space-between;font-size:.72rem;opacity:.7;margin:-14px 10px 2px}
.ticks span{width:1px;white-space:nowrap;display:flex;justify-content:center}
.st-key-whatif div[data-testid="stTickBarMin"],.st-key-whatif div[data-testid="stTickBarMax"]{display:none}
.st-key-assess [role="slider"]{background:#0f766e !important}
.st-key-assess div[data-testid="stSliderThumbValue"]{color:#0f766e !important}
.st-key-whatif [role="slider"],.st-key-whatif [data-testid="stSlider"] [data-rac][style*="position: absolute"]{background:#22c722 !important}
.st-key-whatif [data-testid="stSlider"] [data-orientation="horizontal"][style*="touch-action"] > div:first-child,
.st-key-whatif div[data-baseweb="slider"] div[style*="linear-gradient"]{filter:hue-rotate(110deg) saturate(1.8) brightness(1.2)}
.st-key-whatif div[data-testid="stSliderThumbValue"]{color:#1ea01e !important}
.st-key-whatif{border-left:4px solid #22c722;padding-left:14px}
.st-key-whatif [data-testid="stSlider"] label p,.st-key-assess [data-testid="stSlider"] label p,
.st-key-assess [data-testid="stSelectSlider"] label p{font-size:1.18rem !important;font-weight:700 !important}
.riskcard{border-radius:16px;padding:16px 22px;color:#fff;margin:8px 0 14px}
section[data-testid="stSidebar"]{border-right:1px solid rgba(128,128,128,.25)}
</style>
""", unsafe_allow_html=True)


def kcontainer(key):
    try:
        return st.container(key=key)
    except TypeError:      # older Streamlit without keyed containers
        return st.container()


def egfr_explainer(sc, age):
    with st.expander("🧮 How eGFR is calculated (CKD-EPI)"):
        st.latex(r"eGFR = 141 \times \min\left(\frac{S_{cr}}{\kappa},1\right)^{\alpha} "
                 r"\times \max\left(\frac{S_{cr}}{\kappa},1\right)^{-1.209} \times 0.993^{Age}")
        st.write("S_cr is serum creatinine in mg/dL. The app uses κ = 0.9 and α = −0.411.")
        ratio = sc / 0.9
        p1, p2, p3 = min(ratio, 1) ** -0.411, max(ratio, 1) ** -1.209, 0.993 ** age
        st.write(f"**This patient:** creatinine = {sc}, age = {age}, creatinine / 0.9 = {ratio:.2f}")
        st.write(f"141 × {p1:.3f} × {p2:.3f} × {p3:.3f} = **{estimate_gfr(sc, age)} mL/min/1.73 m²**")
        st.dataframe(pd.DataFrame({
            "Stage": ["Stage 1", "Stage 2", "Stage 3", "Stage 4", "Stage 5"],
            "eGFR": ["90 or more", "60 to 89", "30 to 59", "15 to 29", "below 15"],
            "Meaning": ["Kidney damage, normal function", "Mild loss of function",
                        "Moderate loss of function", "Severe loss of function", "Kidney failure range"]}),
            hide_index=True, use_container_width=True)


def hero(icon, title, sub=""):
    st.markdown(f'<div class="hero"><h1>{icon} {title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def risk_card(prob, stage, desc):
    lvl = risk_level(prob)
    color, label = {"Low": ("#16a34a", "✅ No CKD detected"),
                    "Moderate": ("#d97706", "⚠️ CKD suspected - review advised"),
                    "High": ("#dc2626", "🚨 CKD detected")}[lvl]
    st.markdown(f'<div class="riskcard" style="background:{color}"><b style="font-size:1.3rem">{label}</b>'
                f'<br>{stage}: {desc}</div>', unsafe_allow_html=True)


def consistency_note(prob, gfr, stage, exp):
    """Explain, in plain words, when the risk level and the GFR stage point in different directions."""
    lvl = risk_level(prob)
    if lvl in ("Moderate", "High") and gfr >= 60:
        ups = [FULL[f] for f, v in sorted(zip(features, exp.values), key=lambda r: -r[1])
               if v > 0 and f not in ("sc", "age")][:3]
        why = ", ".join(ups) if ups else "the combination of lab values"
        st.info(f"**Why does the risk differ from the stage?** The GFR stage ({stage}, eGFR {gfr} mL/min) reflects "
                f"kidney filtering only and is calculated from creatinine and age. The risk level reflects all ten "
                f"values. Filtering is still preserved, but the risk is {lvl.lower()} mainly because of: {why}. "
                f"These can signal kidney damage before filtering falls, so repeat urine albumin and creatinine "
                f"and review the patient.")
    elif lvl == "Low" and gfr < 60:
        st.info(f"**Note:** the risk level is low, but the GFR stage ({stage}, eGFR {gfr} mL/min) shows reduced "
                f"filtering. Confirm with a repeat creatinine test.")


def badge(f, v):
    if f in NORMAL:
        n_lo, n_hi = NORMAL[f]
        rng = f"{n_lo}-{n_hi}" if n_hi else "0 (none)"
        if v < n_lo:
            return f"🔻 Below normal (normal {rng})"
        if v > n_hi:
            return f"🔺 Above normal (normal {rng})"
        return f"✅ Normal (normal {rng})"
    return ""


def lab_slider(f, key, default):
    """Free slider with 5 milestone marks and a Normal/High badge (what-if only)."""
    lo, hi, _, step = RANGES[f]
    cast = float if isinstance(step, float) else int
    default = min(max(cast(default), lo), hi)
    v = st.slider(f"{ICON[f]} {FULL[f]}", lo, hi, default, step, key=key)
    marks = list(range(int(lo), int(hi) + 1)) if hi - lo == 5 else [lo + (hi - lo) * i / 4 for i in range(5)]
    st.markdown('<div class="ticks">' + "".join(f"<span>{m:g}</span>" for m in marks) + "</div>",
                unsafe_allow_html=True)
    b = badge(f, v)
    if b:
        st.caption(b)
    return v


def lab_sliders(prefix, defaults, age):
    st.info(f"🎂 Age: **{age}** years (fixed, taken from the patient profile)")
    values = {"age": age}
    cols = st.columns(2)
    for i, f in enumerate([x for x in features if x != "age"]):
        with cols[i % 2]:
            values[f] = lab_slider(f, f"{prefix}_{f}", defaults.get(f, RANGES[f][2]))
    return {f: values[f] for f in features}


# ---------------- session helpers ----------------
P_DASH, P_PAT, P_NEW = "🏠 Dashboard", "👥 Patients", "🩺 New assessment"
P_CHART, P_WHAT = "📋 Patient chart", "🔮 What-if"
PAGES = [P_DASH, P_PAT, P_NEW, P_CHART, P_WHAT]
ss = st.session_state
ss.setdefault("doctor", None)
ss.setdefault("pid", None)
ss.setdefault("nav", P_DASH)
if ss.get("goto"):          # page change requested by a form (must happen before the sidebar radio)
    ss.nav = ss.pop("goto")


def go(page, pid=None):
    if pid is not None:
        ss.pid = pid
    ss.nav = page


def logout():
    ss.doctor = None
    ss.pid = None
    ss.nav = P_DASH


# ---------------- input validation helpers (must be defined before the login page uses them) ----------------
def valid_phone(p):
    return len(p) == 10 and p.isdigit() and p.isascii()


def valid_person_name(n):
    n = n.strip()
    return 2 <= len(n) <= 60 and re.fullmatch(r"[A-Za-z][A-Za-z .'-]*", n) is not None


def valid_username(u):
    return re.fullmatch(r"[A-Za-z0-9_]{3,20}", u.strip()) is not None


def password_problem(p):
    if len(p) < 8:
        return "Password needs at least 8 characters."
    if not (any(ch.isalpha() for ch in p) and any(ch.isdigit() for ch in p)):
        return "Password needs at least one letter and one number."
    return ""


# ---------------- login page ----------------
if ss.doctor is None:
    hero("🏥", "CKD Clinical Decision Support", "Early detection with machine learning and explainable AI")
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        t_login, t_reg = st.tabs(["🔐 Login", "➕ Create doctor account"])
        with t_login:
            with st.form("login"):
                u = st.text_input("👤 Username")
                p = st.text_input("🔑 Password", type="password")
                if st.form_submit_button("Login", type="primary"):
                    d, msg = db.login(u.strip(), p)
                    if d:
                        ss.doctor = d
                        st.rerun()
                    else:
                        st.error(msg)
            st.info("Demo account: username `doctor`, password `ckd@123`")
        with t_reg:
            with st.form("reg"):
                n = st.text_input("Full name")
                u2 = st.text_input("Choose username")
                p2 = st.text_input("Choose password", type="password")
                if st.form_submit_button("Create account"):
                    if not valid_person_name(n):
                        st.error("Enter a valid full name (letters only, 2 to 60 characters).")
                    elif not valid_username(u2):
                        st.error("Username must be 3 to 20 characters: letters, numbers or underscore.")
                    elif password_problem(p2):
                        st.error(password_problem(p2))
                    elif db.create_doctor(u2.strip(), n.strip(), p2):
                        st.success("Account created. Use the Login tab.")
                    else:
                        st.error("Username already taken")
    st.stop()

doctor = ss.doctor

# ---------------- sidebar ----------------
st.sidebar.markdown(f"### 🩺 Dr. {doctor['name']}")
st.sidebar.button("🚪 Logout", on_click=logout)
with st.sidebar.expander("🔑 Change password"):
    with st.form("chpw", clear_on_submit=True):
        old_pw = st.text_input("Current password", type="password")
        new_pw = st.text_input("New password", type="password")
        new_pw2 = st.text_input("Repeat new password", type="password")
        if st.form_submit_button("Update password"):
            if password_problem(new_pw):
                st.error(password_problem(new_pw))
            elif new_pw != new_pw2:
                st.error("The two new passwords do not match.")
            elif db.change_password(doctor["id"], old_pw, new_pw):
                st.success("Password changed.")
            else:
                st.error("Current password is wrong.")
st.sidebar.radio("Navigate", PAGES, key="nav")
patient = db.get_patient(ss.pid, doctor["id"]) if ss.pid else None
if patient:
    st.sidebar.success(f"Selected: {patient['name']} (ID {patient['id']})")
st.sidebar.caption("⚕️ Decision support only. Not a substitute for a doctor.")

page = ss.nav




# ---------------- helpers for compare, suggestions, batch ----------------
def shown(f, v):
    return ("Yes" if v >= 0.5 else "No") if f == "htn" else f"{v:g}"


def off_normal(f, v):
    """How far a value sits outside its normal range (0 when normal)."""
    n_lo, n_hi = NORMAL.get(f, (0, 0))
    return max(n_lo - v, 0) + max(v - n_hi, 0)


def predict_rows(rows):
    return model.predict_proba(pd.DataFrame(rows, columns=features))[:, 1]


def compare_visits(ra, rb):
    va, vb = ra["values"], rb["values"]
    pa, ea = analyse(va)
    pb, eb = analyse(vb)
    ga, gb = float(ra["gfr"]), float(rb["gfr"])
    m1, m2, m3 = st.columns(3)
    m1.metric("🚦 Risk level", risk_level(pb), f"was {risk_level(pa)}", delta_color="off")
    m2.metric("🧮 Estimated GFR", f"{gb} mL/min", f"{gb - ga:+.1f}")
    m3.metric("🏷️ GFR stage", rb["stage"], f"was {ra['stage']}", delta_color="off")
    rows = []
    for f in features:
        if f == "age":
            continue
        x, y = va[f], vb[f]
        d_a, d_b = off_normal(f, x), off_normal(f, y)
        verdict = "🟢 Better" if d_b < d_a - 1e-9 else ("🔴 Worse" if d_b > d_a + 1e-9 else "⚪ Same")
        if x == y:
            change = "-"
        elif f == "htn":
            change = f"{shown(f, x)} → {shown(f, y)}"
        else:
            change = f"{'▲' if y > x else '▼'} {abs(round(y - x, 2)):g}"
        rows.append({"Test": FULL[f], "Earlier": shown(f, x), "Later": shown(f, y),
                     "Change": change, "Verdict": verdict})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    diff = eb.values - ea.values
    order = np.argsort(-np.abs(diff))[:3]
    st.markdown("**What moved the risk most**")
    for i in order:
        if abs(diff[i]) < 1e-6:
            continue
        st.write(f"{'🔻 Lowered' if diff[i] < 0 else '🔺 Raised'} the risk: "
                 f"**{PDF_NAME[features[i]]}** ({shown(features[i], va[features[i]])} → "
                 f"{shown(features[i], vb[features[i]])})")


CLINICAL_ADVICE = {
    "sc": "Review nephrotoxic medication, ensure adequate hydration, and monitor renal function.",
    "bu": "Review dietary protein intake and hydration status.",
    "hemo": "Evaluate for anaemia (iron studies) and treat the underlying cause.",
    "pcv": "Assess for anaemia in correlation with haemoglobin.",
    "bgr": "Optimise glycaemic control through diet and medication review.",
    "su": "Optimise glycaemic control; review for glycosuria.",
    "al": "Consider renin-angiotensin blockade; optimise blood pressure and glycaemic control.",
    "wbcc": "Evaluate for infection or inflammation.",
    "htn": "Blood pressure control with antihypertensive therapy and salt restriction.",
    "age": "-",
}


def cf_path(f, v):
    """Values from the current one towards the normal range, in slider steps."""
    lo, hi, _, step = RANGES[f]
    n_lo, n_hi = NORMAL.get(f, (0, 0))
    cast = float if isinstance(step, float) else int
    if f == "htn":
        return [0.0] if v > 0 else []
    if v > n_hi:
        pts = np.arange(v, max(n_hi, lo) - step / 2, -step)
    elif v < n_lo:
        pts = np.arange(v, min(n_lo, hi) + step / 2, step)
    else:
        return []
    return [cast(round(float(x), 2)) for x in pts[1:]]


def find_changes(base, target):
    """Smallest moves towards the normal range that bring the model's probability below target."""
    base = {f: base[f] for f in features}
    p0 = float(predict_rows([base])[0])
    if p0 < target:
        return {"kind": "already"}
    paths = {f: cf_path(f, base[f]) for f in features if f != "age"}
    paths = {f: pts for f, pts in paths.items() if pts}
    singles = []
    for f, pts in paths.items():
        probs = predict_rows([{**base, f: v} for v in pts])
        hit = np.where(probs < target)[0]
        if len(hit):
            i = int(hit[0])
            singles.append(((i + 1) / len(pts), {f: pts[i]}, float(probs[i])))
    if singles:
        singles.sort(key=lambda s: s[0])
        return {"kind": "single", "options": [{"changes": c, "prob": p} for _, c, p in singles[:3]]}
    pos = {f: -1 for f in paths}
    chunk = {f: max(1, len(pts) // 8) for f, pts in paths.items()}
    cur = dict(base)
    for _ in range(90):
        cands, rows = [], []
        for f, pts in paths.items():
            n = min(pos[f] + chunk[f], len(pts) - 1)
            if n != pos[f]:
                cands.append((f, n))
                rows.append({**cur, f: pts[n]})
        if not rows:
            break
        probs = predict_rows(rows)
        k = int(np.argmin(probs))
        f, n = cands[k]
        pos[f], cur[f] = n, paths[f][n]
        if probs[k] < target:
            break
    if float(predict_rows([cur])[0]) >= target:
        best = {f: cur[f] for f in paths if cur[f] != base[f]}
        return {"kind": "none", "options": [{"changes": best, "prob": float(predict_rows([cur])[0])}]}
    for f in [f for f in paths if pos[f] >= 0]:       # drop changes that turn out to be unnecessary
        trial = {**cur, f: base[f]}
        if float(predict_rows([trial])[0]) < target:
            cur = trial
    changes = {f: cur[f] for f in paths if cur[f] != base[f]}
    return {"kind": "combo", "options": [{"changes": changes, "prob": float(predict_rows([cur])[0])}]}


def apply_changes(prefix, changes):
    for f, v in changes.items():
        ss[f"{prefix}_{f}"] = v


# ---------------- Dashboard ----------------
if page == P_DASH:
    hero("🏠", "Dashboard", f"Welcome, Dr. {doctor['name']}")
    plist = db.list_patients(doctor["id"])
    latest = []
    for r in plist:
        h = db.get_assessments(r["id"])
        if h.empty:
            continue
        last = h.iloc[-1]
        latest.append({"pid": r["id"], "Patient": r["name"], "Date": last["taken_at"],
                       "Risk level": risk_level(last["probability"]), "GFR": float(last["gfr"]),
                       "GFR stage": last["stage"], "visits": len(h),
                       "prev_gfr": float(h.iloc[-2]["gfr"]) if len(h) > 1 else None})
    if not plist:
        st.info("No patients yet. Open the Patients page and register one.")
        st.stop()
    lv = pd.DataFrame(latest)
    n_high = int((lv["Risk level"] == "High").sum()) if latest else 0
    n_mod = int((lv["Risk level"] == "Moderate").sum()) if latest else 0
    n_low = int((lv["Risk level"] == "Low").sum()) if latest else 0
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("👥 Patients", len(plist))
    k2.metric("🩺 Assessed", len(latest))
    k3.metric("🔴 High risk", n_high)
    k4.metric("🟠 Moderate", n_mod)
    k5.metric("🟢 Low risk", n_low)
    if latest:
        st.subheader("🔔 Needs attention")
        alerts = []
        for r in latest:
            why = []
            if r["Risk level"] == "High":
                why.append("High risk at the last visit")
            if r["prev_gfr"] is not None and r["GFR"] <= r["prev_gfr"] - 5:
                why.append(f"GFR fell by {r['prev_gfr'] - r['GFR']:.1f} since the previous visit")
            if (datetime.now() - datetime.fromisoformat(r["Date"])).days > 90:
                why.append("No visit in over 3 months")
            if why:
                alerts.append((r, "; ".join(why)))
        if not alerts:
            st.success("No patient needs attention right now.")
        for r, why in alerts[:8]:
            with st.container(border=True):
                c = st.columns([3, 4, 1.6])
                c[0].markdown(f"**{r['Patient']}**  \nLast visit {r['Date'][:10]}")
                c[1].write(f"⚠️ {why}")
                c[2].button("📋 Open", key=f"dash{r['pid']}", on_click=go, args=(P_CHART, r["pid"]))
        st.subheader("🕒 Recent assessments")
        recent = lv.sort_values("Date", ascending=False).head(8)[["Date", "Patient", "Risk level", "GFR", "GFR stage"]]
        st.dataframe(recent, hide_index=True, use_container_width=True)
    else:
        st.info("Patients are registered but none has an assessment yet.")

# ---------------- Patients ----------------
elif page == P_PAT:
    hero("👥", "Patients", "Register patients and start an assessment")
    with st.expander("➕ Register new patient"):
        with st.form("newpat", clear_on_submit=True):
            c1, c2 = st.columns(2)
            name = c1.text_input("Full name")
            age = c2.number_input("Age", 1, 110, 50)
            gender = c1.selectbox("Gender", ["Male", "Female", "Other"])
            phone = c2.text_input("Phone (10 digits)", max_chars=10, placeholder="9876543210")
            if st.form_submit_button("Register", type="primary"):
                if not valid_person_name(name):
                    st.error("Enter a valid name (letters, spaces, . ' - only; 2 to 60 characters).")
                elif not valid_phone(phone):
                    st.error("Phone number must be exactly 10 digits (numbers only).")
                elif db.patient_exists(doctor["id"], name.strip(), phone):
                    st.error("A patient with this name and phone number is already registered.")
                else:
                    pid = db.add_patient(doctor["id"], name.strip(), int(age), gender, phone)
                    ss.pid = pid
                    st.success(f"Registered {name} (ID {pid}). Use the list below to start an assessment.")
    q = st.text_input("🔍 Search by name")
    rows = db.list_patients(doctor["id"], q)
    if rows:
        frames = [export_df(r, db.get_assessments(r["id"])) for r in rows]
        frames = [f for f in frames if not f.empty]
        if frames:
            st.download_button("📥 Export all visits (CSV)", to_csv(pd.concat(frames)),
                               file_name="ckd_all_patients.csv", mime="text/csv")
    if not rows:
        st.info("No patients yet. Register one above.")
    for r in rows:
        with st.container(border=True):
            c = st.columns([3, 1.2, 1.4, 1.6])
            c[0].markdown(f"**{r['name']}**  \nID {r['id']} · {r['age']} y · {r['gender']}")
            c[1].markdown(f"📅 {r['visits']} visit(s)")
            c[2].button("🩺 Assess", key=f"na{r['id']}", on_click=go, args=(P_NEW, r["id"]))
            c[3].button("📋 Chart / Edit", key=f"ch{r['id']}", on_click=go, args=(P_CHART, r["id"]))

# ---------------- New assessment (entry form, values are typed, not slid) ----------------
elif page == P_NEW:
    hero("🩺", "New assessment", "Enter the lab values from the report, then submit")
    if not patient:
        st.warning("Select a patient first (Patients page).")
        st.stop()
    hist = db.get_assessments(patient["id"])
    st.write(f"Patient: **{patient['name']}** (ID {patient['id']})")
    defaults = hist.iloc[-1]["values"] if not hist.empty else {}
    if not hist.empty:
        st.caption("Fields start from this patient's last visit. Type today's values.")
    age = int(patient["age"] or RANGES["age"][2])
    GROUPS = [("🧬 Kidney function", ["sc", "bu"]),
              ("🩸 Blood count", ["hemo", "pcv", "wbcc"]),
              ("🍬 Sugar and urine tests", ["bgr", "su", "al"]),
              ("💓 Clinical", ["htn"])]
    with kcontainer("assess"):
        with st.form(f"assess_{patient['id']}_{len(hist)}"):
            st.info(f"🎂 Age: **{age}** years (from the patient profile)")
            vals = {"age": age}
            cols = st.columns(2)
            for gi, (title, fs) in enumerate(GROUPS):
                with cols[gi % 2]:
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        for f in fs:
                            lo, hi, d, step = RANGES[f]
                            d = defaults.get(f, d)
                            label = f"{ICON[f]} {FULL[f]}"
                            if f == "htn":
                                vals[f] = 1 if st.select_slider("💓 Hypertension", ["No", "Yes"],
                                                                value="Yes" if d >= 0.5 else "No") == "Yes" else 0
                            elif f in ("al", "su"):
                                vals[f] = st.select_slider(label, [0, 1, 2, 3, 4, 5], value=int(round(d)))
                                st.caption("Grade 0 = none, 5 = very high. Normal: 0")
                            else:
                                cast = float if isinstance(step, float) else int
                                vals[f] = st.slider(label, lo, hi, min(max(cast(d), lo), hi), step)
                                n_lo, n_hi = NORMAL[f]
                                st.caption(f"Normal range: {n_lo} to {n_hi}")
            notes = st.text_area("📝 Doctor's notes (optional)")
            confirm = st.checkbox("I have checked these values are correct, even if flagged below")
            submitted = st.form_submit_button("💾 Submit assessment", type="primary")
    problems = []
    if submitted:
        if abs(vals["pcv"] - 3 * vals["hemo"]) > 10:
            problems.append("Haemoglobin and packed cell volume do not match (PCV is normally about 3 times haemoglobin).")
        if vals["bu"] > 10 * vals["sc"] + 120:
            problems.append("Blood urea is unusually high for this creatinine.")
        if problems and not confirm:
            for m in problems:
                st.warning(m)
            st.error("Recheck the values, or tick the confirmation box and submit again.")
            submitted = False
    if submitted:
        values = {f: vals[f] for f in features}
        prob, exp, flagged, gfr, stage, desc = result_of(values)
        db.save_assessment(patient["id"], values, prob, flagged, gfr, stage, notes)
        ss.goto = P_CHART
        st.rerun()

# ---------------- Patient chart ----------------
elif page == P_CHART:
    hero("📋", "Patient chart", "History, trends and reports")
    if not patient:
        st.warning("Select a patient first (Patients page).")
        st.stop()
    st.subheader(f"🧑‍⚕️ {patient['name']}  (ID {patient['id']})")
    st.caption(f"🎂 {patient['age']} y · {patient['gender']} · 📞 {patient['phone'] or '-'} · "
               f"Registered {patient['created_at']}")
    with st.expander("✏️ Edit patient details"):
        with st.form("editpat"):
            c1, c2 = st.columns(2)
            e_name = c1.text_input("Full name", patient["name"])
            e_age = c2.number_input("Age", 1, 110, int(patient["age"] or 50))
            gl = ["Male", "Female", "Other"]
            e_gender = c1.selectbox("Gender", gl, index=gl.index(patient["gender"]) if patient["gender"] in gl else 0)
            e_phone = c2.text_input("Phone (10 digits)", patient["phone"] or "", max_chars=10)
            if st.form_submit_button("💾 Update details", type="primary"):
                if not valid_person_name(e_name):
                    st.error("Enter a valid name (letters, spaces, . ' - only; 2 to 60 characters).")
                elif not valid_phone(e_phone):
                    st.error("Phone number must be exactly 10 digits (numbers only).")
                elif db.patient_exists(doctor["id"], e_name.strip(), e_phone, patient["id"]):
                    st.error("Another patient with this name and phone number already exists.")
                else:
                    db.update_patient(patient["id"], doctor["id"], e_name.strip(), int(e_age), e_gender, e_phone)
                    st.success("Updated. The new age is used in the next assessment.")
                    st.rerun()
    with st.expander("🗑️ Delete patient"):
        st.warning("This permanently deletes the patient and all their saved assessments.")
        sure = st.checkbox("Yes, I want to delete this patient", key=f"del_{patient['id']}")

        def do_delete():
            db.delete_patient(patient["id"], doctor["id"])
            ss.pid = None
            ss.nav = P_PAT

        st.button("🗑️ Delete permanently", disabled=not sure, on_click=do_delete)
    hist = db.get_assessments(patient["id"])
    st.button("🩺 New assessment for this patient", on_click=go, args=(P_NEW,))
    if hist.empty:
        st.info("No assessments saved yet.")
        st.stop()

    last = hist.iloc[-1]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🚦 Latest risk level", risk_level(last["probability"]))
    m2.metric("🧮 Latest GFR", f"{last['gfr']} mL/min")
    m3.metric("🏷️ GFR stage", last["stage"])
    m4.metric("📅 Visits", len(hist))

    st.subheader("🗂️ History")
    table = pd.DataFrame({
        "Date": hist["taken_at"],
        "Risk level": hist["probability"].apply(risk_level),
        "GFR": hist["gfr"],
        "GFR stage": hist["stage"],
        "Creatinine": hist["values"].apply(lambda v: v["sc"]),
        "Haemoglobin": hist["values"].apply(lambda v: v["hemo"]),
        "Notes": hist["notes"].fillna(""),
    })
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.download_button("📥 Export this patient's history (CSV)", to_csv(export_df(patient, hist)),
                       file_name=f"patient_{patient['id']}_history.csv", mime="text/csv")

    if len(hist) > 1:
        st.subheader("🔁 Compare two visits")
        opts = list(range(len(hist)))
        fmt_visit = lambda i: f"{hist.iloc[i]['taken_at']}  ({hist.iloc[i]['stage']})"
        ca, cb = st.columns(2)
        ia = ca.selectbox("Earlier visit", opts, index=len(hist) - 2, format_func=fmt_visit,
                          key=f"cmpA_{patient['id']}_{len(hist)}")
        ib = cb.selectbox("Later visit", opts, index=len(hist) - 1, format_func=fmt_visit,
                          key=f"cmpB_{patient['id']}_{len(hist)}")
        if ia == ib:
            st.info("Pick two different visits to compare.")
        else:
            compare_visits(hist.iloc[ia], hist.iloc[ib])

    st.subheader("🔎 Open a visit")
    idx = st.selectbox("Visit", range(len(hist)), index=len(hist) - 1,
                       format_func=lambda i: f"{hist.iloc[i]['taken_at']}  ({hist.iloc[i]['stage']})")
    row = hist.iloc[idx]
    values = row["values"]
    prob, exp, flagged, gfr, stage, desc = result_of(values)
    risk_card(prob, stage, desc)
    consistency_note(prob, gfr, stage, exp)
    tabs = st.tabs(["📊 Summary", "🔍 Why this result", "💊 Recommendation", "📄 Report"])
    with tabs[0]:
        a, b, c = st.columns(3)
        a.metric("🚦 Risk level", risk_level(prob))
        b.metric("🧮 Estimated GFR", f"{gfr} mL/min")
        c.metric("🏷️ GFR stage", stage)
        labs = pd.DataFrame({"Test": [FULL[f] for f in features],
                             "Value": [("Yes" if values[f] >= 0.5 else "No") if f == "htn" else values[f]
                                       for f in features]})
        st.dataframe(labs, hide_index=True, use_container_width=True)
        egfr_explainer(values["sc"], values["age"])
        if row["notes"]:
            st.write(f"📝 Notes: {row['notes']}")
    with tabs[1]:
        for name, d in top_drivers(exp):
            st.write(f"{'🔺' if 'increases' in d else '🔻'} {name}: {d}")
        st.image(waterfall_png(exp))
    with tabs[2]:
        for r in recommendation(flagged, gfr):
            st.write(f"➡️ {r}")
    with tabs[3]:
        st.download_button("📄 Download PDF report",
                           make_pdf(patient, doctor["name"], row["taken_at"], values,
                                    prob, flagged, gfr, stage, desc, exp, hist, idx + 1),
                           file_name=f"CKD_report_{patient['id']}_{idx + 1}.pdf",
                           mime="application/pdf")

        def del_visit():
            db.delete_assessment(int(row["id"]), patient["id"])

        st.button("🗑️ Delete this visit", on_click=del_visit)

# ---------------- What-if (the only place with sliders) ----------------
elif page == P_WHAT:
    hero("🔮", "What-if simulator", "Slide any value to see how the result could shift")
    if not patient:
        st.warning("Select a patient first (Patients page).")
        st.stop()
    hist = db.get_assessments(patient["id"])
    if hist.empty:
        st.info("Save at least one assessment for this patient first.")
        st.stop()
    base = hist.iloc[-1]["values"]
    p0 = float(hist.iloc[-1]["probability"])
    g0 = float(hist.iloc[-1]["gfr"])
    st.write(f"Baseline: latest saved visit of **{patient['name']}**. Nothing here is saved.")
    with kcontainer("whatif"):
        scen = lab_sliders(f"w_{patient['id']}_{len(hist)}", base, int(base["age"]))
    p2, exp2 = analyse(scen)
    gfr2 = estimate_gfr(scen["sc"], scen["age"])
    st.divider()
    risk_card(p2, *stage_of(gfr2))
    consistency_note(p2, gfr2, stage_of(gfr2)[0], exp2)
    m1, m2, m3 = st.columns(3)
    m1.metric("🚦 Risk level", risk_level(p2), f"was {risk_level(p0)}", delta_color="off")
    m2.metric("🧮 Estimated GFR", f"{gfr2} mL/min", f"{gfr2 - g0:+.1f}")
    m3.metric("🏷️ GFR stage", stage_of(gfr2)[0], f"was {stage_of(g0)[0]}", delta_color="off")
    st.subheader("🩺 Clinical recommendations")
    st.caption("Parameters whose correction towards the reference range would lower the model's estimated "
               "risk, calculated from the last recorded visit. For the clinician's consideration; "
               "this is not a prescription.")
    prefix = f"w_{patient['id']}_{len(hist)}"
    goal = st.radio("Target risk level", ["Moderate or below", "Low"], horizontal=True, key=f"goal_{prefix}")
    if st.button("📝 Generate recommendations", key=f"cf_{prefix}"):
        with st.spinner("Analysing..."):
            res = find_changes(base, 0.6 if goal.startswith("Moderate") else threshold)
        ss["cf"] = (prefix, goal, res)
    cf = ss.get("cf")
    if cf and cf[0] == prefix and cf[1] == goal:
        res = cf[2]
        if res["kind"] == "already":
            st.success("The last recorded visit already meets the selected target. "
                       "Continue routine monitoring.")
        else:
            if res["kind"] == "none":
                st.warning("Correcting every abnormal parameter to its reference range does not reach the "
                           "selected target for this patient. The corrections below are still advisable, "
                           "and specialist (nephrology) review is recommended.")
            elif res["kind"] == "single":
                st.write("Correction of any one of the following parameters is sufficient to reach the target:")
            else:
                st.write("A combined correction of the following parameters is required to reach the target:")
            for n, opt in enumerate(res["options"], 1):
                ch = opt["changes"]
                tbl = pd.DataFrame({"Parameter": [FULL[f] for f in ch],
                                    "Current": [shown(f, base[f]) for f in ch],
                                    "Target": [shown(f, v) for f, v in ch.items()],
                                    "For consideration": [CLINICAL_ADVICE[f] for f in ch]})
                with st.container(border=True):
                    if res["kind"] == "single":
                        st.markdown(f"**Option {n}: single-parameter correction**")
                    elif res["kind"] == "none":
                        st.markdown("**Maximal correction**")
                    else:
                        st.markdown("**Combined correction**")
                    st.dataframe(tbl, hide_index=True, use_container_width=True)
                    new_vals = {**{f: base[f] for f in features}, **ch}
                    g_new = estimate_gfr(new_vals["sc"], new_vals["age"])
                    st.write(f"**Expected outcome:** risk level {risk_level(opt['prob'])}; "
                             f"estimated GFR {g_new} mL/min ({stage_of(g_new)[0]}).")
                    st.button("↗️ Apply to simulator", key=f"apply_{prefix}_{n}", on_click=apply_changes,
                              args=(prefix, ch))
    tabs = st.tabs(["🔍 Why this result", "💊 Recommendation"])
    with tabs[0]:
        for name, d in top_drivers(exp2):
            st.write(f"{'🔺' if 'increases' in d else '🔻'} {name}: {d}")
        st.image(waterfall_png(exp2))
    with tabs[1]:
        for r in recommendation(p2 >= threshold, gfr2):
            st.write(f"➡️ {r}")
    egfr_explainer(scen["sc"], scen["age"])