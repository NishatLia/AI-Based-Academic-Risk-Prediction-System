"""
Lia FYDP - Simplified Student Risk & Recommendation Prototype
Run with Python 3.12 IDLE (F5).
Keep this .py file and both .joblib files in the SAME folder.
Required packages: pandas, numpy, scikit-learn, joblib.
This is a research prototype. It does not provide validated actual final-SGPA prediction.
"""
import os
import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RISK_MODEL_FILE = os.path.join(BASE_DIR, "Lia_FYDP_Reduced_Input_Risk_Model.joblib")
SGPA_MODEL_FILE = os.path.join(BASE_DIR, "Lia_FYDP_Reduced_Input_Expected_SGPA_Model.joblib")

FEATURES = [
    "4. What was your previous semester SGPA range?",
    "6. What is your average class attendance?",
    "7. On average, how many hours do you study per day?",
    "8. How regularly do you study during the semester?",
    "9. How do you usually prepare for assignments, quizzes and exams?",
    "10. How often do you miss classes?",
    "11. How often do you face difficulty understanding course topics?",
    "18. Have you ever failed or repeated a course?",
    "19. How would you describe your recent academic performance?"
]

OPTIONS = {
    FEATURES[0]: ["Below 2.00", "2.00–2.24", "2.25–2.49", "2.50–2.74",
                  "2.75–2.99", "3.00–3.24", "3.25–3.49", "3.50–3.74", "3.75–4.00"],
    FEATURES[1]: ["Below 50%", "50–59%", "60–69%", "70–79%", "80–89%", "90–100%"],
    FEATURES[2]: ["Less than 1 hour", "1–2 hours", "2–3 hours", "3–4 hours", "More than 4 hours"],
    FEATURES[3]: ["Rarely", "Occasionally", "Several days a week", "Almost every day", "Every day"],
    FEATURES[4]: ["Very little preparation", "Only before the exam", "A few days before",
                  "A few weeks before", "Regularly throughout the semester"],
    FEATURES[5]: ["Never", "Rarely", "Sometimes", "Often", "Very often"],
    FEATURES[6]: ["Never", "Rarely", "Sometimes", "Often", "Very often"],
    FEATURES[7]: ["Yes", "No"],
    FEATURES[8]: ["Significantly decreasing", "Slightly decreasing", "Stable",
                  "Slightly improving", "Improving"]
}

def make_recommendations(v):
    recs = []
    attendance = v[FEATURES[1]]
    hours = v[FEATURES[2]]
    regularity = v[FEATURES[3]]
    prep = v[FEATURES[4]]
    missed = v[FEATURES[5]]
    difficulty = v[FEATURES[6]]
    recent = v[FEATURES[8]]

    if attendance in ["Below 50%", "50–59%", "60–69%"]:
        recs.append("Improve class attendance with a realistic weekly target; review missed lecture notes within 24 hours.")
    if missed in ["Often", "Very often"]:
        recs.append("Plan to attend scheduled classes and catch up on missed lessons using lecture notes.")
    if hours == "Less than 1 hour":
        recs.append("Start with a focused 30–45 minute study session daily, then increase gradually.")
    elif hours == "1–2 hours":
        recs.append("Set a consistent daily study block and distribute study time across your courses.")
    if regularity in ["Rarely", "Occasionally"]:
        recs.append("Create a weekly timetable with short daily sessions and review your progress every week.")
    if prep in ["Very little preparation", "Only before the exam", "A few days before"]:
        recs.append("Begin weekly revision, divide topics into small units, and practise questions before exams.")
    if difficulty in ["Often", "Very often"]:
        recs.append("List difficult topics, seek help from instructors or peers, and practise topic-wise questions.")
    if recent in ["Significantly decreasing", "Slightly decreasing"]:
        recs.append("Review recent low-performing topics and seek feedback before the next assessment.")
    if not recs:
        recs.append("Maintain your current study habits and review your academic progress every week.")
    return recs

root = tk.Tk()
root.title("Lia FYDP | Student Academic Support")
root.geometry("820x760")
root.minsize(720, 650)

style = ttk.Style()
try:
    style.theme_use("clam")
except tk.TclError:
    pass

outer = ttk.Frame(root, padding=16)
outer.pack(fill="both", expand=True)
ttk.Label(outer, text="Student Academic Risk & Learning Support",
          font=("Arial", 17, "bold")).pack(anchor="w")
ttk.Label(outer,
          text="Answer 9 relevant questions. No model file selection is needed; the models load automatically.",
          wraplength=780).pack(anchor="w", pady=(5, 12))

form = ttk.Frame(outer)
form.pack(fill="x")
variables = {}
for i, feature in enumerate(FEATURES):
    label = feature.split(". ", 1)[-1]
    ttk.Label(form, text=label, font=("Arial", 9, "bold")).grid(
        row=i, column=0, sticky="w", padx=(0, 12), pady=5)
    var = tk.StringVar(value=OPTIONS[feature][0])
    variables[feature] = var
    combo = ttk.Combobox(form, textvariable=var, values=OPTIONS[feature],
                         state="readonly", width=34)
    combo.grid(row=i, column=1, sticky="ew", pady=5)
form.columnconfigure(1, weight=1)

output_frame = ttk.LabelFrame(outer, text="Your Results", padding=10)
output_frame.pack(fill="both", expand=True, pady=(14, 8))
output = tk.Text(output_frame, height=15, wrap="word", font=("Arial", 10))
output.pack(fill="both", expand=True)

def generate():
    try:
        if not os.path.exists(RISK_MODEL_FILE):
            raise FileNotFoundError(
                "Risk model file is missing. Keep both .joblib files beside this Python file.")
        if not os.path.exists(SGPA_MODEL_FILE):
            raise FileNotFoundError(
                "Expected-SGPA exploratory model file is missing. Keep both .joblib files beside this Python file.")

        risk_model = joblib.load(RISK_MODEL_FILE)
        sgpa_model = joblib.load(SGPA_MODEL_FILE)
        values = {feature: variables[feature].get() for feature in FEATURES}
        input_df = pd.DataFrame([values], columns=FEATURES)

        risk = risk_model.predict(input_df)[0]
        estimate = float(sgpa_model.predict(input_df)[0])
        estimate = max(0.0, min(4.0, estimate))
        # Broad exploratory band using held-out MAE (~0.47); not a calibrated confidence interval.
        low = max(0.0, estimate - 0.47)
        high = min(4.0, estimate + 0.47)
        recs = make_recommendations(values)

        output.delete("1.0", "end")
        output.insert("end", "1. ACADEMIC RISK LEVEL\n")
        output.insert("end", f"Predicted Current-CGPA Risk Category: {risk}\n\n")
        output.insert("end", "2. PERSONALIZED LEARNING RECOMMENDATIONS\n")
        for n, item in enumerate(recs, 1):
            output.insert("end", f"{n}. {item}\n")
        output.insert("end", "\n3. EXPLORATORY SGPA ESTIMATE\n")
        output.insert("end", f"Self-expectation-based estimate: {estimate:.2f} / 4.00\n")
        output.insert("end", f"Exploratory range: {low:.2f} – {high:.2f}\n\n")
        output.insert("end",
            "IMPORTANT RESEARCH LIMITATION:\n"
            "The risk category is a proxy trained using current-CGPA labels. "
            "The SGPA estimate model was trained on only 178 students' self-reported Expected SGPA "
            "(MAE about 0.47; R² about 0.04). The range is estimate ± held-out MAE, "
            "not a calibrated confidence interval and NOT a validated prediction of the actual "
            "current-semester final SGPA. Actual result prediction requires historical survey inputs "
            "linked to actual final SGPA outcomes.\n")
    except Exception as exc:
        messagebox.showerror("Could not generate results", str(exc))

def clear():
    output.delete("1.0", "end")
    for feature in FEATURES:
        variables[feature].set(OPTIONS[feature][0])

buttons = ttk.Frame(outer)
buttons.pack(fill="x", pady=(4, 0))
ttk.Button(buttons, text="Generate Risk + Recommendations + SGPA Estimate",
           command=generate).pack(side="left")
ttk.Button(buttons, text="Clear", command=clear).pack(side="left", padx=8)

root.mainloop()
