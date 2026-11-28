from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
RISK_MODEL_PATH = BASE_DIR / "models" / "Lia_FYDP_Reduced_Input_Risk_Model.joblib"
SGPA_MODEL_PATH = BASE_DIR / "models" / "Lia_FYDP_Reduced_Input_Expected_SGPA_Model.joblib"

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
    attendance, hours, regularity, prep, missed, difficulty, recent = (
        v[FEATURES[1]], v[FEATURES[2]], v[FEATURES[3]], v[FEATURES[4]],
        v[FEATURES[5]], v[FEATURES[6]], v[FEATURES[8]]
    )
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

@st.cache_resource
def load_models():
    if not RISK_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Risk model not found: {RISK_MODEL_PATH}")
    if not SGPA_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Expected-SGPA model not found: {SGPA_MODEL_PATH}")
    return joblib.load(RISK_MODEL_PATH), joblib.load(SGPA_MODEL_PATH)

st.set_page_config(page_title="Academic Risk & Learning Support", page_icon="🎓", layout="centered")
st.title("🎓 Student Academic Risk & Learning Support")
st.caption("Research prototype | Daffodil International University")
st.write(
    "Enter the student's academic information to generate an academic risk category, "
    "personalized learning recommendations, and an exploratory SGPA estimate."
)

with st.expander("Research scope and responsible use", expanded=True):
    st.info(
        "This is a research prototype, not an official university grading or decision-making system. "
        "Use fictional/sample data for demonstrations. Do not enter names, student IDs, email addresses, "
        "or other personally identifying information."
    )

with st.form("student_input_form"):
    st.subheader("Student Academic Information")
    values = {}
    for i, feature in enumerate(FEATURES):
        label = feature.split(". ", 1)[-1]
        values[feature] = st.selectbox(label, OPTIONS[feature], key=f"feature_{i}")
    submitted = st.form_submit_button("Generate Results", type="primary", use_container_width=True)

if submitted:
    try:
        risk_model, sgpa_model = load_models()
        input_df = pd.DataFrame([values], columns=FEATURES)
        risk = risk_model.predict(input_df)[0]
        estimate = float(sgpa_model.predict(input_df)[0])
        estimate = max(0.0, min(4.0, estimate))
        low = max(0.0, estimate - 0.47)
        high = min(4.0, estimate + 0.47)
        recommendations = make_recommendations(values)

        st.divider()
        st.subheader("1. Academic Risk Level")
        st.metric("Predicted Current-CGPA Risk Category", str(risk))

        st.subheader("2. Personalized Learning Recommendations")
        for item in recommendations:
            st.markdown(f"- {item}")

        st.subheader("3. Exploratory SGPA Estimate")
        st.metric("Self-expectation-based estimate", f"{estimate:.2f} / 4.00")
        st.write(f"Exploratory range: **{low:.2f} – {high:.2f}**")

        st.warning(
            "**Important research limitation:** The risk category is a proxy trained using "
            "current-CGPA labels. The SGPA estimate model was trained on only 178 students' "
            "self-reported Expected SGPA (MAE about 0.47; R² about 0.04). The range is estimate "
            "± held-out MAE, not a calibrated confidence interval and not a validated prediction "
            "of the actual current-semester final SGPA. Actual result prediction requires historical "
            "survey inputs linked to actual final SGPA outcomes."
        )
    except Exception as exc:
        st.error(f"Could not generate results: {exc}")
        st.caption("Check that both model files are present in the models/ folder and that package versions match requirements.txt.")

st.divider()
st.caption("For academic research demonstration only. Predictions should not be used as the sole basis for student decisions.")
