import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# -----------------------------
# PAGE CONFIG
# -----------------------------

st.set_page_config(
    page_title="Smart Health Risk Prediction",
    page_icon="🏥",
    layout="wide"
)

# -----------------------------
# LOAD MODEL
# -----------------------------

model = joblib.load("models/health_model.pkl")

# -----------------------------
# CUSTOM CSS
# -----------------------------

st.markdown("""
<style>

.stApp{
    background-color:#f5f7fb;
}

.header{
    background:linear-gradient(135deg,#2563eb,#3b82f6);
    padding:25px;
    border-radius:20px;
    color:white;
    margin-bottom:20px;
}

.stButton > button{
    background:#2563eb !important;
    color:white !important;
    border:none !important;
    border-radius:10px !important;
    height:50px !important;
    font-weight:bold !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# HEADER
# -----------------------------

st.markdown("""
<div class="header">
<h1>🏥 Smart Health Risk Prediction System</h1>
<p>AI-Powered Diabetes Risk Assessment Dashboard</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# SIDEBAR
# -----------------------------

with st.sidebar:

    st.title("🏥 Health Dashboard")

    st.success("🤖 Random Forest Model")

    st.markdown("---")

    st.markdown("""
### 💡 Health Tips

✅ Exercise Daily

✅ Eat Healthy Food

✅ Drink More Water

✅ Reduce Sugar Intake

✅ Get Regular Checkups
""")

# -----------------------------
# INPUT SECTION
# -----------------------------

st.subheader("👤 Patient Information")
st.caption("Enter patient health details")

col1, col2 = st.columns(2)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=25
    )

    hypertension = st.selectbox(
        "Hypertension",
        ["No", "Yes"]
    )

    heart_disease = st.selectbox(
        "Heart Disease",
        ["No", "Yes"]
    )

with col2:

    smoking_history = st.selectbox(
        "Smoking History",
        [
            "never",
            "former",
            "current",
            "not current",
            "No Info",
            "ever"
        ]
    )

    bmi = st.number_input(
        "BMI",
        min_value=10.0,
        max_value=60.0,
        value=22.0
    )

    hba1c = st.number_input(
        "HbA1c Level",
        min_value=3.0,
        max_value=15.0,
        value=5.5
    )

    blood_glucose = st.number_input(
        "Blood Glucose Level",
        min_value=50,
        max_value=300,
        value=100
    )

predict_btn = st.button(
    "🔍 Predict Diabetes Risk",
    use_container_width=True
)

# -----------------------------
# PREDICTION
# -----------------------------

if predict_btn:

    gender_map = {
        "Female": 0,
        "Male": 1
    }

    smoking_map = {
        "No Info": 0,
        "current": 1,
        "ever": 2,
        "former": 3,
        "never": 4,
        "not current": 5
    }

    gender_encoded = gender_map[gender]
    smoking_encoded = smoking_map[smoking_history]

    hypertension_encoded = 1 if hypertension == "Yes" else 0
    heart_disease_encoded = 1 if heart_disease == "Yes" else 0

    features = np.array([[
        gender_encoded,
        age,
        hypertension_encoded,
        heart_disease_encoded,
        smoking_encoded,
        bmi,
        hba1c,
        blood_glucose
    ]])

    prediction = model.predict(features)

    probability = model.predict_proba(features)

    diabetes_probability = round(
        probability[0][1] * 100,
        2
    )

    st.markdown("## 📊 Prediction Results")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Age", age)

    with c2:
        st.metric("BMI", bmi)

    with c3:
        st.metric("HbA1c", hba1c)

    with c4:
        st.metric("Glucose", blood_glucose)

    if diabetes_probability < 30:

        risk_level = "🟢 LOW RISK"

    elif diabetes_probability < 70:

        risk_level = "🟡 MEDIUM RISK"

    else:

        risk_level = "🔴 HIGH RISK"

    st.subheader(risk_level)

    st.metric(
        "Diabetes Risk Score",
        f"{diabetes_probability}%"
    )

    # -----------------------------
    # GAUGE
    # -----------------------------

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=diabetes_probability,
        title={"text": "Risk Score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#2563eb"},
            "steps": [
                {"range": [0, 30], "color": "#22c55e"},
                {"range": [30, 70], "color": "#facc15"},
                {"range": [70, 100], "color": "#ef4444"}
            ]
        }
    ))

    gauge.update_layout(height=350)

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    # -----------------------------
    # REPORT
    # -----------------------------

    report = pd.DataFrame({
        "Parameter": [
            "Gender",
            "Age",
            "Hypertension",
            "Heart Disease",
            "Smoking History",
            "BMI",
            "HbA1c Level",
            "Blood Glucose",
            "Risk Score"
        ],
        "Value": [
            gender,
            age,
            hypertension,
            heart_disease,
            smoking_history,
            bmi,
            hba1c,
            blood_glucose,
            f"{diabetes_probability}%"
        ]
    })

    st.markdown("## 📝 Patient Report")

    st.dataframe(
        report,
        use_container_width=True
    )

    csv = report.to_csv(index=False)

    st.download_button(
        "📥 Download Report",
        csv,
        "patient_report.csv",
        "text/csv"
    )

    # -----------------------------
    # RECOMMENDATIONS
    # -----------------------------

    st.markdown("## 💡 Recommendations")

    if diabetes_probability < 30:

        st.success("""
Continue healthy lifestyle

• Exercise regularly

• Maintain balanced diet

• Routine checkups
""")

    elif diabetes_probability < 70:

        st.warning("""
Monitor your health closely

• Improve diet

• Reduce sugar intake

• Increase physical activity
""")

    else:

        st.error("""
Consult a healthcare professional

• Monitor blood glucose

• Follow medical advice

• Adopt healthy lifestyle changes
""")

# -----------------------------
# FOOTER
# -----------------------------

st.markdown("---")

st.markdown("""
<center>

### 🏥 Smart Health Risk Prediction System

AI-Powered Diabetes Risk Assessment Dashboard

Developed by Fahmeedha Mahaboob

</center>
""", unsafe_allow_html=True)