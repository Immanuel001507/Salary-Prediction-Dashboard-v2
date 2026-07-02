import time
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from prediction import (
    predict_salary,
    explain_salary
)

from dashboard import show_dashboard, _style_chart, BRAND_COLORSCALE

from components import (
    salary_card,
    prediction_skeleton,
    summary_card,
    category_card,
    explanation_card,
    generate_pdf_report
)

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Salary Prediction Dashboard",
    page_icon="💰",
    layout="wide"
)

# ==================================================
# SESSION STATE
# ==================================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==================================================
# LOAD CSS
# ==================================================

css_file = Path(__file__).parent / "styles" / "style.css"

if css_file.exists():
    with open(css_file, "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv("data/Salary_Data.csv")

job_titles = sorted(
    df["Job Title"].dropna().unique()
)

# ==================================================
# LOAD MODEL
# ==================================================

model = joblib.load("models/salary_model.pkl")

feature_columns = joblib.load(
    "models/feature_columns.pkl"
)

# ==================================================
# HERO HEADER
# ==================================================

st.markdown(
    """
    <div class="hero fade-in-up">
        <div class="hero-text">
            <div class="eyebrow">✨ Machine Learning · Regression</div>
            <h1 class="main-title">Salary Prediction Dashboard</h1>
            <p class="subtitle">Predict employee salaries instantly using a trained Machine Learning model.</p>
        </div>
        <div class="hero-icon">💼</div>
    </div>
    """,
    unsafe_allow_html=True
)

# ==================================================
# DASHBOARD
# ==================================================

show_dashboard(
    df,
    model,
    feature_columns
)

st.markdown("---")

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown(
    """
    <div class="sidebar-title">📊 Employee Information</div>
    <div class="sidebar-sub">Fill in the details below to generate a salary prediction.</div>
    """,
    unsafe_allow_html=True
)

with st.sidebar.container():
    st.markdown("**🧑 Personal Details**")
    age = st.number_input(
        "🎂 Age",
        18,
        100,
        25,
        help="Employee's age in years."
    )

    gender = st.selectbox(
        "⚧ Gender",
        [
            "Male",
            "Female",
            "Other"
        ],
        help="Employee's gender."
    )

st.sidebar.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

with st.sidebar.container():
    st.markdown("**🎓 Career Details**")
    education = st.selectbox(
        "🎓 Education Level",
        [
            "High School",
            "Bachelor's",
            "Master's",
            "PhD"
        ],
        help="Highest level of education completed."
    )

    job_title = st.selectbox(
        "💼 Job Title",
        job_titles,
        help="Select the closest matching job role."
    )

    experience = st.number_input(
        "📈 Years of Experience",
        0,
        50,
        1,
        help="Total years of professional experience."
    )

st.sidebar.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

predict_clicked = st.sidebar.button("🚀 Predict Salary")

st.sidebar.markdown("---")

with st.sidebar.expander("📁 Project Overview"):
    st.write(
        "This dashboard predicts employee salaries using a regression "
        "model trained on historical HR data, and includes analytics "
        "on the underlying dataset."
    )

with st.sidebar.expander("🤖 Model Information"):
    st.write("**Algorithm:** Linear/Random Forest Regression")
    st.write("**Library:** scikit-learn")
    st.write("**Serialization:** joblib (.pkl)")

with st.sidebar.expander("📊 Dataset Details"):
    st.write(f"**Total Records:** {len(df)}")
    st.write(f"**Unique Job Titles:** {df['Job Title'].nunique()}")
    st.write(f"**Features:** Age, Gender, Education, Job Title, Experience")

with st.sidebar.expander("🧭 Prediction Guide"):
    st.write(
        "1. Fill in personal and career details.\n"
        "2. Click **Predict Salary**.\n"
        "3. Review the predicted salary, category, and AI explanation.\n"
        "4. Download a PDF report if needed."
    )

with st.sidebar.expander("ℹ️ About"):
    st.write(
        "Built as a portfolio project demonstrating an end-to-end "
        "ML workflow: data processing, model training, and deployment "
        "through an interactive Streamlit dashboard."
    )

# ==================================================
# PREDICTION
# ==================================================

if predict_clicked:

    placeholder = st.empty()

    with placeholder.container():
        prediction_skeleton()

    # Brief, deliberate pause so the skeleton is visible before the
    # result is revealed — a professional loading experience.
    with st.spinner("🤖 AI is analyzing employee data..."):
        time.sleep(0.6)

        prediction = predict_salary(
            model=model,
            feature_columns=feature_columns,
            age=age,
            gender=gender,
            education=education,
            job_title=job_title,
            experience=experience
        )
        explanations = explain_salary(
            age,
            experience,
            education,
            job_title
        )

        st.session_state.history.append({
            "Age": age,
            "Gender": gender,
            "Education": education,
            "Job Title": job_title,
            "Experience": experience,
            "Predicted Salary": prediction
        })

    placeholder.empty()

    salary_card(prediction)

    comparison_df = pd.DataFrame({
        "Category": ["Dataset Average", "Predicted Salary"],
        "Salary": [df["Salary"].mean(), prediction]
    })

    fig = px.bar(
        comparison_df,
        x="Category",
        y="Salary",
        color="Category",
        title="Predicted Salary vs Dataset Average",
        text="Salary",
        color_discrete_sequence=BRAND_COLORSCALE
    )

    fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside", marker_line_width=0)

    fig.update_layout(showlegend=False)

    st.plotly_chart(_style_chart(fig, 400), use_container_width=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🤖 Algorithm",
            "Random Forest"
        )

    with col2:
        st.metric(
            "📊 Model Type",
            "Regression"
        )

    with col3:
        st.metric(
            "🎯 Status",
            "Ready"
        )

    summary_card(
        age,
        gender,
        education,
        job_title,
        experience
    )

    category_card(prediction)

    explanation_card(explanations)

    pdf_file = generate_pdf_report(
        age,
        gender,
        education,
        job_title,
        experience,
        prediction,
        explanations
    )

    with open(pdf_file, "rb") as pdf:

        st.download_button(
            label="📄 Download PDF Report",
            data=pdf,
            file_name="salary_report.pdf",
            mime="application/pdf"
        )

# ==================================================
# HISTORY
# ==================================================

if st.session_state.history:

    st.markdown("---")

    st.markdown(
        """
        <div class="section-label"><span class="dot"></span> Prediction History</div>
        """,
        unsafe_allow_html=True
    )

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.download_button(
            label="📥 Download History (CSV)",
            data=csv,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    with col_b:
        if st.button("🗑 Clear History"):
            st.session_state.history = []
            st.rerun()

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "Built with ❤️ using Python, Streamlit, Plotly and Scikit-Learn"
)
