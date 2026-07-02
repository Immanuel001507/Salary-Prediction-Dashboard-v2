import streamlit as st
from fpdf import FPDF


# ----------------------------
# Salary Card
# ----------------------------
def salary_card(prediction):
    """
    Premium gradient card showing the predicted salary.
    (Same signature/behavior as before — UI only.)
    """

    st.markdown(
        f"""
        <div class="salary-card fade-in-up">
            <div class="label">💰 Predicted Salary</div>
            <div class="amount">₹{prediction:,.0f}</div>
            <div class="badge">✔ Model Confidence: High</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------
# Loading Skeleton (replaces balloons/confetti)
# ----------------------------
def prediction_skeleton():
    """
    Professional skeleton placeholder shown while the model runs,
    instead of a balloons/confetti effect.
    """

    st.markdown(
        """
        <div class="skeleton-wrap fade-in">
            <div class="skeleton-line short"></div>
            <div class="skeleton-line full"></div>
            <div class="skeleton-line mid"></div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------
# Summary Card
# ----------------------------
def summary_card(
    age,
    gender,
    education,
    job_title,
    experience
):

    st.markdown(
        f"""
        <div class="glass-card fade-in-up delay-1">
            <h4>📋 Input Summary</h4>
            <div class="summary-row"><span class="k">Age</span><span class="v">{age}</span></div>
            <div class="summary-row"><span class="k">Gender</span><span class="v">{gender}</span></div>
            <div class="summary-row"><span class="k">Education</span><span class="v">{education}</span></div>
            <div class="summary-row"><span class="k">Job Title</span><span class="v">{job_title}</span></div>
            <div class="summary-row"><span class="k">Experience</span><span class="v">{experience} Years</span></div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------
# Salary Category
# ----------------------------
def category_card(prediction):

    if prediction < 50000:
        category = "🟡 Entry Level"

    elif prediction < 100000:
        category = "🟢 Mid Level"

    elif prediction < 150000:
        category = "🔵 Senior Level"

    else:
        category = "🟣 Executive Level"

    st.markdown(
        f"""
        <div class="glass-card fade-in-up delay-2">
            <h4>🏆 Salary Category</h4>
            <span class="category-pill">{category}</span>
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------
# AI Explanation
# ----------------------------
def explanation_card(explanations):

    items_html = "".join(
        f'<div class="explanation-item"><span class="icon">➜</span><span>{item}</span></div>'
        for item in explanations
    )

    st.markdown(
        f"""
        <div class="glass-card fade-in-up delay-3">
            <h4>🧠 AI Explanation</h4>
            {items_html}
        </div>
        """,
        unsafe_allow_html=True
    )


# ----------------------------
# PDF Report
# ----------------------------
def generate_pdf_report(
    age,
    gender,
    education,
    job_title,
    experience,
    salary,
    explanations
):
    """
    Unchanged report-generation logic — only the calling UI was redesigned.
    """

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font("Arial", "B", 18)
    pdf.cell(0, 10, "Salary Prediction Report", ln=True, align="C")

    pdf.ln(8)

    pdf.set_font("Arial", "", 12)

    pdf.cell(0, 10, f"Age: {age}", ln=True)
    pdf.cell(0, 10, f"Gender: {gender}", ln=True)
    pdf.cell(0, 10, f"Education: {education}", ln=True)
    pdf.cell(0, 10, f"Job Title: {job_title}", ln=True)
    pdf.cell(0, 10, f"Experience: {experience} Years", ln=True)
    pdf.cell(0, 10, f"Predicted Salary: Rs. {salary:,.0f}", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "AI Explanation", ln=True)

    pdf.set_font("Arial", "", 11)

    for item in explanations:
        pdf.multi_cell(0, 8, "- " + item)

    filename = "salary_report.pdf"

    pdf.output(filename)

    return filename
