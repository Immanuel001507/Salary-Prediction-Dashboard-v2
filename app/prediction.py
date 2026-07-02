import pandas as pd


def predict_salary(
    model,
    feature_columns,
    age,
    gender,
    education,
    job_title,
    experience,
):
    """
    Predict salary using the trained model.
    """

    input_data = pd.DataFrame(
        [{
            "Age": age,
            "Gender": gender,
            "Education Level": education,
            "Job Title": job_title,
            "Years of Experience": experience
        }]
    )

    input_encoded = pd.get_dummies(input_data)

    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(input_encoded)[0]

    return prediction


def explain_salary(
    age,
    experience,
    education,
    job_title
):
    """
    Generate a simple AI-style explanation.
    """

    explanation = []

    # Experience
    if experience <= 2:
        explanation.append(
            "The employee has limited work experience, which generally results in a lower salary."
        )
    elif experience <= 5:
        explanation.append(
            "The employee has moderate experience, contributing positively to salary."
        )
    else:
        explanation.append(
            "The employee has extensive experience, which strongly increases salary."
        )

    # Age
    if age < 25:
        explanation.append(
            "The employee appears to be in an early career stage."
        )
    elif age < 40:
        explanation.append(
            "The employee is likely in the middle of their career."
        )
    else:
        explanation.append(
            "The employee has senior-level career maturity."
        )

    # Education
    if education in ["Master's", "PhD"]:
        explanation.append(
            "Higher education positively influenced the salary prediction."
        )
    else:
        explanation.append(
            "Education level provides a standard contribution to salary."
        )

    # Job title
    if any(word in job_title.lower() for word in ["manager", "director", "scientist", "engineer"]):
        explanation.append(
            "The selected job role is typically associated with higher salaries."
        )
    else:
        explanation.append(
            "The selected job role has a moderate salary range."
        )

    return explanation


def get_feature_importance(model, feature_columns):
    """
    Return feature importance if supported by the model.
    """

    if not hasattr(model, "feature_importances_"):
        return None

    importance = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Importance": model.feature_importances_,
        }
    )

    return importance.sort_values(
        by="Importance",
        ascending=False
    )