
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)


# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="XGBoost Classification Dashboard",
    page_icon="🎓",
    layout="wide"
)


# --------------------------------
# 2. DASHBOARD TITLE
# --------------------------------

st.title("🎓 Student Pass/Fail Prediction")
st.subheader("Machine Learning Dashboard using XGBoost")

st.write(
    "This application predicts whether a student will pass or fail "
    "based on study hours, attendance, and previous marks."
)

st.divider()


# --------------------------------
# 3. CREATE DATASET
# --------------------------------

data = {
    "Study_Hours": [
        2, 3, 1, 4, 2, 5, 3, 4, 6, 7,
        8, 9, 6, 7, 8, 10, 5, 9, 3, 2,
        4, 7, 8, 5, 6, 10, 1, 9, 4, 7
    ],

    "Attendance": [
        50, 55, 40, 60, 45, 65, 50, 58, 70, 75,
        80, 85, 72, 78, 82, 90, 68, 88, 52, 48,
        62, 73, 84, 66, 74, 95, 35, 87, 57, 80
    ],

    "Previous_Marks": [
        40, 45, 35, 50, 42, 55, 48, 52, 60, 65,
        70, 75, 62, 68, 72, 85, 58, 80, 43, 38,
        53, 67, 76, 57, 64, 90, 30, 82, 49, 70
    ],

    "Result": [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 0, 0,
        0, 1, 1, 0, 1, 1, 0, 1, 0, 1
    ]
}

df = pd.DataFrame(data)

X = df.drop("Result", axis=1)
y = df["Result"]


# --------------------------------
# 4. SPLIT DATASET
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# --------------------------------
# 5. TRAIN XGBOOST MODEL
# --------------------------------

@st.cache_resource
def train_model(X_train, y_train):

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=42
    )

    model.fit(X_train, y_train)

    return model


model = train_model(X_train, y_train)


# --------------------------------
# 6. MODEL PREDICTIONS
# --------------------------------

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]


# --------------------------------
# 7. MODEL EVALUATION
# --------------------------------

accuracy = accuracy_score(y_test, y_pred)

roc_auc = roc_auc_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)

report = classification_report(
    y_test,
    y_pred,
    target_names=["Fail", "Pass"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()


# --------------------------------
# 8. SIDEBAR
# --------------------------------

st.sidebar.title("Dashboard Navigation")

st.sidebar.info(
    "Model: XGBoost Classifier\n\n"
    "Problem: Binary Classification\n\n"
    "Classes: Pass / Fail"
)

st.sidebar.write("### Dataset Information")

st.sidebar.metric("Total Students", len(df))

st.sidebar.metric("Training Samples", len(X_train))

st.sidebar.metric("Testing Samples", len(X_test))


# --------------------------------
# 9. DASHBOARD TABS
# --------------------------------

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "📈 Model Evaluation",
    "⭐ Feature Importance",
    "🔮 Make Prediction"
])


# --------------------------------
# TAB 1: OVERVIEW
# --------------------------------

with tab1:

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Students", len(df))

    with col2:
        st.metric("Passed Students", int((y == 1).sum()))

    with col3:
        st.metric("Failed Students", int((y == 0).sum()))

    st.subheader("Student Dataset")

    display_df = df.copy()

    display_df["Result"] = display_df["Result"].map({
        0: "Fail",
        1: "Pass"
    })

    st.dataframe(display_df, width="stretch")

    st.subheader("Pass and Fail Distribution")

    result_counts = (
        display_df["Result"]
        .value_counts()
        .reindex(["Pass", "Fail"], fill_value=0)
    )

    st.bar_chart(result_counts)

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe(), width="stretch")


# --------------------------------
# TAB 2: MODEL EVALUATION
# --------------------------------

with tab2:

    st.header("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "ROC AUC Score",
            f"{roc_auc:.3f}"
        )

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots()

    ax.imshow(cm, cmap="Blues")

    ax.set_title("Confusion Matrix")

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="black"
            )

    st.pyplot(fig)

    plt.close(fig)

    st.subheader("Classification Report")

    st.dataframe(report_df, width="stretch")


# --------------------------------
# TAB 3: FEATURE IMPORTANCE
# --------------------------------

with tab3:

    st.header("Feature Importance")

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.dataframe(importance_df, width="stretch")

    fig, ax = plt.subplots()

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.set_xlabel("Importance Score")

    ax.set_ylabel("Features")

    ax.set_title("XGBoost Feature Importance")

    ax.invert_yaxis()

    st.pyplot(fig)

    plt.close(fig)


# --------------------------------
# TAB 4: MAKE PREDICTION
# --------------------------------

with tab4:

    st.header("Predict Student Result")

    st.write(
        "Enter the student's information below "
        "to predict whether they will pass or fail."
    )

    with st.form("student_prediction_form"):

        study_hours = st.number_input(
            "Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=8.0,
            step=0.5
        )

        attendance = st.number_input(
            "Attendance Percentage",
            min_value=0.0,
            max_value=100.0,
            value=85.0,
            step=1.0
        )

        previous_marks = st.number_input(
            "Previous Marks",
            min_value=0.0,
            max_value=100.0,
            value=75.0,
            step=1.0
        )

        submit = st.form_submit_button(
            "Predict Student Result"
        )

    if submit:

        new_student = pd.DataFrame({
            "Study_Hours": [study_hours],
            "Attendance": [attendance],
            "Previous_Marks": [previous_marks]
        })

        prediction = model.predict(new_student)

        probabilities = model.predict_proba(new_student)

        pass_probability = probabilities[0][1]

        fail_probability = probabilities[0][0]

        st.divider()

        st.subheader("Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Pass Probability",
                f"{pass_probability * 100:.2f}%"
            )

        with col2:

            st.metric(
                "Fail Probability",
                f"{fail_probability * 100:.2f}%"
            )

        if prediction[0] == 1:

            st.success("🎉 Prediction: Student will PASS")

        else:

            st.error("Prediction: Student will FAIL")

        st.subheader("Student Information")

        st.dataframe(new_student, width="stretch")


# --------------------------------
# 10. FOOTER
# --------------------------------

st.divider()

st.caption(
    "XGBoost Student Classification Project | "
    "Built with Python, Scikit-learn and Streamlit"
)
