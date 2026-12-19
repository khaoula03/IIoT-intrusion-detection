#libraries we will be using in our application
import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt
import seaborn as sns

#page configuration

st.set_page_config(
    page_title="Industrial IoT Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

#application header
st.title("🛡️ Industrial IoT Intrusion Detection")

st.caption(
    "Machine Learning-Based Network Security Monitoring"
)

#loading our previously trained models and features 

MODEL_DIR = "models"

decision_tree = joblib.load(
    os.path.join(MODEL_DIR, "decision_tree_model.pkl")
)

random_forest = joblib.load(
    os.path.join(MODEL_DIR, "random_forest_model.pkl")
)

feature_names = joblib.load(
    os.path.join(MODEL_DIR, "feature_names.pkl")
)

st.success("Trained models loaded successfully!")

# model selection side bar (random forest or decision tree)

st.subheader("Model Configuration")

selected_model = st.selectbox(
    "Choose a machine learning model:",
    ["Decision Tree", "Random Forest"]
)

st.write(f"Selected model: **{selected_model}**")


# uploading network traffic data

st.divider()
st.header("📂 Upload Network Traffic Data")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    # checking for missing features in the uploaded data

    missing_features = [
        col for col in feature_names
        if col not in data.columns
    ]

    if missing_features:

        st.error(f"Missing required features: {missing_features}")

    else:

        st.success("File uploaded successfully!")

        # preparing data 

        X_new = data[feature_names]

        st.subheader("Dataset Preview")
        st.dataframe(X_new.head())

        st.write("Number of records:", len(X_new))
        st.write("Number of features:", len(X_new.columns))

        # generate model predictions

        if selected_model == "Decision Tree":
            predictions = decision_tree.predict(X_new)

        else:
            predictions = random_forest.predict(X_new)

        st.success("Predictions completed!")

        # displaying model prediction results

        results = pd.DataFrame({
            "Prediction": pd.Series(predictions).map({
                0: "Normal",
                1: "Attack"
            })
        })

        st.divider()

        # traffic classification 

        st.subheader("Traffic Classification Summary")

        prediction_counts = results["Prediction"].value_counts()

        prediction_counts = prediction_counts.reindex(
            ["Normal", "Attack"], fill_value=0
        )

        col1, col2 = st.columns(2)

        with col1:

            st.write("**Prediction Counts**")
            st.dataframe(
                prediction_counts.rename("Number of Records"),
                height=120
            )

        with col2:

            # donut chart
            fig, ax = plt.subplots(figsize=(3, 2))

            ax.pie(
                prediction_counts,
                labels=prediction_counts.index,
                autopct=lambda p: f"{p:.2f}%",
                startangle=90,
                wedgeprops={"width": 0.4}
            )

            ax.set_title("Predicted Traffic Distribution")

            st.pyplot(fig)
            plt.close(fig)
        # detection results

        st.divider()
        st.subheader("Detection Results")

        st.dataframe(results.head(20), height=250)

        # model evaluation

        if "Target" in data.columns:

            y_true = data["Target"]

            accuracy = accuracy_score(y_true, predictions)

            precision = precision_score(
                y_true, predictions, zero_division=0
            )

            recall = recall_score(
                y_true, predictions, zero_division=0
            )

            f1 = f1_score(
                y_true, predictions, zero_division=0
            )

            st.divider()
            st.subheader("Model Performance")

            # performance table and chart

            performance = pd.DataFrame({
                "Metric": [
                    "Accuracy",
                    "Precision",
                    "Recall",
                    "F1-score"
                ],
                "Score (%)": [
                    accuracy * 100,
                    precision * 100,
                    recall * 100,
                    f1 * 100
                ]
            })

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Performance Metrics**")
                st.dataframe(
                    performance.style.format(
                        {"Score (%)": "{:.4f}%"}
                    ),
                    hide_index=True,
                    height=190
                )

            with col2:

                fig, ax = plt.subplots(figsize=(5, 3))

                ax.bar(
                    performance["Metric"],
                    performance["Score (%)"]
                )

                ax.set_ylabel("Score (%)")
                ax.set_title("Model Performance Metrics")
                ax.set_ylim(99.90, 100) #im starting from 99.90 to highlight small differences in performance metrics
                ax.grid(axis="y", linestyle="--", alpha=0.4)
                st.pyplot(fig)
                plt.close(fig)
                
                st.caption(
                    "Note: The vertical axis starts at 99.90% "
                    "to highlight small differences between performance metrics."
                )

                ax.tick_params(axis="x", rotation=15)


            # confusion matrix

            cm = confusion_matrix(y_true, predictions)

            st.divider()
            st.subheader("Confusion Matrix")

            col1, col2 = st.columns(2)

            with col1:

                cm_table = pd.DataFrame(
                    cm,
                    index=["Actual Normal", "Actual Attack"],
                    columns=["Predicted Normal", "Predicted Attack"]
                )

                st.write("**Confusion Matrix Values**")
                st.dataframe(cm_table, height=120)

            with col2:

                fig, ax = plt.subplots(figsize=(4, 3))

                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["Normal", "Attack"],
                    yticklabels=["Normal", "Attack"],
                    ax=ax
                )

                ax.set_xlabel("Predicted Label")
                ax.set_ylabel("Actual Label")

                st.pyplot(fig)
                plt.close(fig)

            #comparing models
            st.divider()
            st.subheader("Decision Tree vs Random Forest")

            # Generate predictions using both models

            dt_predictions = decision_tree.predict(X_new)
            rf_predictions = random_forest.predict(X_new)

            # Calculate performance metrics for both models

            comparison = pd.DataFrame({
                "Model": ["Decision Tree", "Random Forest"],

                "Accuracy": [
                    accuracy_score(y_true, dt_predictions) * 100,
                    accuracy_score(y_true, rf_predictions) * 100
                ],

                "Precision": [
                    precision_score(
                        y_true, dt_predictions, zero_division=0
                    ) * 100,
                    precision_score(
                        y_true, rf_predictions, zero_division=0
                    ) * 100
                ],

                "Recall": [
                    recall_score(
                        y_true, dt_predictions, zero_division=0
                    ) * 100,
                    recall_score(
                        y_true, rf_predictions, zero_division=0
                    ) * 100
                ],

                "F1-score": [
                    f1_score(
                        y_true, dt_predictions, zero_division=0
                    ) * 100,
                    f1_score(
                        y_true, rf_predictions, zero_division=0
                    ) * 100
                ]
            })

            # Display comparison table and chart

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Performance Comparison**")

                st.dataframe(
                    comparison.style.format({
                        "Accuracy": "{:.4f}%",
                        "Precision": "{:.4f}%",
                        "Recall": "{:.4f}%",
                        "F1-score": "{:.4f}%"
                    }),
                    hide_index=True,
                    height=120
                )

            with col2:

                fig, ax = plt.subplots(figsize=(5, 3))

                comparison.set_index("Model").plot(
                    kind="bar",
                    ax=ax,
                    width=0.7
                )

                # Zoom in to highlight small differences
                ax.set_ylim(99.90, 100)

                ax.set_ylabel("Score (%)")
                ax.set_title("Model Performance Comparison")
                ax.tick_params(axis="x", rotation=0)

                ax.legend(fontsize=8)
                ax.grid(axis="y", linestyle="--", alpha=0.4)

                st.pyplot(fig)
                plt.close(fig)

            st.caption(
                "Note: The vertical axis starts at 99.90% "
                "to make small performance differences visible."
            )


        else:

            st.info(
                "No Target column found. Predictions are displayed "
                "without evaluation metrics."
            )
