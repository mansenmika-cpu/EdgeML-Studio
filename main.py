# main.py
import io
import os
import joblib
import m2cgen as m2c
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from sklearn.metrics import confusion_matrix

from dataset import prepare_data
from edge_exporter import render_pytorch_deployment_tab
import random_forest
import xgboost_model
import lightgbm_model
import knn_model
import svm_model
import kmeans_model
import pca_model
import decision_tree
import logistic_regression
import linear_regression
import image_trainer
import audio_trainer

# --- Page & Theme Configuration ---
st.set_page_config(
    page_title="EdgeML Studio | Model Trainer & IoT Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 15px 20px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Sidebar: Global Studio Mode ---
with st.sidebar:
    st.title("⚡ EdgeML Studio")
    st.caption("Train, evaluate, and export ML models for Edge & IoT devices.")
    st.divider()

    modality = st.radio(
        "Studio Mode",
        ["📊 Tabular (CSV)", "🖼️ Image (PyTorch)", "🎙️ Audio (PyTorch)"],
        horizontal=False
    )
    st.divider()

# ==============================================================================
# MODE 1: TABULAR ML (CSV)
# ==============================================================================
if modality == "📊 Tabular (CSV)":
    with st.sidebar:
        st.subheader("1. Upload Dataset")
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"], label_visibility="collapsed")

        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)

            st.subheader("2. Data Setup")
            target_col = st.selectbox(
                "Target Column (y)",
                options=df.columns,
                index=len(df.columns) - 1,
                help="Target label for supervised models (excluded from features in K-Means and PCA)."
            )
            test_size = st.slider("Test Split (%)", 10, 50, 20, step=5) / 100.0

            st.subheader("3. Algorithm & Tuning")
            model_choice = st.selectbox(
                "Select Algorithm",
                [
                    "Random Forest",
                    "XGBoost",
                    "LightGBM",
                    "KNN (K-Nearest Neighbors)",
                    "SVM (Support Vector Machine)",
                    "K-Means Clustering",
                    "PCA (Principal Component Analysis)",
                    "Decision Tree",
                    "Logistic Regression",
                    "Linear Regression"
                ]
            )

            auto_tune = st.toggle("Auto-Tune Hyperparameters", value=True)
            params = {"auto_tune": auto_tune}

            if auto_tune:
                if model_choice == "K-Means Clustering":
                    st.info("Silhouette optimization will test k = 2 to 10 clusters automatically.")
                elif model_choice == "PCA (Principal Component Analysis)":
                    st.info("Automatically selects the minimum components needed to retain 95% variance.")
                else:
                    st.info("Cross-Validation will automatically search for optimal parameters.")
            else:
                with st.expander("Manual Hyperparameters", expanded=True):
                    if model_choice == "Random Forest":
                        params["n_estimators"] = st.slider("n_estimators (Trees)", 5, 500, 100, step=5)
                        limit_depth = st.checkbox("Limit max_depth (IoT friendly)", value=True)
                        params["max_depth"] = st.slider("max_depth", 1, 30, 8) if limit_depth else None
                        params["min_samples_split"] = st.slider("min_samples_split", 2, 20, 2)

                    elif model_choice == "XGBoost":
                        params["n_estimators"] = st.slider("n_estimators (Boosting Rounds)", 10, 500, 100, step=10)
                        params["max_depth"] = st.slider("max_depth", 1, 15, 6)
                        params["learning_rate"] = st.number_input("learning_rate", 0.01, 1.0, 0.1, step=0.01)
                        params["subsample"] = st.slider("subsample", 0.5, 1.0, 0.8, step=0.05)

                    elif model_choice == "LightGBM":
                        params["n_estimators"] = st.slider("n_estimators (Boosting Rounds)", 10, 500, 100, step=10)
                        params["num_leaves"] = st.slider("num_leaves", 7, 127, 31, step=4)
                        params["max_depth"] = st.slider("max_depth (-1 = Unlimited)", -1, 20, -1)
                        params["learning_rate"] = st.number_input("learning_rate", 0.01, 1.0, 0.1, step=0.01)

                    elif model_choice == "KNN (K-Nearest Neighbors)":
                        params["n_neighbors"] = st.slider("n_neighbors (k)", 1, 31, 5, step=2)
                        params["weights"] = st.selectbox("weights", ["uniform", "distance"])
                        params["metric"] = st.selectbox("Distance metric", ["minkowski", "euclidean", "manhattan"])

                    elif model_choice == "SVM (Support Vector Machine)":
                        params["C"] = st.number_input("C (Regularization)", 0.01, 100.0, 1.0, step=0.1)
                        params["kernel"] = st.selectbox("kernel", ["rbf", "linear", "poly", "sigmoid"])
                        params["gamma"] = st.selectbox("gamma", ["scale", "auto"])

                    elif model_choice == "K-Means Clustering":
                        params["n_clusters"] = st.slider("n_clusters (k)", 2, 15, 3, step=1)
                        params["init"] = st.selectbox("Centroid Init", ["k-means++", "random"])
                        params["max_iter"] = st.slider("max_iter", 100, 1000, 300, step=50)

                    elif model_choice == "PCA (Principal Component Analysis)":
                        max_comps = max(1, df.shape[1] - 1)
                        params["n_components"] = st.slider("n_components", 1, max_comps, min(2, max_comps), step=1)
                        params["svd_solver"] = st.selectbox("svd_solver", ["auto", "full", "randomized"])

                    elif model_choice == "Decision Tree":
                        params["criterion"] = st.selectbox("criterion", ["gini", "entropy", "log_loss"])
                        limit_depth = st.checkbox("Limit max_depth (IoT friendly)", value=True)
                        params["max_depth"] = st.slider("max_depth", 1, 30, 6) if limit_depth else None
                        params["min_samples_split"] = st.slider("min_samples_split", 2, 20, 2)

                    elif model_choice == "Logistic Regression":
                        params["C"] = st.number_input("C (Regularization)", 0.01, 100.0, 1.0, step=0.1)
                        params["max_iter"] = st.slider("max_iter", 100, 1000, 500, step=50)

                    elif model_choice == "Linear Regression":
                        params["fit_intercept"] = st.checkbox("fit_intercept", value=True)

            st.divider()
            train_clicked = st.button("🚀 Train Model", type="primary", use_container_width=True)
        else:
            df = None
            train_clicked = False

    if df is None:
        st.title("Welcome to EdgeML Studio")
        st.markdown("Upload a CSV dataset in the left sidebar—or switch to **Image (PyTorch)** or **Audio (PyTorch)** mode.")

        c1, c2, c3 = st.columns(3)
        c1.info("**1. Tabular AutoML**\n\nTrain Random Forest, XGBoost, LightGBM, KNN, SVM, K-Means, PCA, and Linear models.")
        c2.info("**2. PyTorch Vision & Audio**\n\nTrain TinyEdgeCNN, MobileNetV3, ResNet18, and 2D Mel-Spectrogram CNNs on zipped datasets.")
        c3.info("**3. Direct ESP32 `.h` Export**\n\nExport zero-dependency C99 headers (`.h`) and ready-to-edit Arduino starter sketches across all modes.")

    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Samples", f"{df.shape[0]:,}")
        k2.metric("Input Features", f"{df.shape[1] - 1}")
        k3.metric("Missing Cells", f"{int(df.isna().sum().sum())}")
        target_unique = df[target_col].nunique()
        k4.metric("Target Classes / Unique", f"{target_unique}")

        if train_clicked:
            try:
                X_train, X_test, y_train, y_test = prepare_data(df, target_col, test_size=test_size)

                with st.spinner(f"Training & evaluating {model_choice}..."):
                    if model_choice == "Random Forest":
                        results = random_forest.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "XGBoost":
                        results = xgboost_model.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "LightGBM":
                        results = lightgbm_model.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "KNN (K-Nearest Neighbors)":
                        results = knn_model.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "SVM (Support Vector Machine)":
                        results = svm_model.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "K-Means Clustering":
                        results = kmeans_model.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "PCA (Principal Component Analysis)":
                        results = pca_model.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "Decision Tree":
                        results = decision_tree.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "Logistic Regression":
                        results = logistic_regression.train_and_evaluate(X_train, X_test, y_train, y_test, **params)
                    elif model_choice == "Linear Regression":
                        results = linear_regression.train_and_evaluate(X_train, X_test, y_train, y_test, **params)

                st.session_state["results"] = results
                st.session_state["model_name"] = model_choice
                st.session_state["feature_names"] = list(X_train.columns)
                st.session_state["X_test"] = X_test
                st.session_state["y_test"] = y_test
                st.session_state["raw_features"] = [c for c in df.columns if c != target_col]
                st.session_state["target_col"] = target_col
                st.toast(f"{model_choice} trained successfully!", icon="✅")

            except Exception as e:
                st.error(f"Training failed: {e}")
                st.info("Tip: Check that your Target Column matches the algorithm type.")

        tab_data, tab_eval, tab_play, tab_iot = st.tabs([
            "📊 Data Explorer",
            "🎯 Model Evaluation",
            "🧪 Live Prediction Playground",
            "🔌 IoT & Edge Deployment"
        ])

        # TAB 1: DATA EXPLORER
        with tab_data:
            col_left, col_right = st.columns([1.4, 1])
            with col_left:
                st.subheader("Dataset Preview")
                st.dataframe(df.head(20), use_container_width=True, height=340)

            with col_right:
                st.subheader(f"Target Distribution (`{target_col}`)")
                if target_unique <= 25:
                    counts = df[target_col].value_counts()
                    st.bar_chart(counts, height=340)
                else:
                    st.line_chart(df[target_col], height=340)

            with st.expander("Statistical Summary & Data Types"):
                st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

        # TAB 2: MODEL EVALUATION DASHBOARD
        with tab_eval:
            if "results" not in st.session_state:
                st.info("Click **🚀 Train Model** in the sidebar to view performance metrics and charts.")
            else:
                res = st.session_state["results"]
                m_name = st.session_state["model_name"]
                f_names = st.session_state["feature_names"]
                X_test = st.session_state["X_test"]
                y_test = st.session_state["y_test"]
                model = res["model"]

                st.subheader(f"{m_name} — Performance Overview")

                m1, m2, m3 = st.columns(3)
                if res.get("is_pca"):
                    m1.metric(res["metric_name"], f"{res['metric_value'] * 100:.2f}%")
                    m2.metric("Reconstruction MSE", f"{res['mse']:.4f}")
                    m3.metric("Components Retained", f"{len(res['pc_names'])} / {len(f_names)}")
                else:
                    m1.metric(res["metric_name"], f"{res['metric_value']:.4f}")
                    if "f1_weighted" in res:
                        m2.metric("Weighted F1 Score", f"{res['f1_weighted']:.4f}")
                    elif "mse" in res:
                        m2.metric("Mean Squared Error (MSE)", f"{res['mse']:.4f}")
                    elif "inertia" in res:
                        m2.metric("Inertia (WCSS)", f"{res['inertia']:.2f}")

                    if res.get("cv_score") is not None:
                        cv_label = "Train Silhouette Score" if res.get("is_clustering") else "Cross-Validation Score"
                        m3.metric(cv_label, f"{res['cv_score']:.4f}")

                if "best_params" in res:
                    with st.expander("Selected Hyperparameters", expanded=True):
                        st.json(res["best_params"])

                st.divider()
                chart_col1, chart_col2 = st.columns(2)

                with chart_col1:
                    if res.get("is_pca"):
                        st.markdown("**Explained Variance per Principal Component (%)**")
                        st.bar_chart(res["variance_df"][["Explained Variance (%)"]])
                    elif res.get("is_clustering"):
                        st.markdown("**Samples per Cluster**")
                        cluster_df = res["cluster_counts"].rename("Samples").to_frame()
                        cluster_df.index = [f"Cluster {i}" for i in cluster_df.index]
                        st.bar_chart(cluster_df)
                    elif "report" in res:
                        y_pred = model.predict(X_test)
                        st.markdown("**Confusion Matrix**")
                        labels = sorted(list(set(y_test) | set(y_pred)))
                        cm = confusion_matrix(y_test, y_pred, labels=labels)
                        cm_df = pd.DataFrame(
                            cm,
                            index=[f"Actual: {l}" for l in labels],
                            columns=[f"Pred: {l}" for l in labels]
                        )
                        st.dataframe(cm_df, use_container_width=True)
                    else:
                        y_pred = model.predict(X_test)
                        st.markdown("**Actual vs. Predicted Values**")
                        comp_df = pd.DataFrame({"Actual": y_test.values, "Predicted": y_pred}).reset_index(drop=True)
                        st.line_chart(comp_df)

                with chart_col2:
                    if res.get("is_pca"):
                        st.markdown("**Component Loadings Matrix (Feature Contributions)**")
                        st.dataframe(res["loadings_df"].style.format("{:.3f}"), use_container_width=True)
                    elif res.get("is_clustering"):
                        st.markdown("**Cluster Centroids (Original Feature Scale)**")
                        st.dataframe(res["centroids"].style.format("{:.2f}"), use_container_width=True)
                    else:
                        st.markdown("**Feature Importance / Weights**")
                        estimator = res.get("exportable_model", model[-1] if hasattr(model, "steps") else model)
                        if hasattr(estimator, "feature_importances_"):
                            imp_df = pd.DataFrame({
                                "Feature": f_names,
                                "Importance": estimator.feature_importances_
                            }).sort_values("Importance", ascending=False).set_index("Feature")
                            st.bar_chart(imp_df)
                        elif hasattr(estimator, "coef_") and estimator.coef_ is not None:
                            coefs = np.abs(estimator.coef_).mean(axis=0) if estimator.coef_.ndim > 1 else np.abs(estimator.coef_)
                            imp_df = pd.DataFrame({
                                "Feature": f_names,
                                "Weight Magnitude": coefs
                            }).sort_values("Weight Magnitude", ascending=False).set_index("Feature")
                            st.bar_chart(imp_df)
                        else:
                            st.caption("Feature weights are not directly defined for non-linear kernels (RBF/Poly) or KNN.")

                if "report" in res:
                    with st.expander("Detailed Per-Class Metrics (Precision, Recall, F1)"):
                        rep_df = pd.DataFrame(res["report"]).transpose()
                        st.dataframe(rep_df.style.format("{:.2f}"), use_container_width=True)

        # TAB 3: LIVE PREDICTION PLAYGROUND
        with tab_play:
            if "results" not in st.session_state:
                st.info("Train a model first to test live predictions.")
            else:
                st.subheader("Interactive Inference Simulator")
                st.caption("Adjust feature values below to simulate sensor readings or new data points.")

                res = st.session_state["results"]
                model = res["model"]
                raw_cols = st.session_state["raw_features"]
                encoded_cols = st.session_state["feature_names"]

                input_data = {}
                cols = st.columns(min(3, max(1, len(raw_cols))))

                for idx, col_name in enumerate(raw_cols):
                    with cols[idx % len(cols)]:
                        if pd.api.types.is_numeric_dtype(df[col_name]):
                            min_val = float(df[col_name].min())
                            max_val = float(df[col_name].max())
                            mean_val = float(df[col_name].mean())
                            input_data[col_name] = st.number_input(
                                f"{col_name}",
                                value=round(mean_val, 3),
                                min_value=min_val - abs(min_val) * 0.5,
                                max_value=max_val + abs(max_val) * 0.5
                            )
                        else:
                            options = df[col_name].dropna().unique().tolist()
                            input_data[col_name] = st.selectbox(f"{col_name}", options=options)

                btn_label = "Transform to Principal Components" if res.get("is_pca") else "Predict Result"
                if st.button(btn_label, type="primary"):
                    input_df = pd.DataFrame([input_data])
                    input_encoded = pd.get_dummies(input_df, drop_first=True)
                    input_encoded = input_encoded.reindex(columns=encoded_cols, fill_value=0)

                    if res.get("is_pca"):
                        transformed = model.transform(input_encoded)[0]
                        pc_df = pd.DataFrame({
                            "Component": res["pc_names"],
                            "Projected Value": np.round(transformed, 4)
                        }).set_index("Component")
                        st.success(f"### Reduced {len(encoded_cols)} features → {len(transformed)} Principal Components")
                        st.dataframe(pc_df.T, use_container_width=True)
                        st.bar_chart(pc_df)
                    elif res.get("is_clustering"):
                        pred = model.predict(input_encoded)[0]
                        st.success(f"### Assigned Cluster: **Cluster {pred}**")
                        dists = model.transform(input_encoded)[0]
                        dist_df = pd.DataFrame({
                            "Cluster": [f"Cluster {i}" for i in range(len(dists))],
                            "Euclidean Distance": dists
                        }).set_index("Cluster")
                        st.bar_chart(dist_df)
                    else:
                        pred = model.predict(input_encoded)[0]
                        st.success(f"### Predicted `{st.session_state['target_col']}`: **{pred}**")

                        if hasattr(model, "predict_proba"):
                            probs = model.predict_proba(input_encoded)[0]
                            prob_df = pd.DataFrame({
                                "Class": model.classes_,
                                "Confidence": probs
                            }).set_index("Class")
                            st.bar_chart(prob_df)

        # TAB 4: IOT & EDGE DEPLOYMENT
        with tab_iot:
            if "results" not in st.session_state:
                st.info("Train a model first to generate IoT & Edge deployment artifacts and sample code.")
            else:
                res = st.session_state["results"]
                saved_name = st.session_state["model_name"]
                f_names = st.session_state["feature_names"]
                model = res["model"]
                file_slug = saved_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")

                st.subheader("1. Export Model Artifacts")
                st.info(f"**Expected Input Vector ({len(f_names)} features):** `[{', '.join(f_names)}]`")

                d_col1, d_col2 = st.columns(2)

                with d_col1:
                    with st.container(height=165, border=True):
                        st.markdown("#### 🐧 Raspberry Pi / Linux Edge")
                        st.write("Serialized Python pipeline (`joblib`) including built-in `StandardScaler` preprocessing.")
                    buffer = io.BytesIO()
                    joblib.dump(model, buffer)
                    st.download_button(
                        label=f"⬇️ Download {file_slug}.joblib",
                        data=buffer.getvalue(),
                        file_name=f"{file_slug}.joblib",
                        mime="application/octet-stream",
                        use_container_width=True
                    )

                c_code = ""
                with d_col2:
                    with st.container(height=165, border=True):
                        st.markdown("#### 📟 ESP32 / Arduino / STM32")
                        st.write("Zero-dependency C99 source code (`m2cgen`) for bare-metal microcontrollers.")
                    try:
                        exportable = res.get("exportable_model", model[-1] if hasattr(model, "steps") else model)
                        c_code = m2c.export_to_c(exportable)
                        st.download_button(
                            label="⬇️ Download iot_model.h",
                            data=c_code,
                            file_name="iot_model.h",
                            mime="text/plain",
                            use_container_width=True
                        )
                    except Exception as c_err:
                        st.warning(f"C export not supported for this algorithm/kernel: {c_err}")

                st.divider()
                st.subheader("2. Ready-to-Edit Starter Sketches & Integration Templates")
                st.caption("Copy the template for your board and edit only the sections marked `TODO: EDIT HERE`.")

                code_tab_esp, code_tab_rpi, code_tab_api = st.tabs([
                    "⚡ ESP32 / Arduino Starter Sketch (.ino)",
                    "🐍 Raspberry Pi Starter Script (.py)",
                    "🌐 REST API Server Template (FastAPI)"
                ])

                var_names = [f.lower().replace(" ", "_").replace("-", "_").replace(".", "_") for f in f_names]
                vars_unpack = ", ".join(var_names)
                dummy_floats = ", ".join(["0.0"] * len(f_names))
                classes_list = list(model.classes_) if hasattr(model, "classes_") else []
                is_multiclass = len(classes_list) > 2

                # --- TAB A: ESP32 / ARDUINO STARTER SKETCH ---
                with code_tab_esp:
                    st.markdown("**How to use:** Place `iot_model.h` inside the **exact same folder** as your `.ino` Arduino sketch.")
                    scaler = model.named_steps.get("scaler") if hasattr(model, "named_steps") else None
                    if scaler is not None and hasattr(scaler, "mean_"):
                        means_str = ", ".join([f"{m:.6f}" for m in scaler.mean_])
                        scales_str = ", ".join([f"{s:.6f}" for s in scaler.scale_])
                        scale_block = f'''    // Standardize raw sensor values (matches Python StandardScaler — keep this!)
    const double MEAN[{len(f_names)}] = {{{means_str}}};
    const double SCALE[{len(f_names)}] = {{{scales_str}}};
    for (int i = 0; i < {len(f_names)}; i++) {{
        features[i] = (features[i] - MEAN[i]) / SCALE[i];
    }}'''
                    else:
                        scale_block = "    // No feature scaling required for this model"

                    uses_void_score = ("void score(" in c_code) if c_code else is_multiclass
                    sensor_assignments = "\n    ".join(
                        [f"double {var_names[i]} = 0.0;  // Feature {i+1}: {f_names[i]}" for i in range(len(f_names))]
                    )

                    if uses_void_score and len(classes_list) >= 2:
                        class_labels_str = ", ".join([f'"{c}"' for c in classes_list])
                        esp_code = f'''#include <Arduino.h>
#include "iot_model.h"   // Generated model file (must be in the same sketch folder)

const int NUM_CLASSES = {len(classes_list)};
const char* CLASS_LABELS[NUM_CLASSES] = {{{class_labels_str}}};
const int ALERT_PIN = 2;  // Optional: Built-in LED pin

void setup() {{
    Serial.begin(115200);
    pinMode(ALERT_PIN, OUTPUT);
    delay(500);
    Serial.println("=== ESP32 Tabular Classifier Ready ===");
}}

void loop() {{
    // -------------------------------------------------------------------------
    // STEP 1 (TODO: EDIT HERE): Read your real sensors into these variables
    // -------------------------------------------------------------------------
    {sensor_assignments}

    double features[{len(f_names)}] = {{{vars_unpack}}};

{scale_block}

    // -------------------------------------------------------------------------
    // STEP 2: Run AI Inference (No edits needed here)
    // -------------------------------------------------------------------------
    double scores[NUM_CLASSES];
    score(features, scores);

    int best_idx = 0;
    for (int i = 1; i < NUM_CLASSES; i++) {{
        if (scores[i] > scores[best_idx]) best_idx = i;
    }}

    // -------------------------------------------------------------------------
    // STEP 3 (TODO: EDIT HERE): Control pins or print predicted class
    // -------------------------------------------------------------------------
    Serial.print("Predicted Class: ");
    Serial.println(CLASS_LABELS[best_idx]);

    digitalWrite(ALERT_PIN, (best_idx == 0) ? HIGH : LOW);
    delay(1000);
}}
'''
                    else:
                        esp_code = f'''#include <Arduino.h>
#include "iot_model.h"   // Generated model file (must be in the same sketch folder)

const int ALERT_PIN = 2;  // Optional: Built-in LED pin

void setup() {{
    Serial.begin(115200);
    pinMode(ALERT_PIN, OUTPUT);
    delay(500);
    Serial.println("=== ESP32 Tabular Predictor Ready ===");
}}

void loop() {{
    // -------------------------------------------------------------------------
    // STEP 1 (TODO: EDIT HERE): Read your real sensors into these variables
    // -------------------------------------------------------------------------
    {sensor_assignments}

    double features[{len(f_names)}] = {{{vars_unpack}}};

{scale_block}

    // -------------------------------------------------------------------------
    // STEP 2: Run AI Inference (No edits needed here)
    // -------------------------------------------------------------------------
    double output = score(features);

    // -------------------------------------------------------------------------
    // STEP 3 (TODO: EDIT HERE): Use the predicted value
    // -------------------------------------------------------------------------
    Serial.print("Predicted Output: ");
    Serial.println(output, 4);

    delay(1000);
}}
'''
                    st.code(esp_code, language="cpp")

                # --- TAB B: RASPBERRY PI STARTER SCRIPT ---
                with code_tab_rpi:
                    st.markdown(f"**Setup:** Run `pip install joblib numpy scikit-learn xgboost lightgbm` and place `{file_slug}.joblib` in your folder.")
                    if res.get("is_pca"):
                        rpi_code = f'''import time
import joblib
import numpy as np

# 1. Load trained PCA pipeline
MODEL_PATH = "{file_slug}.joblib"
pca_pipeline = joblib.load(MODEL_PATH)

def read_sensors():
    """
    TODO: EDIT HERE — Read your real sensor values in this exact order:
    {f_names}
    """
    {vars_unpack} = {dummy_floats}
    return np.array([[{vars_unpack}]], dtype=float)

if __name__ == "__main__":
    while True:
        features = read_sensors()
        reduced_components = pca_pipeline.transform(features)[0]
        print(f"Reduced Features ({len(res['pc_names'])} PCs): {{np.round(reduced_components, 4)}}")
        time.sleep(1.0)
'''
                    else:
                        rpi_code = f'''import time
import joblib
import numpy as np

# 1. Load trained model (includes StandardScaler automatically)
MODEL_PATH = "{file_slug}.joblib"
model = joblib.load(MODEL_PATH)

def read_sensors():
    """
    TODO: EDIT HERE — Replace 0.0 with your real sensor readings in this exact order:
    {f_names}
    """
    {vars_unpack} = {dummy_floats}
    return np.array([[{vars_unpack}]], dtype=float)

if __name__ == "__main__":
    print(f"Loaded {{MODEL_PATH}} successfully!")
    while True:
        # STEP 1: Read sensors
        features = read_sensors()

        # STEP 2: Run prediction
        prediction = model.predict(features)[0]

        # STEP 3: TODO: EDIT HERE — Add GPIO / alert logic
        if hasattr(model, "predict_proba"):
            confidence = float(np.max(model.predict_proba(features)[0])) * 100.0
            print(f"Prediction: {{prediction}} ({{confidence:.1f}}% confidence)")
        else:
            print(f"Output: {{prediction}}")

        time.sleep(1.0)
'''
                    st.code(rpi_code, language="python")

                # --- TAB C: FASTAPI EDGE GATEWAY ---
                with code_tab_api:
                    st.markdown("**Setup:** Run `pip install fastapi uvicorn joblib numpy`")
                    pydantic_fields = "\n    ".join([f"{v}: float" for v in var_names])
                    feature_extract = ", ".join([f"data.{v}" for v in var_names])
                    if res.get("is_pca"):
                        api_code = f'''import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="EdgeML PCA API")
pca_pipeline = joblib.load("{file_slug}.joblib")

class SensorPayload(BaseModel):
    {pydantic_fields}

@app.post("/transform")
def transform(data: SensorPayload):
    features = np.array([[{feature_extract}]], dtype=float)
    components = pca_pipeline.transform(features)[0].tolist()
    return {{"principal_components": components}}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
                    else:
                        api_code = f'''import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="EdgeML Tabular API")
model = joblib.load("{file_slug}.joblib")

class SensorPayload(BaseModel):
    {pydantic_fields}

@app.post("/predict")
def predict(data: SensorPayload):
    features = np.array([[{feature_extract}]], dtype=float)
    pred = model.predict(features)[0]

    response = {{"prediction": str(pred)}}
    if hasattr(model, "predict_proba"):
        response["confidence"] = round(float(np.max(model.predict_proba(features)[0])), 4)
    return response

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
'''
                    st.code(api_code, language="python")


# ==============================================================================
# MODE 2: IMAGE CLASSIFICATION (PYTORCH)
# ==============================================================================
elif modality == "🖼️ Image (PyTorch)":
    with st.sidebar:
        st.subheader("1. Upload Image Dataset (.zip)")
        st.caption("ZIP structure: `dataset.zip` → `class_1/`, `class_2/`, ...")
        img_zip = st.file_uploader("Upload Image ZIP", type=["zip"], label_visibility="collapsed")

        if img_zip is not None:
            st.subheader("2. Vision Architecture")
            arch = st.selectbox("Backbone", [
                "TinyEdgeCNN (ESP32 Direct .h)",
                "MobileNetV3-Small (Raspberry Pi / Edge)",
                "ResNet18 (High Accuracy)"
            ])
            img_size = st.select_slider("Image Resolution", options=[48, 64, 96, 128, 224], value=64)
            epochs = st.slider("Epochs", 2, 40, 10)
            batch_size = st.select_slider("Batch Size", options=[8, 16, 32, 64], value=16)
            lr = st.number_input("Learning Rate", 0.0001, 0.05, 0.001, format="%.4f")
            val_split = st.slider("Validation Split (%)", 10, 40, 20) / 100.0
            train_img_btn = st.button("🚀 Train PyTorch Vision Model", type="primary", use_container_width=True)
        else:
            train_img_btn = False

    if img_zip is None:
        st.title("🖼️ PyTorch Image Classification Studio")
        st.info("Upload a `.zip` file containing subfolders for each image class in the left sidebar.")
    else:
        try:
            root_dir, img_classes, class_counts, sample_paths = image_trainer.inspect_image_zip(img_zip.getvalue())

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Images", f"{int(class_counts.sum()):,}")
            k2.metric("Classes", f"{len(img_classes)}")
            k3.metric("Input Tensor", f"3 × {img_size} × {img_size}")

            if train_img_btn:
                prog = st.progress(0.0, text="Initializing PyTorch Vision trainer...")
                img_res = image_trainer.train_and_evaluate(
                    root_dir, arch=arch, img_size=img_size, epochs=epochs,
                    batch_size=batch_size, lr=lr, val_split=val_split,
                    progress_callback=lambda p, txt: prog.progress(p, text=txt)
                )
                prog.empty()
                st.session_state["img_results"] = img_res
                st.toast(f"Trained on {img_res['device_used']}!", icon="✅")

            t_exp, t_eval, t_test, t_dep = st.tabs([
                "📊 Dataset Preview",
                "🎯 Training & Metrics",
                "🧪 Test Image",
                "🔌 IoT & Edge Deployment"
            ])

            with t_exp:
                c1, c2 = st.columns([1, 1.4])
                with c1:
                    st.subheader("Images per Class")
                    st.bar_chart(class_counts)
                with c2:
                    st.subheader("Sample Images")
                    img_cols = st.columns(3)
                    for i, p in enumerate(sample_paths):
                        img_cols[i % 3].image(p, caption=os.path.basename(os.path.dirname(p)), use_container_width=True)

            with t_eval:
                if "img_results" not in st.session_state:
                    st.info("Click **🚀 Train PyTorch Vision Model** in the sidebar.")
                else:
                    res = st.session_state["img_results"]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Validation Accuracy", f"{res['metric_value']:.2%}")
                    m2.metric("Weighted F1 Score", f"{res['f1_weighted']:.4f}")
                    m3.metric("Compute Device", res["device_used"])

                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Training Loss & Validation Accuracy**")
                        st.line_chart(res["history_df"])
                    with c2:
                        st.markdown("**Confusion Matrix**")
                        cm_df = pd.DataFrame(
                            res["cm"],
                            index=[f"Act: {c}" for c in res["classes"]],
                            columns=[f"Pred: {c}" for c in res["classes"]]
                        )
                        st.dataframe(cm_df, use_container_width=True)

                    with st.expander("Detailed Per-Class Classification Report"):
                        rep_df = pd.DataFrame(res["report"]).transpose()
                        st.dataframe(rep_df.style.format("{:.2f}"), use_container_width=True)

            with t_test:
                if "img_results" not in st.session_state:
                    st.info("Train the model first to classify new images.")
                else:
                    res = st.session_state["img_results"]
                    test_file = st.file_uploader("Upload an image to classify", type=["jpg", "jpeg", "png", "webp"])
                    if test_file is not None:
                        pil_img = Image.open(test_file)
                        st.image(pil_img, width=260)
                        pred_cls, probs = image_trainer.predict_single_image(
                            res["model"], res["transform"], res["classes"], pil_img
                        )
                        st.success(f"### Predicted Class: **{pred_cls}** ({np.max(probs)*100:.1f}%)")
                        st.bar_chart(pd.DataFrame({"Confidence": probs}, index=res["classes"]))

            with t_dep:
                if "img_results" not in st.session_state:
                    st.info("Train the model first to generate IoT & Edge deployment artifacts and sample code.")
                else:
                    render_pytorch_deployment_tab(st.session_state["img_results"], modality_type="image")

        except Exception as img_err:
            st.error(f"Image dataset error: {img_err}")


# ==============================================================================
# MODE 3: AUDIO CLASSIFICATION (PYTORCH)
# ==============================================================================
elif modality == "🎙️ Audio (PyTorch)":
    with st.sidebar:
        st.subheader("1. Upload Audio Dataset (.zip)")
        st.caption("ZIP structure: `audio.zip` → `class_1/*.wav`, `class_2/*.wav`, ...")
        aud_zip = st.file_uploader("Upload Audio ZIP", type=["zip"], label_visibility="collapsed")

        if aud_zip is not None:
            st.subheader("2. Spectrogram & CNN Setup")
            sample_rate = st.selectbox("Sample Rate (Hz)", [8000, 16000, 22050], index=1)
            duration = st.slider("Clip Duration (sec)", 0.5, 5.0, 1.0, step=0.5, help="1.0s with 32 Mel bands fits easily in ESP32 DRAM.")
            n_mels = st.select_slider("Mel Filterbanks", options=[32, 64, 128], value=32)
            epochs = st.slider("Epochs", 3, 50, 12)
            batch_size = st.select_slider("Batch Size", options=[8, 16, 32], value=16)
            lr = st.number_input("Learning Rate", 0.0001, 0.05, 0.001, format="%.4f")
            val_split = st.slider("Validation Split (%)", 10, 40, 20) / 100.0
            train_aud_btn = st.button("🚀 Train PyTorch Audio CNN", type="primary", use_container_width=True)
        else:
            train_aud_btn = False

    if aud_zip is None:
        st.title("🎙️ PyTorch Audio Classification Studio")
        st.info("Upload a `.zip` file containing class subfolders of `.wav` / `.mp3` / `.ogg` recordings in the left sidebar.")
    else:
        try:
            samples, aud_classes, class_counts = audio_trainer.inspect_audio_zip(aud_zip.getvalue())

            k1, k2, k3 = st.columns(3)
            k1.metric("Total Audio Clips", f"{len(samples):,}")
            k2.metric("Sound Classes", f"{len(aud_classes)}")
            k3.metric("Spectrogram Bins", f"{n_mels} Mel bands @ {sample_rate} Hz")

            if train_aud_btn:
                prog = st.progress(0.0, text="Extracting Mel spectrograms & training CNN...")
                aud_res = audio_trainer.train_and_evaluate(
                    samples, aud_classes, sample_rate=sample_rate, duration=duration,
                    n_mels=n_mels, epochs=epochs, batch_size=batch_size, lr=lr,
                    val_split=val_split, progress_callback=lambda p, txt: prog.progress(p, text=txt)
                )
                prog.empty()
                st.session_state["aud_results"] = aud_res
                st.toast(f"Audio CNN trained on {aud_res['device_used']}!", icon="✅")

            t_exp, t_eval, t_test, t_dep = st.tabs([
                "📊 Dataset & Sample Audio",
                "🎯 Training & Metrics",
                "🧪 Test Audio Clip",
                "🔌 IoT & Edge Deployment"
            ])

            with t_exp:
                c1, c2 = st.columns([1, 1.4])
                with c1:
                    st.subheader("Clips per Class")
                    st.bar_chart(class_counts)
                with c2:
                    st.subheader("Listen to Sample Clips")
                    for path, lbl in samples[:4]:
                        st.caption(f"**{aud_classes[lbl]}** — `{os.path.basename(path)}`")
                        st.audio(path)

            with t_eval:
                if "aud_results" not in st.session_state:
                    st.info("Click **🚀 Train PyTorch Audio CNN** in the sidebar.")
                else:
                    res = st.session_state["aud_results"]
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Validation Accuracy", f"{res['metric_value']:.2%}")
                    m2.metric("Weighted F1 Score", f"{res['f1_weighted']:.4f}")
                    m3.metric("Compute Device", res["device_used"])

                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Training Loss & Validation Accuracy**")
                        st.line_chart(res["history_df"])
                    with c2:
                        st.markdown("**Confusion Matrix**")
                        cm_df = pd.DataFrame(
                            res["cm"],
                            index=[f"Act: {c}" for c in res["classes"]],
                            columns=[f"Pred: {c}" for c in res["classes"]]
                        )
                        st.dataframe(cm_df, use_container_width=True)

                    with st.expander("Detailed Per-Class Classification Report"):
                        rep_df = pd.DataFrame(res["report"]).transpose()
                        st.dataframe(rep_df.style.format("{:.2f}"), use_container_width=True)

            with t_test:
                if "aud_results" not in st.session_state:
                    st.info("Train the audio model first to classify new recordings.")
                else:
                    res = st.session_state["aud_results"]
                    test_aud = st.file_uploader("Upload an audio clip (.wav / .mp3 / .ogg)", type=["wav", "mp3", "ogg"])
                    if test_aud is not None:
                        raw_bytes = test_aud.getvalue()
                        st.audio(raw_bytes)
                        pred_cls, probs = audio_trainer.predict_single_audio(
                            res["model"], raw_bytes, res["sample_rate"], res["duration"], res["n_mels"], res["classes"]
                        )
                        st.success(f"### Predicted Sound Class: **{pred_cls}** ({np.max(probs)*100:.1f}%)")
                        st.bar_chart(pd.DataFrame({"Confidence": probs}, index=res["classes"]))

            with t_dep:
                if "aud_results" not in st.session_state:
                    st.info("Train the audio model first to generate IoT & Edge deployment artifacts and sample code.")
                else:
                    render_pytorch_deployment_tab(st.session_state["aud_results"], modality_type="audio")

        except Exception as aud_err:
            st.error(f"Audio dataset error: {aud_err}")