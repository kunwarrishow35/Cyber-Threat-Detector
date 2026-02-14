import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from src.preprocess import preprocess

# ---------------- Page Config ----------------
st.set_page_config(page_title="Cyber Threat Detection", layout="wide")

st.title("🛡 Cyber Threat Detection System")
st.markdown("Machine Learning Based Intrusion Detection Dashboard")

# ---------------- Load Model ----------------
model = joblib.load("models/rt_model.pkl")

uploaded_file = st.file_uploader("Upload Network Traffic CSV", type=["csv"])

if uploaded_file is not None:

    # -------- Load Data --------
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Uploaded Dataset Preview")
    st.dataframe(df.head())

    # -------- Preprocess --------
    X, y = preprocess(df)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    # Add predictions to dataframe
    df["Prediction"] = predictions
    df["Attack_Probability"] = probabilities

    st.subheader("🔍 Prediction Results Preview")
    st.dataframe(df.head())

    # -------- Summary Stats --------
    total = len(predictions)
    attacks = (predictions == 1).sum()
    normal = (predictions == 0).sum()

    attack_ratio = attacks / total
    avg_probability = probabilities.mean()
    rsi = attack_ratio * 100

    st.subheader("📊 System Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records Analyzed", total)
    col2.metric("Normal Traffic", normal)
    col3.metric("Malicious Traffic", attacks)

    st.write(f"**Average Attack Probability:** {avg_probability:.2f}")
    st.write(f"**Risk Score Index (RSI):** {rsi:.1f}/100")

    # -------- Threat Level --------
    if rsi >= 75:
        st.error("🚨 Critical Threat Level Detected")
    elif rsi >= 50:
        st.warning("⚠ High Threat Level Detected")
    elif rsi >= 20:
        st.info("Moderate Threat Activity Observed")
    else:
        st.success("Network Status: Stable")

    st.divider()

    # -------- Charts --------
    col_left, col_right = st.columns(2)

    # Pie Chart
    with col_left:
        st.subheader("Traffic Distribution")

        fig1, ax1 = plt.subplots(figsize=(4,4))
        ax1.pie(
            [normal, attacks],
            labels=["Normal", "Attack"],
            autopct="%1.1f%%",
            startangle=90
        )
        ax1.axis("equal")
        st.pyplot(fig1)

    # ROC Curve
    with col_right:
        st.subheader("ROC Curve Analysis")

        fpr, tpr, _ = roc_curve(y, probabilities)
        auc_score = roc_auc_score(y, probabilities)

        fig2, ax2 = plt.subplots(figsize=(4,4))
        ax2.plot(fpr, tpr, label=f"AUC = {auc_score:.2f}")
        ax2.plot([0,1], [0,1], linestyle="--")
        ax2.set_xlabel("False Positive Rate")
        ax2.set_ylabel("True Positive Rate")
        ax2.legend()
        st.pyplot(fig2)

    st.divider()

    # -------- Download Results --------
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Prediction Results",
        data=csv,
        file_name="prediction_results.csv",
        mime="text/csv"
    )


