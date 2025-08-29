import streamlit as st
import joblib
import numpy as np

# Load model and vectorizer
model = joblib.load("svm_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# --- Page Config ---
st.set_page_config(page_title="SMS Spam Detection App", page_icon="📧", layout="centered")

# --- Title ---
st.title("📧 SMS Spam Detection App")

# Success message
st.success("✅ Model and vectorizer loaded successfully.")

# Input box
st.subheader("Enter an SMS message below and check if it's Spam or Ham.")
user_input = st.text_area("✉️ Enter SMS text here:")

# Prediction
if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        input_tfidf = tfidf.transform([user_input])
        prediction = model.predict(input_tfidf)[0]

        # For probability, use decision_function
        decision_score = model.decision_function(input_tfidf)
        prob = 1 / (1 + np.exp(-decision_score))  # Sigmoid to convert to probability
        confidence = round(float(prob[0]) * 100, 2) if prediction == 1 else round((1 - float(prob[0])) * 100, 2)

        if prediction == 1:
            st.error(f"🚨 This message is **SPAM** with {confidence}% confidence.")
        else:
            st.success(f"✅ This message is **HAM** (Not Spam) with {confidence}% confidence.")
