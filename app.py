from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "sentiment_model.pkl"
LABELS = {0: "Negative", 1: "Neutral", 2: "Positive"}
EMOJIS = {"Negative": "🙁", "Neutral": "😐", "Positive": "😊"}

st.set_page_config(page_title="SentimentAI", page_icon="💬", layout="centered")
st.title("💬 SentimentAI")
st.write("Enter a sentence or short review to predict its sentiment.")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Trained model not found. First run `python train.py` in your terminal.")
    st.stop()

model = load_model()
text = st.text_area(
    "Your text",
    placeholder="Example: I really enjoyed this movie. The acting was fantastic!",
    height=130,
)

if st.button("Analyze sentiment", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        prediction = int(model.predict([text])[0])
        sentiment = LABELS[prediction]
        probabilities = model.predict_proba([text])[0]

        st.subheader("Prediction")
        st.metric("Detected sentiment", f"{EMOJIS[sentiment]} {sentiment}")
        st.write("Model probability estimates")
        for index, probability in enumerate(probabilities):
            st.write(f"**{LABELS[index]}: {probability:.1%}**")
            st.progress(float(probability))
        st.caption(
            "Probability estimates are not guaranteed confidence scores. "
            "Sarcasm, slang and context can lead to incorrect predictions."
        )

st.divider()
st.caption("Built with TF-IDF + Logistic Regression + Streamlit.")
