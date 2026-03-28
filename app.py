import streamlit as st
import pickle
import re
import nltk
import os
from nltk.corpus import stopwords

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# =========================
# Download NLTK Data
# =========================
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

stop_words = set(stopwords.words("english"))

# =========================
# Load Model Safely
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "model", "fake_news_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "model", "vectorizer.pkl")

@st.cache_resource
def load_model():
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        with open(vectorizer_path, "rb") as f:
            vectorizer = pickle.load(f)

        return model, vectorizer

    except Exception as e:
        st.error(f"❌ Model loading failed: {e}")
        return None, None

model, vectorizer = load_model()

if model is None or vectorizer is None:
    st.stop()

# =========================
# Text Cleaning Function
# =========================
def clean_text(text):
    text = re.sub("[^a-zA-Z]", " ", str(text))
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# =========================
# UI Design
# =========================
st.title("📰 Fake News Detection App")

st.markdown(
"""
This app uses **Machine Learning** to classify news as:

- ✅ **Real News**
- 🚨 **Fake News**
"""
)

# Input box
news_text = st.text_area("✍️ Enter News Content:", height=200)

# Button
if st.button("🔍 Analyze News"):
    if news_text.strip() == "":
        st.warning("⚠️ Please enter some text.")
    else:
        cleaned = clean_text(news_text)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        st.write("### Result:")

        if prediction[0] == 0:
            st.error("🚨 FAKE NEWS DETECTED")
        else:
            st.success("✅ REAL NEWS")

# Footer
st.markdown("---")
st.caption("Built using Streamlit & Machine Learning")
