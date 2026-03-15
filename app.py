import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords if not already installed
nltk.download('stopwords')

# =========================
# Load model and vectorizer
# =========================
model = pickle.load(open("model/fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

# =========================
# Text cleaning function
# =========================
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = re.sub("[^a-zA-Z]", " ", str(text))
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# =========================
# Streamlit UI
# =========================
st.title("📰 Fake News Detection App")

st.write("Enter a news article below to check if it is Fake or Real.")

# Text input
news_text = st.text_area("Enter News Text:")

# Predict button
if st.button("Check News"):

    if news_text.strip() == "":
        st.warning("Please enter some news text.")
    else:
        
        cleaned_text = clean_text(news_text)

     
        vector = vectorizer.transform([cleaned_text])

        # Predict
        prediction = model.predict(vector)

        # Show result
        if prediction[0] == 0:
            st.error(" This is FAKE News")
        else:
            st.success("This is REAL News")

# Footer
st.write("---")
st.write("Fake News Detection using Machine Learning")