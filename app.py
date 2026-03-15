import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords


st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)


try:
    stop_words = set(stopwords.words("english"))
except:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))


try:
    with open("model/fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

except Exception as e:
    st.error("Error loading model files. Please check your model folder.")
    st.stop()


def clean_text(text):
    text = re.sub("[^a-zA-Z]", " ", str(text))
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)


st.title("📰 Fake News Detection App")

st.write(
    "This application uses **Machine Learning** to detect whether a news article is **Fake or Real**."
)

st.write("Enter a news article below and click **Check News**.")


news_text = st.text_area("Enter News Text:", height=200)

if st.button("Check News"):

    if news_text.strip() == "":
        st.warning("⚠️ Please enter some news text.")

    else:
        cleaned_text = clean_text(news_text)

       
        vector = vectorizer.transform([cleaned_text])

   
        prediction = model.predict(vector)

  
        if prediction[0] == 0:
            st.error(" This is **FAKE News**")
        else:
            st.success(" This is **REAL News**")


st.write("---")
st.write("Fake News Detection using Machine Learning")
