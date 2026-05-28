import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download("stopwords")

# preprocessing setup
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)

    words = text.split()

    words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# CACHE MODEL LOADING
@st.cache_resource
def load_resources():
    model = joblib.load("fake_news_svm_model.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")

    return model, tfidf

model, tfidf = load_resources()

# Streamlit UI
st.set_page_config(page_title="Fake News Detection")

st.title("Fake News Detection App")

news_text = st.text_area(
    "Paste News Text Here:",
    height=200
)

if st.button("Predict"):

    if news_text.strip() == "":
        st.warning("Please enter some text!")

    else:
        cleaned = clean_text(news_text)

        vectorized = tfidf.transform([cleaned])

        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.error("This News is FAKE")

        else:
            st.success("This News is REAL")