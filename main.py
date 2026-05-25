
import re
import joblib
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Download NLTK Data

try:
    stop_words = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Load Dataset

fake_data = pd.read_csv("csv/Fake.csv")
real_data = pd.read_csv("csv/True.csv")

# Add Labels
# Fake = 1
# Real = 0

fake_data["label"] = 1
real_data["label"] = 0


# Combine Dataset

df = pd.concat([fake_data, real_data], axis=0)

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Create new content column
df["content"] = df["title"] + " " + df["text"]



def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-z\s]", "", text)

    # Split words
    words = text.split()

    # Remove stopwords and apply stemming
    cleaned_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(cleaned_words)


# Apply text cleaning
df["clean_content"] = df["content"].apply(clean_text)


# Input and Output

X = df["clean_content"]
y = df["label"]


# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TF-IDF Vectorization


tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Train SVM Model

model = LinearSVC()

model.fit(X_train_tfidf, y_train)


# Model Evaluation

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")


# Save Model and Vectorizer


joblib.dump(model, "fake_news_svm_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and Vectorizer Saved Successfully")


# Explainable AI Function
# Shows Important Words for Prediction


def explain_prediction(news_text, top_n=10):

    cleaned_text = clean_text(news_text)

    vectorized_text = tfidf.transform([cleaned_text])

    prediction = model.predict(vectorized_text)[0]

    # Confidence score
    confidence_score = abs(
        model.decision_function(vectorized_text)[0]
    )

    # Feature names
    feature_names = np.array(
        tfidf.get_feature_names_out()
    )

    # Model coefficients
    coefficients = model.coef_.toarray()[0]

    # Get words present in text
    indices = vectorized_text.nonzero()[1]

    important_words = []

    for index in indices:
        important_words.append(
            (
                feature_names[index],
                coefficients[index]
            )
        )

    # Sort by importance
    important_words = sorted(
        important_words,
        key=lambda x: abs(x[1]),
        reverse=True
    )

    return (
        prediction,
        confidence_score,
        important_words[:top_n]
    )

# Streamlit Application


st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)


# App Title

st.title("📰 Fake News Detection App")

st.write(
    """
    This application predicts whether a news article is
    **FAKE** or **REAL** using NLP and Machine Learning.
    """
)


# User Input


news_text = st.text_area(
    "Paste News Article Here",
    height=250
)


# Predict Button


if st.button("Predict"):

    if news_text.strip() == "":
        st.warning("Please enter some news text.")

    else:

        prediction, confidence, top_words = explain_prediction(
            news_text
        )

        
        # Prediction Result
        

        if prediction == 1:
            st.error("This News is FAKE")
        else:
            st.success("This News is REAL")

        
        # Confidence Score
        

        st.subheader("Prediction Confidence")

        st.write(
            f"Confidence Score: **{confidence:.2f}**"
        )

        
        # Important Words Table
        

        st.subheader(
            "Important Words Influencing Prediction"
        )

        important_df = pd.DataFrame(
            top_words,
            columns=[
                "Word",
                "Importance Score"
            ]
        )

        st.dataframe(important_df)

        
        # Visualization
        

        st.subheader("Feature Importance Visualization")

        chart_data = important_df.set_index("Word")

        st.bar_chart(chart_data)


# Sidebar Information


st.sidebar.title("About Project")

st.sidebar.info(
    """
    Technologies Used:
    
    • NLP
    
    • TF-IDF Vectorizer
    
    • Linear SVM
    
    • Streamlit
    
    • Explainable AI
    
    """
)


# Footer

st.markdown("---")

st.caption(
    "Built using Python, NLP, Scikit-learn and Streamlit"
)