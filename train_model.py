import numpy as np
import pandas as pd
import re
import nltk
import joblib

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

nltk.download("stopwords")

# datasets
data1 = pd.read_csv("Fake.csv")
data2 = pd.read_csv("True.csv")

# labels
data1["label"] = 1
data2["label"] = 0

# combine
df = pd.concat([data1, data2], axis=0)
df = df.sample(frac=1).reset_index(drop=True)

# combine title + text
df["content"] = df["title"] + " " + df["text"]

# preprocessing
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

# clean dataset
df["clean_content"] = df["content"].apply(clean_text)

X = df["clean_content"]
Y = df["label"]

# split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=48
)

# vectorization
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1,2))

X_train_tfidf = tfidf.fit_transform(X_train)

# train model
model = LinearSVC()
model.fit(X_train_tfidf, Y_train)

# save
joblib.dump(model, "fake_news_svm_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully.")