# 📰 Fake News Detection (NLP + SVM + Streamlit)

This project is a **Fake News Detection System** built using **Natural Language Processing (NLP)** and **Machine Learning (Linear SVM)**.  
It classifies news articles as **FAKE** or **REAL** using the **TF-IDF Vectorizer** and a **LinearSVC** model.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

## 🚀 Quick Start

### Clone Repository

```bash
git clone <repo-url>
cd <repo-name>
---

## 📌 Features

✅ Load Fake and Real datasets (`Fake.csv` and `True.csv`)  
✅ Clean and preprocess text (lowercase, remove URLs, punctuation, stopwords, stemming)  
✅ Convert text into numerical format using **TF-IDF**  
✅ Train model using **Linear Support Vector Classifier (LinearSVC)**  
✅ Save trained model + vectorizer using **Joblib**  
✅ Streamlit Web App to test news input live  

---

## 📂 Project Structure

Fake-News-Detection/
│
├── Fake.csv
├── True.csv
├── fake_news_svm_model.pkl
├── tfidf_vectorizer.pkl
├── main.py
├── README.md


---

## 📊 Dataset

This project uses two datasets:

- **Fake.csv** → contains fake news articles  
- **True.csv** → contains real news articles  

Each dataset includes columns like:
- `title`
- `text`
- `subject`
- `date`

---

## ⚙️ Requirements

Install required libraries using:

```bash
pip install -r requirements.txt

pip install numpy pandas matplotlib seaborn nltk scikit-learn joblib streamlit

python train.py  #Train the model

#🧠 Model Used

TF-IDF Vectorizer

max_features = 5000

ngram_range = (1,2) (unigram + bigram)

Classifier

LinearSVC() (Support Vector Machine)

streamlit run app.py  #Run streamlit app

#🧹 Text Preprocessing Steps

✔ Convert to lowercase
✔ Remove URLs
✔ Remove punctuation, numbers, special characters
✔ Remove stopwords
✔ Apply stemming using PorterStemmer

## 🔧 Requirements

- Python 3.10+
- Streamlit
- Pandas
- NumPy
- Scikit-learn

#🚀 How to Run the Project
#✅ Step 1: Train the Model

#Run your Python file to train and save the model:

python main.py


#This will create:

fake_news_svm_model.pkl

tfidf_vectorizer.pkl

#✅ Step 2: Run Streamlit App
streamlit run main.py


#Then open the browser link shown in the terminal.

🧪 Example Prediction

Input:

Government announces new policy for students


Output:

#✅ REAL NEWS / ❌ FAKE NEWS (depending on prediction)

📌 Streamlit App Output

The app allows the user to:

Paste any news text

Click Predict

Get result as:

❌ FAKE NEWS (Red)

✅ REAL NEWS (Green)

💾 Saved Model Files

## 🌐 Deployment

Live Demo: <deployment-link>

If no deployment is available, mention:

> Deployment is currently not available.

#This project saves the trained model and vectorizer:

fake_news_svm_model.pkl

tfidf_vectorizer.pkl

These are used directly in Streamlit without retraining.

#🛠 Future Improvements

✨ Add more advanced models like:

Logistic Regression

Random Forest

LSTM / BERT

✨ Add accuracy and confusion matrix display in Streamlit
✨ Deploy online using Streamlit Cloud or HuggingFace Spaces

👨‍💻 Author

Developed by [Suraj Kumar]
Fake News Detection using NLP + SVM + Streamlit

## 🤝 Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to your fork
5. Open a Pull Request
