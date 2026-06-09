# 📰 Fake News Detector

A machine learning application that classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP).

The model is trained on over 44,000 news articles and uses **TF-IDF Vectorization** combined with a **Passive Aggressive Classifier** to identify linguistic patterns associated with misleading and legitimate news content.

The project includes a simple web interface built with Streamlit for real-time article analysis.

---

## Features

* Binary classification of news articles (Real / Fake)
* TF-IDF text vectorization
* Passive Aggressive Classification
* Interactive Streamlit interface
* Real-time predictions
* Lightweight and fast inference

---

## Screenshots

Add screenshots of the Streamlit interface here.

![real news screenshot](./screenshots/real.png)
![fake news screenshot](./screenshots/fake.png)

---

## Dataset

This project uses the **Fake and Real News Dataset** from Kaggle.

The dataset contains two collections of articles:

* Fake news articles
* Real news articles

Each article includes:
* Title
* Text
* Subject
* Date

Dataset:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

---

## Machine Learning Pipeline

1. Load and combine fake and real news datasets
2. Assign class labels
3. Merge title and article content
4. Split data into training and testing sets
5. Convert text into numerical features using TF-IDF
6. Train a Passive Aggressive Classifier
7. Evaluate model performance
8. Deploy using Streamlit

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Streamlit
* Pickle

---

## Project Structure

```text
.
├── app.py
├── train.ipynb
├── model.pkl
├── vectorizer.pkl
├── README.md
├── Fake.csv
└── True.csv
```

---

## Installation

Clone the repository.


Install dependencies:

```bash
pip install acikit-learn numpy pandas streamlit
```

Run the application:

```bash
streamlit run app.py
```

---

## Model

### Vectorizer

TF-IDF (Term Frequency – Inverse Document Frequency)

Transforms article text into numerical feature vectors while reducing the influence of commonly occurring words.

### Classifier

Passive Aggressive Classifier

An online learning algorithm that updates aggressively when misclassifications occur and remains passive when predictions are correct.

---

## Evaluation

Model performance was evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

Performance may vary depending on preprocessing choices and train-test splits.

---

## Limitations

This dataset contains articles from specific news sources, which means the model may learn source-related writing patterns in addition to indicators of misinformation.

As a result, performance on this dataset should not be interpreted as equivalent to real-world fact-checking accuracy.



