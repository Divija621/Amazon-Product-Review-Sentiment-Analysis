
# ==========================================================
# WEEK 3 - AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS
# Real Dataset + Machine Learning
# ==========================================================

# 1. IMPORT LIBRARIES

import re
import html
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("=" * 55)
print("AMAZON PRODUCT REVIEW SENTIMENT ANALYSIS")
print("=" * 55)

# 2. LOAD REAL AMAZON DATASET

print("\nLoading Amazon Polarity Dataset...")

dataset = load_dataset(
    "fancyzhx/amazon_polarity",
    split="train",
    streaming=True
)

# Collect balanced samples
MAX_PER_CLASS = 15000
MAX_SCAN = 500000

samples = {
    0: [],
    1: []
}

for index, item in enumerate(dataset):

    if index >= MAX_SCAN:
        break

    label = int(item["label"])

    if label not in samples:
        continue

    if len(samples[label]) < MAX_PER_CLASS:

        title = item.get("title") or ""
        content = item.get("content") or ""

        review = str(title) + " " + str(content)

        if review.strip():
            samples[label].append(review)

    if (
        len(samples[0]) >= MAX_PER_CLASS
        and len(samples[1]) >= MAX_PER_CLASS
    ):
        break

# Check dataset availability
if min(len(samples[0]), len(samples[1])) < 1000:
    raise RuntimeError(
        "Not enough balanced reviews downloaded. "
        "Check internet connection and run again."
    )

# Create balanced DataFrame
df = pd.DataFrame({
    "review": samples[0] + samples[1],
    "sentiment": (
        ["Negative"] * len(samples[0])
        + ["Positive"] * len(samples[1])
    )
})

print("\nDataset Loaded Successfully!")
print("Total Reviews:", len(df))
print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

# 3. CLEAN REVIEW TEXT

def clean_text(text):

    text = html.unescape(str(text))
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


df["cleaned_review"] = df["review"].apply(clean_text)

# Remove empty reviews
df = df[df["cleaned_review"].str.len() > 0].copy()

df.drop_duplicates(
    subset=["cleaned_review"],
    inplace=True
)

df.reset_index(drop=True, inplace=True)

print("\nData Cleaning Completed!")
print("Clean Dataset Size:", len(df))

# 4. SEPARATE FEATURES AND LABELS

X = df["cleaned_review"]
y = df["sentiment"]

# 5. TRAIN AND TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split Completed!")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 6. TF-IDF FEATURE EXTRACTION

print("\nConverting Reviews into Numerical Features...")

tfidf = TfidfVectorizer(
    max_features=80000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.98,
    sublinear_tf=True,
    strip_accents="unicode"
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF Conversion Completed!")
print("Training Feature Shape:", X_train_tfidf.shape)
print("Testing Feature Shape:", X_test_tfidf.shape)

# 7. TRAIN MACHINE LEARNING MODEL

print("\nTraining Logistic Regression Model...")

model = LogisticRegression(
    C=4.0,
    max_iter=1000,
    solver="liblinear"
)

model.fit(X_train_tfidf, y_train)

print("Model Training Completed Successfully!")

# 8. PREDICT TEST DATA

print("\nPredicting Test Reviews...")

y_pred = model.predict(X_test_tfidf)

# 9. MODEL EVALUATION

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label="Positive",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label="Positive",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label="Positive",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 55)
print("MODEL EVALUATION RESULTS")
print("=" * 55)

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1:.4f}")
print(f"Macro F1  : {macro_f1:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["Negative", "Positive"],
        zero_division=0
    )
)

# 10. CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["Negative", "Positive"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Negative", "Positive"]
)

disp.plot(cmap="Blues", values_format="d")

plt.title("Amazon Review Sentiment Confusion Matrix")
plt.tight_layout()
plt.show()

# 11. SENTIMENT DISTRIBUTION GRAPH

df["sentiment"].value_counts().plot(
    kind="bar",
    color=["tomato", "seagreen"]
)

plt.title("Amazon Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 12. PREDICT NEW CUSTOMER REVIEWS

def predict_sentiment(review):

    cleaned = clean_text(review)

    if not cleaned:
        print("Please enter a valid review.")
        return

    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = np.max(probabilities) * 100

    print("\nReview:", review)
    print("Predicted Sentiment:", prediction)
    print(f"Confidence: {confidence:.2f}%")

    return prediction


print("\n" + "=" * 55)
print("NEW REVIEW SENTIMENT PREDICTIONS")
print("=" * 55)

predict_sentiment(
    "This product is amazing and excellent quality"
)

predict_sentiment(
    "Very bad product and waste of money"
)

predict_sentiment(
    "I am very happy with this purchase"
)

# 13. SAVE TRAINED MODEL

joblib.dump(
    {
        "model": model,
        "tfidf": tfidf
    },
    "amazon_sentiment_model.pkl"
)

print("\nModel Saved Successfully!")
print("File: amazon_sentiment_model.pkl")

# 14. FINAL PROJECT SUMMARY

print("\n" + "=" * 55)
print("PROJECT SUMMARY")
print("=" * 55)

print("Project: Amazon Product Review Sentiment Analysis")
print("Dataset: Amazon Polarity Dataset")
print("Algorithm: Logistic Regression")
print("Feature Extraction: TF-IDF")
print("Total Reviews:", len(df))
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"F1 Score: {f1:.4f}")
print("Status: COMPLETED SUCCESSFULLY!")

print("=" * 55)
