import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Merge datasets
data = pd.concat([fake, true])
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Create content column
data["content"] = data["title"] + " " + data["text"]

# Keep useful columns
data = data[["content", "label"]]

# Text Cleaning Function
def clean_text(text):

    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+', '', text)

    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z ]', '', text)

    return text

# Apply cleaning
data["content"] = data["content"].apply(clean_text)

# Convert text into numerical features

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words='english'
)

X = vectorizer.fit_transform(data["content"])

y = data["label"]

# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

print("\nTraining Labels:")
print(y_train.shape)

print("\nTesting Labels:")
print(y_test.shape)

print("\nFeature Matrix Shape:")
print(X.shape)

print("\nLabels Shape:")
print(y.shape)

print("Dataset Shape:")
print(data.shape)

print("\nSample Cleaned News:\n")
print(data.iloc[0]["content"][:500])

print("\nLabel:")
print(data.iloc[0]["label"])

# Create Random Forest Model

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

print("\nTraining Started...")

model.fit(X_train, y_train)

print("Training Completed Successfully!")

# Make Predictions

y_pred = model.predict(X_test)

# Calculate Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

# Classification Report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save Model

joblib.dump(
    model,
    "models/fake_news_model.pkl"
)

# Save Vectorizer

joblib.dump(
    vectorizer,
    "models/vectorizer.pkl"
)

print("\nModel Saved Successfully!")
print("Vectorizer Saved Successfully!")