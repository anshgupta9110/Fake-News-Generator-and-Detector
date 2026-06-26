import joblib
import re

# Load trained model
model = joblib.load("models/fake_news_model.pkl")

# Load vectorizer
vectorizer = joblib.load("models/vectorizer.pkl")

# Text cleaning function
def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# Take input from user
print("Enter news article:")

news = input()

# Clean text
news = clean_text(news)

# Convert text into TF-IDF features
news_vector = vectorizer.transform([news])

# Predict
prediction = model.predict(news_vector)

# Confidence score
probabilities = model.predict_proba(news_vector)
confidence = max(probabilities[0]) * 100

# Display result
print("\n========================")

if prediction[0] == 0:
    print("Prediction: FAKE NEWS")
else:
    print("Prediction: REAL NEWS")

print(f"Confidence: {confidence:.2f}%")

print("========================")