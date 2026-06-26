from flask import Flask, render_template, request
import joblib
import re
import google.generativeai as genai
import os

from dotenv import load_dotenv

app = Flask(__name__)

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Load model
model = joblib.load("models/fake_news_model.pkl")

# Load vectorizer
vectorizer = joblib.load("models/vectorizer.pkl")


def clean_text(text):
    text = str(text)
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/generator')
def generator():
    return render_template('generator.html')


@app.route('/generate', methods=['POST'])
def generate():

    topic = request.form['topic']

    model_ai = genai.GenerativeModel(
    "gemini-2.5-flash"
)

    prompt = f"""
You are a professional news writer.

Generate a realistic fictional news article on the following topic:

Topic: {topic}

Requirements:
1. Create an attention-grabbing headline.
2. Write in a professional newspaper style.
3. Include realistic names, locations, and dates.
4. Use formal journalistic language.
5. Keep the article between 250 and 350 words.
6. Make the story believable but completely fictional.
7. Include quotes from experts or officials.
8. Do not mention that the article is AI-generated.
9. Return only the article.

Format:

HEADLINE

Article Content...
"""

    response = model_ai.generate_content(
        prompt
    )

    generated_news = response.text

    return render_template(
        'generator.html',
        generated_news=generated_news
    )

@app.route('/predict', methods=['POST'])
def predict():

    news = request.form['news']

    cleaned_news = clean_text(news)

    news_vector = vectorizer.transform([cleaned_news])

    prediction = model.predict(news_vector)

    probability = model.predict_proba(news_vector)

    confidence = round(max(probability[0]) * 100, 2)

    if prediction[0] == 0:
        result = "FAKE NEWS"
    else:
        result = "REAL NEWS"

    return render_template(
        'index.html',
        prediction=result,
        confidence=confidence
    )


if __name__ == "__main__":
    app.run(debug=True)