# Fake News Generator and Detector using Generative AI and NLP

## Project Overview

The Fake News Generator and Detector is a web-based application that combines Generative Artificial Intelligence (Gen AI), Natural Language Processing (NLP), and Machine Learning to generate and detect fake news articles.

The system consists of two major modules:

1. Fake News Generator
2. Fake News Detector

The Fake News Generator uses Google's Gemini 2.5 Flash model to generate realistic news articles based on a user-provided topic.

The Fake News Detector uses NLP preprocessing techniques and a Machine Learning model to classify a news article as Fake or Real and provides a confidence score for the prediction.

---

##  Problem Statement

Fake news spreads rapidly across social media and online platforms. Identifying whether a news article is genuine or misleading is becoming increasingly difficult.

This project demonstrates how Artificial Intelligence can both generate and detect news content, helping users understand misinformation and AI-generated text.

---

# Objectives

* To generate realistic news articles using Gemini 2.5 Flash.
* To preprocess textual data using NLP techniques.
* To classify news articles as Fake or Real.
* To provide prediction confidence scores.
* To build an interactive web application using Flask.
* To demonstrate the integration of Generative AI and Machine Learning in a single project.

---
## 📷 Application Preview

### News Detector

![Detector](screenshots/detector-home.png)

### Detection Result

![Result](screenshots/detector-result.png)

### News Generator

![Generator](screenshots/generator-home.png)

### Generated Article

![Generated](screenshots/generator-result.png)
# Features

## Fake News Generator

* Topic-based news generation
* Powered by Gemini 2.5 Flash
* Generates realistic newspaper-style articles
* Dynamic content generation

## Fake News Detector

* Detects Fake or Real news
* Uses NLP preprocessing
* Uses TF-IDF Vectorization
* Uses Logistic Regression
* Displays confidence score

## User Interface

* Dark Theme Design
* Simple and responsive interface
* Separate Generator and Detector modules
* Flask-based web application

---

# Dataset Information

Dataset Name:

Fake News Detection Dataset

Files Used:

* Fake.csv (23,481 fake news articles)
* True.csv (21,417 real news articles)

Total Records:

44,898 news articles

Dataset Columns:

* Title
* Text
* Subject
* Date

---

# Technologies Used

## Frontend

* HTML5
* CSS3

## Backend

* Python
* Flask

## Natural Language Processing

* Text Cleaning
* Regular Expressions
* TF-IDF Vectorization

## Machine Learning

* Logistic Regression
* Scikit-Learn

## Generative AI

* Google Gemini 2.5 Flash

---

# System Architecture
```text

User
↓
Generator Module (Gemini 2.5 Flash)
↓
Generated News Article

OR

User
↓
Detector Module
↓
Text Cleaning
↓
TF-IDF Vectorization
↓
Logistic Regression Model
↓
Prediction
↓
Fake / Real Result
↓
Confidence Score
```
---

# Project Workflow

## Fake News Generator Workflow
```text

User enters topic
↓
Gemini 2.5 Flash receives prompt
↓
News article generated
↓
Article displayed to user

## Fake News Detector Workflow

User enters article
↓
Text cleaning
↓
TF-IDF transformation
↓
Logistic Regression prediction
↓
Result displayed
```
---

# NLP Techniques Used

The following NLP preprocessing techniques were applied:

1. Lowercasing
2. URL Removal
3. Special Character Removal
4. Text Cleaning using Regular Expressions
5. TF-IDF Vectorization

These techniques help convert raw textual data into machine-readable numerical features.

---

# Machine Learning Model

Model Used:

Logistic Regression

Reason for Selection:

* Fast training
* Efficient for text classification
* High accuracy on TF-IDF features
* Easy to interpret

---

# Model Performance

![TRAINING](screenshots/training-figures.png)
![PERFORMANCE](screenshots/performance-score.png)

---

# Project Structure

Fake-News-Generator-and-Detector/
```text

├── app.py

├── train_model.py

├── test_model.py

├── requirements.txt

├── README.md

├── .env

├── dataset/

│   ├── Fake.csv

│   └── True.csv

├── models/

│   ├── fake_news_model.pkl

│   └── vectorizer.pkl

├── static/

│   └── css/

│       └── style.css

└── templates/

├── index.html

└── generator.html
```

---

# Installation Guide

1. Clone the repository

2. Create virtual environment

python -m venv venv

3. Activate virtual environment

venv\Scripts\activate

4. Install dependencies

pip install -r requirements.txt

5. Create .env file

GEMINI_API_KEY=YOUR_API_KEY

6. Run application

python app.py

7. Open browser

http://127.0.0.1:5000

---

# Learning Outcomes

Through this project, I learned:

* Natural Language Processing
* Machine Learning for Text Classification
* TF-IDF Vectorization
* Logistic Regression
* Flask Web Development
* Gemini API Integration
* Generative AI Applications
* Model Deployment Techniques

---

# Conclusion

The Fake News Generator and Detector using Generative AI and NLP demonstrates how Artificial Intelligence can be used both to create and detect news content. The project successfully integrates Gemini 2.5 Flash for content generation and Machine Learning techniques for fake news detection, providing an effective platform for studying misinformation detection and AI-generated content.
