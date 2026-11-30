# Fake News Detection — Separating Fact from Fiction with Machine Learning

An NLP-based text classification project built in Python (NumPy + Matplotlib) with an interactive web application, trained TF-IDF + Logistic Regression & Multinomial Naive Bayes classifiers, evaluation charts, presentation deck, and project report.

**Project Team:** Asad-2082408031 • Charan-2082408014 • Likith-2082408027

## Project Structure

```
fake-news-detection/
├── run_app.py                                      # Launches the web app (http://127.0.0.1:8780)
├── train.py                                        # Trains TF-IDF + LR & Naive Bayes and generates charts
├── data/
│   ├── fake_news_dataset.csv                       # 130 labeled news articles (65 Real, 65 Fake)
│   └── history.json                                # Saved live predictions
├── src/
│   ├── preprocessing.py                            # Lowercase, cleaning, tokenization, stopwords, lemmatization
│   ├── vectorizer.py                               # Custom NumPy TF-IDF vectorizer (unigrams + bigrams)
│   ├── classifiers.py                              # Logistic Regression (Adam) & Multinomial Naive Bayes
│   ├── pipeline.py                                 # Stratified split, 5-fold CV, metrics, explainability
│   └── server.py                                   # ThreadingHTTPServer REST API + static UI + downloads
├── frontend/
│   ├── index.html, styles.css, app.js              # Interactive classifier & evaluation dashboard
├── models/
│   ├── model_bundle.json                           # Saved TF-IDF vocabulary & classifier weights
│   └── metrics.json                                # Held-out test accuracy, precision, recall, F1, confusion matrix
├── assets/charts/                                  # Confusion matrix, model comparison, top TF-IDF weights
├── presentation/
│   └── Fake_News_Detection.pptx                    # Updated 10-slide presentation (Likith - 2082408027)
├── report/
│   └── Fake_News_Detection_Project_Report.pdf      # Project report PDF
└── tests/
    └── test_fake_news.py                           # Unit & REST API integration tests
```

## Quick Start

### 1. Train & Evaluate Models
```bash
python3 train.py
```

### 2. Run Automated Tests
```bash
python3 -m unittest discover -s tests -v
```

### 3. Launch Web Application
```bash
python3 run_app.py --port 8780
```
Open **http://127.0.0.1:8780** in your browser.
