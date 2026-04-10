# Sentiment & Complaint Classification Using NLP

## Overview
End-to-end NLP pipeline to classify airline tweets by complaint category. Processes 14,000+ tweets through text preprocessing, TF-IDF vectorization, multi-class classification, and keyword extraction.

## Project Structure
```
sentiment-complaint-classification/
│
├── sentiment_complaint_classification.ipynb   # Main notebook
├── category_distribution.png                  # Class distribution chart
├── confusion_matrix_nlp.png
├── keyword_weights.png                        # Top keywords per category
├── model_comparison.png
└── README.md
```

## Complaint Categories
`Flight Delay` · `Customer Service` · `Baggage` · `Cancellation` · `Lost Luggage` · `Other`

## What This Project Does
- Processes and cleans 14,000+ airline tweets (lowercasing, mention removal, stopword removal, lemmatization)
- Extracts features using **TF-IDF vectorization** (unigrams + bigrams, 5,000 features)
- Trains and compares 3 classifiers: Logistic Regression, Naive Bayes, Linear SVM
- Evaluates using Accuracy, Precision, Recall, and F1-score
- Identifies and ranks top complaint-related keywords per category using model coefficients
- Documents model assumptions, performance trade-offs, and limitations

## Model Performance

| Model | Notes |
|-------|-------|
| Logistic Regression | Best interpretability, keyword extraction |
| Linear SVM | Highest accuracy |
| Naive Bayes | Fastest training |

## Technologies Used
- Python 3
- NLTK
- Scikit-learn
- TF-IDF Vectorizer
- Pandas, NumPy
- Matplotlib, Seaborn

## How to Run
1. Install dependencies:
   ```bash
   pip install scikit-learn nltk pandas matplotlib seaborn
   ```
2. Open and run the notebook:
   ```bash
   jupyter notebook sentiment_complaint_classification.ipynb
   ```

## Key Findings
- Logistic Regression provides the best balance of accuracy and interpretability
- TF-IDF bigrams significantly improve discrimination between similar categories
- Keyword analysis reveals distinct complaint signals per category (e.g. "delayed", "luggage", "cancelled")
- Sarcasm and informal language remain a limitation for all models

## Author
**Bachu Manikanta**  
Master of Data Science — RMIT University  
[LinkedIn](https://www.linkedin.com/in/manikanta-bachu)
