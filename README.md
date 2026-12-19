# SentimentAI

A beginner-friendly three-class sentiment analysis web app.

## Features
- Predicts Negative, Neutral, or Positive sentiment.
- Trains TF-IDF + Logistic Regression on TweetEval.
- Reports accuracy, precision, recall, F1-score and confusion matrix.
- Streamlit interface with probability estimates.

## Setup (Windows / Python 3.12)

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train

```powershell
python train.py
```

The first run downloads TweetEval sentiment data from Hugging Face. The model is saved to `models/sentiment_model.pkl`.

## Run

```powershell
streamlit run app.py
```

## Labels
- 0 = Negative
- 1 = Neutral
- 2 = Positive

## Limitations
The model is trained on tweets and may perform poorly on long formal reviews, sarcasm, mixed-language text, or other domains. Probability values are model estimates, not calibrated confidence scores.
