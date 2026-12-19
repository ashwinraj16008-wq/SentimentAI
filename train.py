from pathlib import Path
import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
LABEL_NAMES = ["Negative", "Neutral", "Positive"]

def main():
    print("Loading TweetEval sentiment dataset...")
    dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")
    train_texts, train_labels = dataset["train"]["text"], dataset["train"]["label"]
    test_texts, test_labels = dataset["test"]["text"], dataset["test"]["label"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            max_features=100_000, min_df=2, sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        )),
    ])

    print(f"Training on {len(train_texts)} examples...")
    model.fit(train_texts, train_labels)
    predictions = model.predict(test_texts)

    print(f"\nTest accuracy: {accuracy_score(test_labels, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(
        test_labels, predictions, target_names=LABEL_NAMES, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(test_labels, predictions))

    joblib.dump(model, MODEL_PATH)
    print(f"\nSaved model to: {MODEL_PATH}")

if __name__ == "__main__":
    main()
