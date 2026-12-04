
import re
import html
import sys
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "IMDB Dataset.csv"
MODEL_DIR = BASE_DIR / "model"

MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

RANDOM_STATE = 42
TEST_SIZE = 0.20

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. TEXT CLEANING FUNCTION
# =========================================================

def clean_text(text):
    """
    Clean movie reviews by removing HTML tags, URLs,
    special characters and unnecessary spaces.
    """

    text = html.unescape(str(text))
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Keep English alphabets and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# =========================================================
# 3. LOAD DATASET
# =========================================================

def load_dataset():

    print("\n" + "=" * 55)
    print("LOADING DATASET")
    print("=" * 55)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Please place IMDB Dataset.csv inside the dataset folder."
        )

    df = pd.read_csv(DATASET_PATH)

    print("Original dataset shape:", df.shape)

    required_columns = {"review", "sentiment"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    print("\nOriginal sentiment distribution:")
    print(df["sentiment"].value_counts(dropna=False))

    return df


# =========================================================
# 4. DATA CLEANING AND PREPROCESSING
# =========================================================

def preprocess_dataset(df):

    print("\n" + "=" * 55)
    print("DATA CLEANING AND PREPROCESSING")
    print("=" * 55)

    original_rows = len(df)

    # Remove rows with missing review or sentiment
    missing_rows = df[["review", "sentiment"]].isna().any(axis=1).sum()

    df = df.dropna(subset=["review", "sentiment"]).copy()

    print("Missing rows removed:", missing_rows)

    # Normalize sentiment labels
    df["sentiment"] = (
        df["sentiment"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    # Keep only valid sentiment labels
    valid_sentiments = ["positive", "negative"]

    invalid_rows = (~df["sentiment"].isin(valid_sentiments)).sum()

    df = df[df["sentiment"].isin(valid_sentiments)].copy()

    print("Invalid sentiment rows removed:", invalid_rows)

    # Remove duplicate original reviews
    duplicate_rows = df.duplicated(subset=["review"]).sum()

    df = df.drop_duplicates(subset=["review"]).copy()

    print("Duplicate reviews removed:", duplicate_rows)

    # Clean review text
    print("\nCleaning review text...")

    df["review"] = df["review"].astype(str)

    df["clean_review"] = df["review"].apply(clean_text)

    # Remove empty reviews after cleaning
    empty_rows = (df["clean_review"].str.len() == 0).sum()

    df = df[df["clean_review"].str.len() > 0].copy()

    print("Empty reviews removed:", empty_rows)

    if df.empty:
        raise ValueError(
            "No valid reviews remain after preprocessing."
        )

    # Check that both sentiment classes exist
    sentiment_counts = df["sentiment"].value_counts()

    if len(sentiment_counts) != 2:
        raise ValueError(
            "Dataset must contain both positive and negative reviews."
        )

    if sentiment_counts.min() < 2:
        raise ValueError(
            "Each sentiment class must contain at least 2 reviews."
        )

    print("\nOriginal rows:", original_rows)
    print("Final dataset shape:", df.shape)

    print("\nFinal sentiment distribution:")
    print(sentiment_counts)

    print("\nMissing values after cleaning:")
    print(df[["review", "sentiment", "clean_review"]].isnull().sum())

    print("\nDuplicate reviews after cleaning:")
    print(df.duplicated(subset=["review"]).sum())

    return df


# =========================================================
# 5. SPLIT DATASET
# =========================================================

def split_dataset(df):

    print("\n" + "=" * 55)
    print("SPLITTING DATASET")
    print("=" * 55)

    X = df["clean_review"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nTraining sentiment distribution:")
    print(y_train.value_counts())

    print("\nTesting sentiment distribution:")
    print(y_test.value_counts())

    return X_train, X_test, y_train, y_test


# =========================================================
# 6. TF-IDF FEATURE EXTRACTION
# =========================================================

def extract_features(X_train, X_test):

    print("\n" + "=" * 55)
    print("TF-IDF FEATURE EXTRACTION")
    print("=" * 55)

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    # Fit only on training data to prevent data leakage
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Transform test data using the fitted vectorizer
    X_test_tfidf = vectorizer.transform(X_test)

    print("Training feature matrix:", X_train_tfidf.shape)
    print("Testing feature matrix:", X_test_tfidf.shape)
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    return vectorizer, X_train_tfidf, X_test_tfidf


# =========================================================
# 7. TRAIN LOGISTIC REGRESSION MODEL
# =========================================================

def train_model(X_train_tfidf, y_train):

    print("\n" + "=" * 55)
    print("MODEL TRAINING")
    print("=" * 55)

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    model.fit(X_train_tfidf, y_train)

    print("Logistic Regression training completed.")

    return model


# =========================================================
# 8. MODEL EVALUATION
# =========================================================

def evaluate_model(model, X_test_tfidf, y_test):

    print("\n" + "=" * 55)
    print("MODEL EVALUATION")
    print("=" * 55)

    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=["negative", "positive"],
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["negative", "positive"]
    )

    print("Confusion Matrix:")
    print("                 Predicted")
    print("              Negative  Positive")
    print(f"Actual Negative   {cm[0][0]:6d}   {cm[0][1]:6d}")
    print(f"Actual Positive   {cm[1][0]:6d}   {cm[1][1]:6d}")

    print("\nModel classes:", model.classes_)

    return accuracy


# =========================================================
# 9. SAVE TRAINED MODEL AND VECTORIZER
# =========================================================

def save_artifacts(model, vectorizer):

    print("\n" + "=" * 55)
    print("SAVING MODEL FILES")
    print("=" * 55)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print("Model saved successfully:")
    print(MODEL_PATH)

    print("\nTF-IDF vectorizer saved successfully:")
    print(VECTORIZER_PATH)


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

def main():

    print("\n" + "=" * 55)
    print("MOVIE REVIEW SENTIMENT ANALYSIS")
    print("=" * 55)

    try:

        # Load dataset
        df = load_dataset()

        # Clean and preprocess dataset
        df = preprocess_dataset(df)

        # Split dataset
        X_train, X_test, y_train, y_test = split_dataset(df)

        # TF-IDF feature extraction
        vectorizer, X_train_tfidf, X_test_tfidf = extract_features(
            X_train,
            X_test
        )

        # Train model
        model = train_model(X_train_tfidf, y_train)

        # Evaluate model
        accuracy = evaluate_model(
            model,
            X_test_tfidf,
            y_test
        )

        # Save model and vectorizer
        save_artifacts(model, vectorizer)

        print("\n" + "=" * 55)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 55)

        print(f"Final Test Accuracy: {accuracy * 100:.2f}%")
        print("Model file:", MODEL_PATH)
        print("Vectorizer file:", VECTORIZER_PATH)

    except Exception as error:

        print("\nERROR:", error)

        sys.exit(1)


if __name__ == "__main__":
    main()
