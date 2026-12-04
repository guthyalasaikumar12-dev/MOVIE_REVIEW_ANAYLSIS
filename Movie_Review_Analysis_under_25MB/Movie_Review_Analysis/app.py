
import html
import re
import textwrap
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ============================================================
# 1. APP CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "IMDB Dataset.csv"
MODEL_PATH = BASE_DIR / "model" / "sentiment_model.pkl"
VECTORIZER_PATH = BASE_DIR / "model" / "tfidf_vectorizer.pkl"

MAX_REVIEW_CHARS = 10000
MIN_REVIEW_WORDS = 5

st.set_page_config(
    page_title="ReelSense | Movie Review Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. DESIGN SYSTEM — WARM IVORY, FOREST & COPPER
# ============================================================

st.markdown(
    textwrap.dedent("""
    <style>
    :root {
        --paper: #F5F0E7;
        --surface: #FFFCF6;
        --sidebar: #EAE1D2;
        --ink: #172A22;
        --body: #303B34;
        --muted: #555D56;
        --copper: #98452D;
        --copper-hover: #77351F;
        --gold: #D8B16D;
        --line: #D5C8B6;
        --positive: #21613F;
        --positive-bg: #E6EFE5;
        --negative: #9A342D;
        --negative-bg: #F5E5DF;
    }

    /* Main application canvas */
    .stApp {
        background: var(--paper) !important;
        color: var(--ink) !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stToolbar"] {
        right: 1rem;
    }

    #MainMenu,
    footer {
        visibility: hidden;
    }

    .block-container {
        max-width: 1380px;
        padding: 1.5rem clamp(0.8rem, 3vw, 2.4rem) 3rem;
    }

    /* Typography: readable contrast */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"] strong {
        color: var(--ink) !important;
    }

    p, li, label,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        color: var(--body);
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    small {
        color: var(--muted) !important;
    }

    /* Header */
    .rs-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 15px;
        border-bottom: 1px solid var(--line);
        padding: 5px 0 21px;
        margin-bottom: 26px;
    }

    .rs-brand {
        color: var(--ink) !important;
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(25px, 3vw, 34px);
        font-weight: 700;
        letter-spacing: -1px;
        line-height: 1.2;
    }

    .rs-brand span {
        color: var(--copper) !important;
    }

    .rs-brand-sub {
        color: var(--muted) !important;
        font-size: 10px;
        letter-spacing: 2px;
        margin-top: 7px;
        text-transform: uppercase;
    }

    .rs-badge {
        color: var(--ink) !important;
        background: var(--surface);
        border: 1px solid #C8A875;
        border-radius: 30px;
        padding: 9px 13px;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    /* Hero */
    .rs-hero {
        background: #172A22;
        border-bottom: 5px solid var(--copper);
        border-radius: 5px;
        padding: clamp(25px, 5vw, 58px);
        margin-bottom: 29px;
    }

    .rs-kicker {
        color: #F1C87D !important;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 17px;
    }

    .rs-hero h1 {
        color: #FFF9F0 !important;
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(36px, 5vw, 65px);
        font-weight: 500;
        line-height: 1.12;
        margin: 0;
    }

    .rs-hero h1 em {
        color: #F1C87D !important;
        font-weight: 400;
    }

    .rs-hero p {
        color: #F1EEE6 !important;
        font-size: 14px;
        line-height: 1.9;
        max-width: 760px;
        margin-top: 19px;
    }

    .rs-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 22px;
    }

    .rs-chip {
        color: #FFF9F0 !important;
        border: 1px solid #748078;
        border-radius: 3px;
        padding: 7px 10px;
        font-size: 10px;
    }

    /* Section hierarchy */
    .rs-eyebrow {
        color: var(--copper) !important;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        margin: 20px 0 10px;
    }

    .rs-heading {
        color: var(--ink) !important;
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(27px, 3.6vw, 39px);
        line-height: 1.22;
        margin: 0 0 10px;
    }

    .rs-copy {
        color: var(--muted) !important;
        font-size: 13px;
        line-height: 1.85;
        margin-bottom: 20px;
    }

    .rs-card {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 5px;
        padding: 20px;
        margin: 8px 0;
    }

    .rs-card h3 {
        color: var(--ink) !important;
        font-family: Georgia, "Times New Roman", serif;
        margin: 0 0 10px;
    }

    .rs-card p {
        color: var(--body) !important;
        font-size: 13px;
        line-height: 1.85;
        margin-bottom: 0;
    }

    /* Verdict */
    .rs-result {
        background: var(--surface);
        border: 1px solid var(--line);
        border-left: 6px solid var(--positive);
        border-radius: 5px;
        padding: clamp(19px, 3vw, 28px);
        margin: 15px 0;
    }

    .rs-result.negative {
        border-left-color: var(--negative);
    }

    .rs-result-label {
        color: var(--muted) !important;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .rs-result-title {
        color: var(--positive) !important;
        font-family: Georgia, "Times New Roman", serif;
        font-size: clamp(29px, 4vw, 42px);
        margin: 8px 0;
    }

    .rs-result.negative .rs-result-title {
        color: var(--negative) !important;
    }

    .rs-result p {
        color: var(--body) !important;
        font-size: 13px;
        line-height: 1.8;
    }

    .rs-keyword {
        display: inline-block;
        color: #174B31 !important;
        background: var(--positive-bg);
        border: 1px solid #BED5C0;
        border-radius: 3px;
        padding: 7px 10px;
        margin: 4px;
        font-size: 11px;
        font-weight: 600;
    }

    .rs-keyword.negative {
        color: #812D27 !important;
        background: var(--negative-bg);
        border-color: #E4C1B6;
    }

    /* Input fields */
    .stTextArea textarea,
    .stTextInput input {
        color: var(--ink) !important;
        background: var(--surface) !important;
        border: 1px solid #BBAA95 !important;
        border-radius: 4px !important;
        caret-color: var(--copper) !important;
    }

    .stTextArea textarea {
        line-height: 1.8 !important;
        padding: 14px !important;
    }

    .stTextArea textarea::placeholder,
    .stTextInput input::placeholder {
        color: #656A63 !important;
        opacity: 1 !important;
    }

    [data-testid="stSelectbox"] label,
    [data-testid="stTextArea"] label,
    [data-testid="stTextInput"] label,
    [data-testid="stRadio"] > label {
        color: var(--ink) !important;
        font-weight: 600;
    }

    /* Buttons: high contrast */
    .stButton > button {
        color: #FFFFFF !important;
        background: var(--copper) !important;
        border: 1px solid var(--copper) !important;
        border-radius: 4px !important;
        min-height: 43px;
        font-weight: 700 !important;
        transition: background 0.15s ease;
    }

    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color: #FFFFFF !important;
    }

    .stButton > button:hover {
        color: #FFFFFF !important;
        background: var(--copper-hover) !important;
        border-color: var(--copper-hover) !important;
    }

    .stDownloadButton > button {
        color: #FFFFFF !important;
        background: var(--ink) !important;
        border: 1px solid var(--ink) !important;
        border-radius: 4px !important;
        min-height: 42px;
    }

    .stDownloadButton > button p,
    .stDownloadButton > button span {
        color: #FFFFFF !important;
    }

    /* Metrics */
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 5px;
        padding: 15px;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: var(--muted) !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: var(--ink) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--sidebar) !important;
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: var(--ink);
    }

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #4D574F !important;
    }

    /* Tables and expanders */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 4px;
        overflow: hidden;
    }

    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 4px;
    }

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--ink) !important;
    }

    /* Footer */
    .rs-footer {
        border-top: 1px solid var(--line);
        margin-top: 36px;
        padding-top: 19px;
        color: var(--muted) !important;
        font-size: 11px;
        line-height: 1.9;
    }

    .rs-footer strong {
        color: var(--copper) !important;
    }

    /* Mobile layout */
    @media (max-width: 768px) {
        .block-container {
            padding: 1rem 0.8rem 2rem;
        }

        .rs-hero {
            padding: 23px 18px;
        }

        .rs-hero h1 {
            font-size: 37px;
        }

        .rs-brand {
            font-size: 27px;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        * {
            transition: none !important;
            scroll-behavior: auto !important;
        }
    }
    </style>
    """),
    unsafe_allow_html=True,
)


# ============================================================
# 3. HTML AND SECTION HELPERS
# ============================================================

def html_block(markup):
    st.markdown(
        textwrap.dedent(markup).strip(),
        unsafe_allow_html=True,
    )


def section_heading(kicker, heading, description):
    html_block(f"""
    <div class="rs-eyebrow">{html.escape(kicker)}</div>
    <h2 class="rs-heading">{html.escape(heading)}</h2>
    <div class="rs-copy">{html.escape(description)}</div>
    """)


# ============================================================
# 4. TEXT PREPROCESSING
# Keep consistent with the training notebook.
# ============================================================

def clean_text(value):
    text = html.unescape(str(value))
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ============================================================
# 5. CACHED MODEL LOADER
# ============================================================

@st.cache_resource(show_spinner="Loading the trained model...")
def load_model_artifacts(model_file, vectorizer_file):
    model = joblib.load(model_file)
    vectorizer = joblib.load(vectorizer_file)

    if not hasattr(model, "predict"):
        raise ValueError("The saved classifier has no predict() method.")

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The classifier must support predict_proba(). "
            "Use the trained Logistic Regression model."
        )

    if not hasattr(model, "classes_"):
        raise ValueError("The saved model has no class labels.")

    classes = [
        str(label).strip().lower() for label in model.classes_
    ]

    if set(classes) != {"positive", "negative"}:
        raise ValueError(
            "Expected positive and negative model classes. "
            f"Found: {classes}"
        )

    if not hasattr(vectorizer, "transform"):
        raise ValueError("The saved vectorizer has no transform() method.")

    if not hasattr(vectorizer, "get_feature_names_out"):
        raise ValueError("The vectorizer vocabulary cannot be inspected.")

    if hasattr(model, "n_features_in_"):
        model_features = int(model.n_features_in_)
        vectorizer_features = len(vectorizer.get_feature_names_out())

        if model_features != vectorizer_features:
            raise ValueError(
                "Model and vectorizer feature counts do not match. "
                "Retrain and save both artifacts together."
            )

    return model, vectorizer


# ============================================================
# 6. CACHED DATASET LOADER
# ============================================================

@st.cache_data(show_spinner="Reading the IMDB dataset...")
def load_dataset(file_path, modified_time):
    raw_df = pd.read_csv(file_path)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(raw_df.columns):
        raise ValueError(
            "The CSV must contain 'review' and 'sentiment' columns."
        )

    raw_rows = len(raw_df)
    missing_cells = int(
        raw_df[["review", "sentiment"]].isna().sum().sum()
    )

    df = raw_df[["review", "sentiment"]].copy()
    df["sentiment"] = (
        df["sentiment"].astype("string").str.strip().str.lower()
    )

    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["review"] = df["review"].astype(str)

    df = df[
        df["sentiment"].isin(["positive", "negative"])
    ].copy()

    duplicate_reviews = int(df["review"].duplicated().sum())

    # Preserve duplicate rows for faithful dataset reporting.
    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.len() > 0].copy()
    df["word_count"] = df["clean_review"].str.split().str.len()

    stats = {
        "raw_rows": raw_rows,
        "missing_cells": missing_cells,
        "duplicate_reviews": duplicate_reviews,
    }

    return df, stats


# ============================================================
# 7. MODEL KEYWORD CONTRIBUTIONS
# Binary Logistic Regression only.
# ============================================================

def get_keyword_contributions(model, vectorizer, vector, prediction):
    if not hasattr(model, "coef_") or len(model.classes_) != 2:
        return []

    try:
        features = vectorizer.get_feature_names_out()
        classes = [
            str(label).strip().lower() for label in model.classes_
        ]

        # Binary sklearn Logistic Regression coefficients point
        # toward classes_[1]. Reverse direction for classes_[0].
        direction = 1.0 if prediction == classes[1] else -1.0

        row = vector.tocsr()
        contributions = []

        for index, value in zip(row.indices, row.data):
            if index >= len(features):
                continue

            score = float(model.coef_[0][index] * value * direction)

            if score > 0:
                contributions.append((str(features[index]), score))

        contributions.sort(key=lambda item: item[1], reverse=True)
        return contributions[:8]

    except Exception:
        return []


# ============================================================
# 8. SAMPLE REVIEWS
# ============================================================

SAMPLES = {
    "Positive — excellent performances": (
        "The performances were outstanding and the story was "
        "beautifully written. I enjoyed this entertaining movie "
        "from beginning to end."
    ),
    "Negative — disappointing story": (
        "The story was boring and the acting was terrible. "
        "The pacing was painfully slow and the ending was disappointing."
    ),
    "Mixed — good visuals, weak story": (
        "The visuals were beautiful and the actors did a good job, "
        "but the story was slow and the ending was disappointing."
    ),
    "Positive — suspense and direction": (
        "A gripping thriller with brilliant direction, memorable "
        "performances and an engaging story. The suspense kept me "
        "interested throughout the film."
    ),
    "Negative — weak comedy": (
        "The jokes were unfunny and the characters were dull. "
        "The movie felt repetitive and I struggled to finish it."
    ),
}


# ============================================================
# 9. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "review_input" not in st.session_state:
    st.session_state.review_input = ""


# ============================================================
# 10. TOP HEADER
# ============================================================

html_block("""
<div class="rs-topbar">
    <div>
        <div class="rs-brand">REEL<span>SENSE</span></div>
        <div class="rs-brand-sub">
            The Movie Review Intelligence Studio
        </div>
    </div>
    <div class="rs-badge">● IMDB SENTIMENT ANALYSIS</div>
</div>
""")


# ============================================================
# 11. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    html_block("""
    <div class="rs-brand">🎬 ReelSense</div>
    <div class="rs-brand-sub">A closer look at audience opinion</div>
    """)

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Analyse a Review",
            "Dataset Explorer",
            "Model & Method",
            "Analysis History",
        ],
        key="main_navigation",
    )

    st.divider()
    st.markdown("### Project Snapshot")
    st.write("**Dataset:** IMDB Dataset.csv")
    st.write("**Input:** Review text")
    st.write("**Output:** Positive / Negative")
    st.write("**Features:** TF-IDF")
    st.write("**Classifier:** Logistic Regression")

    st.divider()

    st.caption(
        "Predictions are estimates from your locally trained model."
    )


# ============================================================
# 12. LOAD MODEL AND DATASET
# ============================================================

model = None
vectorizer = None
model_error = None

if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
    model_error = (
        "Model files are missing. Expected model/sentiment_model.pkl "
        "and model/tfidf_vectorizer.pkl."
    )
else:
    try:
        model, vectorizer = load_model_artifacts(
            str(MODEL_PATH),
            str(VECTORIZER_PATH),
        )
    except Exception as exc:
        model_error = str(exc)

df = None
dataset_stats = None
dataset_error = None

if not DATASET_PATH.is_file():
    dataset_error = (
        "Dataset not found. Place IMDB Dataset.csv in the dataset folder."
    )
else:
    try:
        df, dataset_stats = load_dataset(
            str(DATASET_PATH),
            DATASET_PATH.stat().st_mtime,
        )
    except Exception as exc:
        dataset_error = str(exc)


# ============================================================
# 13. HOME
# ============================================================

if page == "Home":

    html_block("""
    <section class="rs-hero">
        <div class="rs-kicker">The audience has a voice</div>
        <h1>Every review<br>tells a <em>story.</em></h1>
        <p>
            Explore audience opinion with a trained sentiment classifier.
            Examine the IMDB dataset, analyse movie reviews, compare class
            probabilities, and inspect terms influencing the model's verdict.
        </p>
        <div class="rs-chips">
            <span class="rs-chip">IMDB Reviews</span>
            <span class="rs-chip">Text Cleaning</span>
            <span class="rs-chip">TF-IDF Features</span>
            <span class="rs-chip">Logistic Regression</span>
        </div>
    </section>
    """)

    section_heading(
        "The screening room / Overview",
        "Your review intelligence dashboard.",
        "Use the sidebar to explore the data, classify a review, "
        "understand the pipeline, or download your analysis history.",
    )

    if model_error:
        st.error(f"Model unavailable: {model_error}")
        st.caption("Train the model and save both artifacts first.")

    if dataset_error:
        st.warning(dataset_error)

    if df is not None:
        total = len(df)
        positives = int((df["sentiment"] == "positive").sum())
        negatives = int((df["sentiment"] == "negative").sum())
        avg_words = float(df["word_count"].mean()) if total else 0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Usable Reviews", f"{total:,}")
        c2.metric("Positive", f"{positives:,}")
        c3.metric("Negative", f"{negatives:,}")
        c4.metric("Average Words", f"{avg_words:.1f}")

        st.markdown("### Dataset sentiment balance")

        balance = pd.DataFrame(
            {"Reviews": [positives, negatives]},
            index=["Positive", "Negative"],
        )
        st.bar_chart(balance, color="#98452D")

    st.markdown("### Explore the studio")

    c1, c2 = st.columns(2)

    with c1:
        html_block("""
        <div class="rs-card">
            <h3>01 / Review Desk</h3>
            <p>
                Enter a review, inspect the predicted sentiment, compare
                class probabilities, and examine influential terms.
            </p>
        </div>
        """)

    with c2:
        html_block("""
        <div class="rs-card">
            <h3>02 / Dataset Laboratory</h3>
            <p>
                Review dataset statistics, label balance, review lengths,
                sample records, and downloadable filtered data.
            </p>
        </div>
        """)

    st.markdown("### How a review is analysed")

    steps = [
        ("01", "Input", "Enter a movie review or choose an example."),
        ("02", "Clean", "Remove HTML, URLs and unwanted characters."),
        ("03", "Transform", "Convert text into TF-IDF numerical features."),
        ("04", "Predict", "Use the trained Logistic Regression model."),
        ("05", "Inspect", "Read the class probabilities and model terms."),
    ]

    for number, title, description in steps:
        with st.container(border=True):
            st.markdown(f"**{number} — {title}**")
            st.write(description)


# ============================================================
# 14. REVIEW ANALYSIS
# ============================================================

elif page == "Analyse a Review":

    section_heading(
        "Scene 01 / Review desk",
        "Put a review in the spotlight.",
        "Enter an actual movie review. Very short prompts may not contain "
        "enough information for meaningful sentiment classification.",
    )

    if model_error:
        st.error(f"Cannot analyse reviews: {model_error}")
        st.info(
            "Ensure the model and vectorizer files exist and were saved "
            "together by your training script."
        )

    else:
        sample_choice = st.selectbox(
            "Try a sample review",
            ["Choose an example..."] + list(SAMPLES.keys()),
        )

        if st.button("Load Sample Review"):
            if sample_choice in SAMPLES:
                st.session_state.review_input = SAMPLES[sample_choice]
                st.rerun()

        review = st.text_area(
            "Movie review text",
            key="review_input",
            height=210,
            max_chars=MAX_REVIEW_CHARS,
            placeholder=(
                "Example: The acting was excellent, the story was engaging, "
                "and I thoroughly enjoyed the film..."
            ),
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Words", len(review.split()))
        c2.metric("Characters", len(review))
        c3.metric("Maximum characters", f"{MAX_REVIEW_CHARS:,}")

        analyse_clicked = st.button(
            "ANALYSE REVIEW  →",
            type="primary",
            use_container_width=True,
        )

        if analyse_clicked:
            word_count = len(review.split())
            cleaned = clean_text(review)

            if not review.strip():
                st.warning("Enter a review before analysing.")

            elif word_count < MIN_REVIEW_WORDS:
                st.warning(
                    f"Please enter at least {MIN_REVIEW_WORDS} words. "
                    "Short questions such as 'What is ML?' are not useful "
                    "movie-review examples."
                )

            elif not cleaned:
                st.warning(
                    "No usable English text found. Enter a review containing "
                    "English words."
                )

            else:
                try:
                    with st.spinner("Analysing your review..."):
                        review_vector = vectorizer.transform([cleaned])

                        if review_vector.nnz == 0:
                            st.warning(
                                "No words matched the model's vocabulary. "
                                "Try a more descriptive movie review."
                            )
                        else:
                            prediction = str(
                                model.predict(review_vector)[0]
                            ).strip().lower()

                            probabilities = model.predict_proba(
                                review_vector
                            )[0]

                            classes = [
                                str(label).strip().lower()
                                for label in model.classes_
                            ]

                            positive_probability = float(
                                probabilities[classes.index("positive")] * 100
                            )
                            negative_probability = float(
                                probabilities[classes.index("negative")] * 100
                            )

                            confidence = max(
                                positive_probability,
                                negative_probability,
                            )

                            record = {
                                "Date": datetime.now().strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                ),
                                "Review": review.strip(),
                                "Predicted Sentiment": prediction.title(),
                                "Confidence (%)": round(confidence, 2),
                                "Positive Probability (%)": round(
                                    positive_probability, 2
                                ),
                                "Negative Probability (%)": round(
                                    negative_probability, 2
                                ),
                                "Word Count": word_count,
                            }

                            st.session_state.last_result = {
                                "record": record,
                                "prediction": prediction,
                                "confidence": confidence,
                                "positive_probability": positive_probability,
                                "negative_probability": negative_probability,
                                "cleaned_review": cleaned,
                                "review_vector": review_vector,
                            }

                            st.session_state.history.append(record)

                except Exception as exc:
                    st.error(
                        "Prediction failed. Check the model, vectorizer, "
                        "and preprocessing compatibility."
                    )
                    st.exception(exc)

        result = st.session_state.last_result

        if result is not None:
            prediction = result["prediction"]

            st.divider()
            st.markdown("### The verdict")

            if prediction == "positive":
                html_block("""
                <div class="rs-result">
                    <div class="rs-result-label">Sentiment detected</div>
                    <div class="rs-result-title">Positive Review</div>
                    <p>
                        The trained model classified this review as positive.
                        This is a prediction, not a guarantee.
                    </p>
                </div>
                """)
            else:
                html_block("""
                <div class="rs-result negative">
                    <div class="rs-result-label">Sentiment detected</div>
                    <div class="rs-result-title">Negative Review</div>
                    <p>
                        The trained model classified this review as negative.
                        This is a prediction, not a guarantee.
                    </p>
                </div>
                """)

            c1, c2, c3 = st.columns(3)
            c1.metric("Confidence estimate", f"{result['confidence']:.2f}%")
            c2.metric(
                "Positive probability",
                f"{result['positive_probability']:.2f}%",
            )
            c3.metric(
                "Negative probability",
                f"{result['negative_probability']:.2f}%",
            )

            st.markdown("#### Class probability comparison")

            st.write("Positive")
            st.progress(int(round(result["positive_probability"])))

            st.write("Negative")
            st.progress(int(round(result["negative_probability"])))

            st.caption(
                "Probabilities are model estimates. They may be poorly "
                "calibrated and do not guarantee correctness."
            )

            st.markdown("### Terms influencing the prediction")

            contributions = get_keyword_contributions(
                model,
                vectorizer,
                result["review_vector"],
                prediction,
            )

            if contributions:
                keyword_html = ""

                for term, _score in contributions:
                    safe_term = html.escape(term)
                    keyword_class = (
                        "" if prediction == "positive" else "negative"
                    )
                    keyword_html += (
                        f'<span class="rs-keyword {keyword_class}">'
                        f'{safe_term}</span>'
                    )

                html_block(keyword_html)

                st.caption(
                    "Terms shown have positive contributions toward the "
                    "predicted class in this Logistic Regression model. "
                    "They are useful signals, not a complete explanation."
                )
            else:
                st.info(
                    "Term contributions are not available for this model."
                )

            with st.expander("Inspect preprocessed text"):
                st.write(result["cleaned_review"])


# ============================================================
# 15. DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    section_heading(
        "Scene 02 / Dataset laboratory",
        "Know the data behind the verdict.",
        "The following statistics are calculated from the CSV on disk. "
        "Duplicate records are reported rather than silently removed.",
    )

    if dataset_error:
        st.error(dataset_error)

    elif df is not None:
        total = len(df)
        positives = int((df["sentiment"] == "positive").sum())
        negatives = int((df["sentiment"] == "negative").sum())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw CSV rows", f"{dataset_stats['raw_rows']:,}")
        c2.metric("Usable reviews", f"{total:,}")
        c3.metric(
            "Duplicate review texts",
            f"{dataset_stats['duplicate_reviews']:,}",
        )
        c4.metric(
            "Missing required cells",
            f"{dataset_stats['missing_cells']:,}",
        )

        st.markdown("### Sentiment distribution")

        sentiment_counts = pd.DataFrame(
            {"Reviews": [positives, negatives]},
            index=["Positive", "Negative"],
        )
        st.bar_chart(sentiment_counts, color="#98452D")

        c1, c2 = st.columns(2)
        c1.metric("Positive share", f"{positives / max(total, 1) * 100:.2f}%")
        c2.metric("Negative share", f"{negatives / max(total, 1) * 100:.2f}%")

        st.markdown("### Review length distribution")

        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.hist(df["word_count"].clip(upper=500), bins=30)
        ax.set_xlabel("Words per review (values capped at 500)")
        ax.set_ylabel("Number of reviews")
        ax.set_title("Review Length Distribution")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.markdown("### Search and filter reviews")

        sentiment_filter = st.selectbox(
            "Sentiment",
            ["All", "positive", "negative"],
        )

        search_term = st.text_input(
            "Search review text",
            placeholder="Search for a word or phrase...",
        )

        filtered = df.copy()

        if sentiment_filter != "All":
            filtered = filtered[
                filtered["sentiment"] == sentiment_filter
            ]

        if search_term.strip():
            filtered = filtered[
                filtered["review"].str.contains(
                    re.escape(search_term.strip()),
                    case=False,
                    na=False,
                    regex=True,
                )
            ]

        st.caption(f"{len(filtered):,} matching records")

        st.dataframe(
            filtered[["review", "sentiment", "word_count"]].head(100),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Filtered CSV",
            data=filtered[
                ["review", "sentiment", "clean_review", "word_count"]
            ].to_csv(index=False).encode("utf-8-sig"),
            file_name="imdb_reviews_cleaned.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("Sample positive and negative records"):
            left, right = st.columns(2)

            positive_rows = df[df["sentiment"] == "positive"]
            negative_rows = df[df["sentiment"] == "negative"]

            with left:
                st.markdown("**Positive example**")
                if not positive_rows.empty:
                    st.write(positive_rows.iloc[0]["review"][:1500])

            with right:
                st.markdown("**Negative example**")
                if not negative_rows.empty:
                    st.write(negative_rows.iloc[0]["review"][:1500])


# ============================================================
# 16. MODEL & METHOD
# ============================================================

elif page == "Model & Method":

    section_heading(
        "Scene 03 / Under the hood",
        "How ReelSense reaches a verdict.",
        "This section explains the methods used by the application.",
    )

    st.markdown("### Classification pipeline")

    pipeline_steps = [
        ("01", "Review input", "The user provides movie-review text."),
        ("02", "Text cleaning", "HTML, URLs, punctuation and excess whitespace are removed."),
        ("03", "TF-IDF", "Text is transformed into numerical word and phrase features."),
        ("04", "Logistic Regression", "The trained classifier predicts sentiment."),
        ("05", "Results", "The app displays the predicted class and probability estimates."),
    ]

    for number, title, description in pipeline_steps:
        with st.container(border=True):
            st.markdown(f"**{number} — {title}**")
            st.write(description)

    st.markdown("### Project glossary")

    glossary = {
        "NLP": (
            "Natural Language Processing is the field of working with "
            "human language using computational methods."
        ),
        "Sentiment analysis": (
            "Classifying text by opinion polarity, such as positive or negative."
        ),
        "TF-IDF": (
            "A text representation that weights terms using their frequency "
            "in a document and their rarity across the document collection."
        ),
        "N-grams": (
            "Sequences of terms. Unigrams are single terms; bigrams are "
            "two-term sequences."
        ),
        "Logistic Regression": (
            "A supervised classification algorithm that estimates class "
            "probabilities from numerical input features."
        ),
        "Train/test split": (
            "Separating training examples from held-out examples used to "
            "evaluate the trained model."
        ),
        "Accuracy": (
            "The proportion of test examples classified correctly."
        ),
        "Precision and recall": (
            "Precision measures the reliability of positive predictions; "
            "recall measures how many actual positive cases are detected."
        ),
        "F1-score": (
            "The harmonic mean of precision and recall."
        ),
        "Confusion matrix": (
            "A table comparing actual classes with predicted classes."
        ),
    }

    for term, explanation in glossary.items():
        with st.expander(term):
            st.write(explanation)

    st.markdown("### Saved artifact status")

    c1, c2 = st.columns(2)

    with c1:
        if MODEL_PATH.is_file():
            st.success("Sentiment model file found.")
        else:
            st.error("Sentiment model file missing.")

    with c2:
        if VECTORIZER_PATH.is_file():
            st.success("TF-IDF vectorizer file found.")
        else:
            st.error("TF-IDF vectorizer file missing.")

    if model is not None and vectorizer is not None:
        st.markdown("### Loaded model details")
        st.write("**Classifier:**", type(model).__name__)
        st.write("**Classes:**", list(model.classes_))
        st.write("**Vectorizer:**", type(vectorizer).__name__)
        st.write(
            "**Vocabulary size:**",
            f"{len(vectorizer.get_feature_names_out()):,}",
        )

    st.info(
        "Actual model performance must be measured using a held-out test set. "
        "Dataset balance and example predictions do not prove accuracy."
    )


# ============================================================
# 17. ANALYSIS HISTORY
# ============================================================

elif page == "Analysis History":

    section_heading(
        "Scene 04 / Screening archive",
        "Your recent predictions.",
        "History is stored in the current Streamlit session only. "
        "It is not a permanent database.",
    )

    history = st.session_state.history

    if history:
        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Analysis History",
            data=history_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="reelsense_analysis_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.markdown("### Sentiment in this session")

        counts = history_df["Predicted Sentiment"].value_counts()
        st.bar_chart(counts, color="#98452D")

        if st.button("Clear Session History"):
            st.session_state.history = []
            st.session_state.last_result = None
            st.rerun()

    else:
        st.info(
            "No predictions yet. Open Analyse a Review and submit a review "
            "to populate this page."
        )


# ============================================================
# 18. FOOTER
# ============================================================

html_block("""
<div class="rs-footer">
    <strong>REELSENSE</strong><br>
    Movie Review Intelligence Studio · IMDB sentiment classification<br>
    Text cleaning → TF-IDF → Logistic Regression
</div>
""")
