# 🎬 ReelSense — Movie Review Sentiment Analysis

**A Machine Learning and Natural Language Processing Web Application**

ReelSense is a movie review sentiment analysis application that predicts whether a written movie review expresses a **Positive** or **Negative** opinion. It uses Natural Language Processing (NLP), TF-IDF text features, and a Logistic Regression classifier trained on the IMDB movie review dataset.

The application provides an interactive web interface built with Streamlit, allowing users to enter reviews, view predictions, explore dataset statistics, and understand the model's output.

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Objectives](#-objectives)
3. [Key Features](#-key-features)
4. [Technology Stack](#-technology-stack)
5. [Dataset Information](#-dataset-information)
6. [Project Architecture](#-project-architecture)
7. [Project Structure](#-project-structure)
8. [How the System Works](#-how-the-system-works)
9. [Machine Learning Methodology](#-machine-learning-methodology)
10. [Installation and Setup](#-installation-and-setup)
11. [Training the Model](#-training-the-model)
12. [Running the Application](#-running-the-application)
13. [Using the Application](#-using-the-application)
14. [Sample Reviews](#-sample-reviews)
15. [Evaluation Metrics](#-evaluation-metrics)
16. [Troubleshooting](#-troubleshooting)
17. [Limitations](#-limitations)
18. [Future Enhancements](#-future-enhancements)
19. [Team Members](#-team-members)
20. [License](#-license)

---

## 📖 Project Overview

Movie reviews contain useful information about audience opinions, experiences, and reactions to films. Manually reading and classifying a large number of reviews can be time-consuming.

ReelSense addresses this problem by applying machine learning to textual reviews. After a user submits a review, the application preprocesses the text, converts it into numerical features, and passes those features to a trained sentiment classification model.

The application displays the predicted sentiment and, when supported by the trained model, the estimated probability associated with each sentiment class.

**Project category:** Machine Learning, Natural Language Processing, Text Classification

**Application type:** Interactive web application

**Prediction classes:** Positive and Negative

---

## 🎯 Objectives

- Develop a working movie review sentiment analysis application.
- Process textual data using NLP preprocessing techniques.
- Convert review text into numerical representations using TF-IDF.
- Train a Logistic Regression classifier using labelled movie reviews.
- Predict the sentiment of user-submitted reviews.
- Display prediction results through an interactive Streamlit interface.
- Explore dataset statistics and sentiment distribution.
- Evaluate the trained model using standard classification metrics.
- Provide a foundation for future improvements in text analytics.

---

## ✨ Key Features

### 1. Movie Review Prediction

Users can enter a movie review and receive a predicted Positive or Negative sentiment.

### 2. Text Preprocessing

The application cleans review text by handling HTML entities, removing HTML tags and URLs, converting text to lowercase, and normalizing whitespace.

The training and prediction pipelines should use consistent preprocessing.

### 3. TF-IDF Feature Extraction

TF-IDF converts cleaned text into numerical features that represent the importance of words and word combinations within the dataset.

### 4. Sentiment Classification

A Logistic Regression model classifies the numerical representation of a review into one of the two target classes.

### 5. Confidence and Probability Display

If the saved model supports `predict_proba()`, the interface can display estimated probabilities for Positive and Negative sentiment.

These values are model estimates, not guarantees of correctness.

### 6. Dataset Explorer

The dataset analysis section can display information such as:

- Number of records
- Dataset columns
- Missing values
- Duplicate reviews
- Positive and Negative review counts
- Sentiment distribution
- Review length statistics

These statistics should be calculated from the dataset actually loaded by the application.

### 7. Review Length Analysis

Visualizations can show the distribution of review lengths, helping users understand the characteristics of the dataset.

### 8. Prediction History

If implemented, the application can maintain a session-level history of submitted reviews and their predictions.

Session history is temporary unless a persistent storage mechanism is added.

### 9. CSV Export

If implemented, users can download supported analysis results or prediction history as a CSV file.

### 10. Responsive Interface

The Streamlit interface can be designed to adapt to different screen sizes using Streamlit layouts and custom CSS where appropriate.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and manipulation |
| NumPy | Numerical operations |
| Regular Expressions (`re`) | Text cleaning |
| HTML utilities (`html`) | HTML entity decoding |
| Scikit-learn | Feature extraction, model training and evaluation |
| TF-IDF Vectorizer | Converts text into numerical features |
| Logistic Regression | Sentiment classification |
| Joblib | Saves and loads trained model artifacts |
| Streamlit | Interactive web application |
| Matplotlib | Dataset visualizations, if implemented |
| Jupyter Notebook | Data exploration and experimentation |
| VS Code | Development environment |

---

## 📊 Dataset Information

### Dataset Name

**IMDB Movie Reviews Dataset**

### Expected File

`IMDB Dataset.csv`

### Expected Columns

| Column | Description |
|---|---|
| `review` | Text of the movie review |
| `sentiment` | Target sentiment label |

### Target Classes

- `positive`
- `negative`

The original dataset commonly contains 50,000 labelled reviews, with 25,000 positive and 25,000 negative examples. Your actual counts may differ after cleaning or removing duplicates.

During project development, the dataset was reported to contain 49,582 records after duplicate removal:

| Sentiment | Records |
|---|---:|
| Positive | 24,884 |
| Negative | 24,698 |
| **Total** | **49,582** |

These counts describe the previously processed dataset. If the CSV changes, recalculate the statistics before reporting them.

### Dataset Preparation

The expected preprocessing workflow includes:

1. Load the CSV file using Pandas.
2. Inspect the column names and data types.
3. Check for missing values.
4. Remove duplicate reviews where appropriate.
5. Clean the review text.
6. Inspect the sentiment distribution.
7. Separate input text from target labels.
8. Split the data into training and testing sets.

**Data source:** The IMDB dataset obtained for this project. Add the original Kaggle dataset URL here if you want to document the exact source used.

---

## 🏗️ Project Architecture

The application follows this workflow:

```text
                  IMDB Dataset
                        |
                        v
                 Load and Inspect
                        |
                        v
                 Clean Review Text
                        |
                        v
               Train / Test Split
                        |
                        v
                  TF-IDF Features
                        |
                        v
                Logistic Regression
                        |
             +----------+----------+
             |                     |
             v                     v
        Evaluation            Save Artifacts
                                   |
                                   v
                         Trained Model Files

USER ENTERS REVIEW
        |
        v
   Validate Input
        |
        v
   Clean Review Text
        |
        v
  Load TF-IDF Vectorizer
        |
        v
   Transform Review
        |
        v
  Trained ML Classifier
        |
        v
 Positive / Negative Result
        |
        v
 Display Prediction and
 Probability, if supported
```

---

## 📁 Project Structure

The project is expected to follow this structure:

```text
Movie_Review_Analysis/
│
├── app.py
│
├── train_model.py
│
├── requirements.txt
│
├── README.md
│
├── dataset/
│   └── IMDB Dataset.csv
│
├── model/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
└── notebook/
    └── review.ipynb
```

### File Descriptions

| File or Folder | Responsibility |
|---|---|
| `app.py` | Streamlit user interface and prediction logic |
| `train_model.py` | Model training and evaluation, if implemented in this script |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project documentation |
| `dataset/` | Contains the input dataset |
| `model/` | Contains serialized model and vectorizer artifacts |
| `notebook/` | Contains data exploration and experimentation |

The model files are generated during training. They must exist before the prediction application can load them.

---

## ⚙️ How the System Works

### Step 1: Input

The user enters a movie review in the Streamlit interface.

### Step 2: Validation

The application checks whether the review is empty and whether it contains usable text.

### Step 3: Text Cleaning

The review is normalized using the same preprocessing rules used during training.

### Step 4: Feature Extraction

The fitted TF-IDF vectorizer converts the cleaned review into a numerical feature vector.

The vectorizer must be loaded from the saved training artifact. It should not be fitted again on the user's review.

### Step 5: Prediction

The Logistic Regression classifier predicts the sentiment using the transformed review.

### Step 6: Result Display

The interface displays the predicted class and, if supported, the class probabilities.

### Step 7: Additional Analysis

Where implemented, the user can explore dataset statistics, visualizations, and prediction history.

---

## 🧠 Machine Learning Methodology

### Natural Language Processing

Natural Language Processing enables computers to process and analyze human language.

In this project, NLP techniques prepare movie reviews for classification.

### Text Cleaning

The preprocessing function may perform these operations:

- Decode HTML entities.
- Convert text to lowercase.
- Remove HTML tags.
- Remove URLs.
- Remove characters outside the selected English-letter pattern.
- Normalize repeated whitespace.

Preprocessing choices can affect sentiment information. For example, removing punctuation may remove emphasis, while simplistic handling of negation can affect interpretation.

### TF-IDF

Term Frequency–Inverse Document Frequency assigns numerical weights to words and word combinations.

TF-IDF helps represent how important a term is within a document relative to the training collection.

The project may use unigrams and bigrams so that the vectorizer can represent individual words and adjacent two-word expressions.

### Logistic Regression

Logistic Regression is a supervised machine learning algorithm commonly used for binary classification.

Here, it learns patterns in the training reviews and uses them to predict whether a new review is Positive or Negative.

### Training and Testing

The dataset should be split into training and testing subsets. The model is trained on the training subset and evaluated on unseen test examples.

A stratified split helps preserve the class distribution in both subsets.

---

## 💻 Installation and Setup

### Prerequisites

Install the following:

- Python version supported by the project's dependencies
- Visual Studio Code
- Python extension for VS Code
- IMDB dataset CSV file

### Step 1: Open the Project

Open the `Movie_Review_Analysis` folder in VS Code.

### Step 2: Open the Terminal

In VS Code, select:

`Terminal → New Terminal`

Confirm that the terminal is in the project directory.

### Step 3: Create a Virtual Environment

On Windows PowerShell, run:

```powershell
py -m venv .venv
```

### Step 4: Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

After activation, the terminal prompt should show `(.venv)`.

If PowerShell blocks activation, you may use the environment's Python executable directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip --version
```

### Step 5: Install Dependencies

```powershell
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

If `py` refers to a different Python installation, use the active environment's executable:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 6: Verify Installation

```powershell
python -c "import pandas, numpy, sklearn, streamlit, joblib, matplotlib; print('All required libraries are available.')"
```

If the command reports a missing module, install the dependencies into the same Python environment used to run the application.

---

## 🏋️ Training the Model

Before starting the web application, make sure the trained model and vectorizer files are available in the `model/` directory.

If your project includes a training script named `train_model.py`, run:

```powershell
python train_model.py
```

The training script should:

1. Read `dataset/IMDB Dataset.csv`.
2. Validate the required columns.
3. Clean the review text.
4. Prepare the input features and target labels.
5. Split the dataset into training and testing subsets.
6. Fit the TF-IDF vectorizer on training text only.
7. Train the Logistic Regression classifier.
8. Evaluate the model on the test set.
9. Save the fitted classifier and vectorizer in the `model/` directory.

Expected output files:

```text
model/
├── sentiment_model.pkl
└── tfidf_vectorizer.pkl
```

**Important:** This command works only if `train_model.py` exists and implements the described workflow. If training is currently performed in `notebook/review.ipynb`, either run the notebook's training and save cells or create the training script.

---

## 🚀 Running the Application

After installing the dependencies and preparing the model files, run:

```powershell
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal, typically:

```text
http://localhost:8501
```

Open that URL in your browser.

To stop the application, press `Ctrl + C` in the terminal.

---

## 🎬 Using the Application

1. Start the Streamlit application.
2. Open the local web address.
3. Navigate to the review analysis section.
4. Enter or paste a movie review.
5. Select the Analyze button.
6. Read the predicted sentiment.
7. Review the probability estimates if available.
8. Open the dataset explorer to inspect the dataset statistics.
9. Explore other sections only if they are implemented in your application.

---

## 📝 Sample Reviews

Use the following examples to test the interface.

### Example 1: Positive Review

```text
The movie was fantastic. The acting was excellent,
the story was engaging, and I enjoyed every minute.
```

**Expected interpretation:** Positive sentiment is plausible.

### Example 2: Negative Review

```text
The movie was boring and disappointing.
The story was weak and the acting was poor.
```

**Expected interpretation:** Negative sentiment is plausible.

### Example 3: Mixed Review

```text
The acting was excellent, but the story was slow
and the ending was disappointing.
```

**Expected interpretation:** The model may predict either class, depending on the patterns learned during training.

### Example 4: Short Review

```text
Absolutely brilliant!
```

**Expected interpretation:** A sentiment prediction may be produced, but short reviews provide limited context.

### Example 5: Neutral or Informational Text

```text
The movie was released in 2022 and runs for two hours.
```

**Expected interpretation:** The model still predicts Positive or Negative because those are its available classes. It is not a dedicated neutral-sentiment classifier.

These examples are testing inputs, not guaranteed outputs. Actual predictions depend on the saved model and its learned parameters.

---

## 📈 Evaluation Metrics

A reliable model evaluation should report:

### Accuracy

The proportion of test examples classified correctly.

### Precision

For a given class, precision measures how many predictions for that class were correct.

### Recall

Recall measures how many actual examples of a class the model identified correctly.

### F1-Score

The harmonic mean of precision and recall.

### Confusion Matrix

A table showing correct and incorrect predictions for each class.

### Evaluation Report

The training process should print the actual metrics generated by the test set.

**Do not report an assumed accuracy value.** Record the measured results from your completed model training and use those values in your presentation or project report.

---

## 🛠️ Troubleshooting

### Problem 1: Python Is Not Found

Check the installed Python launcher:

```powershell
py --version
```

If Python is available through `py`, use it to create the virtual environment and install dependencies.

### Problem 2: `ModuleNotFoundError: No module named 'pandas'`

Install the requirements into the active virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify the installation:

```powershell
.\.venv\Scripts\python.exe -c "import pandas, numpy, sklearn, streamlit, joblib; print('Imports successful')"
```

### Problem 3: Model Files Not Found

Confirm that both files exist:

```text
model/sentiment_model.pkl
model/tfidf_vectorizer.pkl
```

Train the model or run the notebook cells that save these artifacts.

### Problem 4: Dataset File Not Found

Verify that the dataset is located at:

```text
dataset/IMDB Dataset.csv
```

Check the filename and spelling, including the `.csv` extension.

### Problem 5: Missing Dataset Columns

The expected column names are:

```text
review
sentiment
```

If your CSV uses different names, update the data-loading code accordingly.

### Problem 6: Streamlit Command Not Found

Run Streamlit through the active Python environment:

```powershell
python -m streamlit run app.py
```

### Problem 7: Application Uses Old Model Files

After retraining, ensure that the newly generated artifacts are saved to the correct directory. Restart the application if necessary to reload the updated files.

---

## ⚠️ Limitations

- The model predicts only Positive or Negative sentiment.
- Predictions depend on the quality and representativeness of the training dataset.
- Sarcasm, slang, complex negation, and mixed opinions can be difficult to classify.
- Short or ambiguous reviews may produce unreliable predictions.
- Probability estimates are not necessarily calibrated confidence scores.
- The model is designed for English text based on the described preprocessing rules.
- Dataset statistics and evaluation results can change after preprocessing or retraining.
- The application is a learning and demonstration project, not a guarantee of human-level interpretation.

---

## 🔮 Future Enhancements

Potential improvements include:

- Add a neutral sentiment class using a suitable labelled dataset.
- Compare Logistic Regression with Naive Bayes, Linear SVM, and transformer-based models.
- Add batch prediction for multiple reviews.
- Provide downloadable CSV prediction reports.
- Add a more detailed confusion matrix and classification report.
- Show frequent positive and negative terms.
- Improve handling of negation, punctuation, and slang.
- Add multilingual review support with an appropriate model and dataset.
- Store prediction history in a database when persistent history is required.
- Add automated tests for text cleaning, model loading, and predictions.
- Improve accessibility and responsive layouts.
- Track model versions and document training parameters.

---

## 👥 Team Members

**Project Title:** Movie Review Sentiment Analysis

- **K. Sumanth** — Project Team Member
- **G. Sai Kumar** — Project Team Member

Update these roles if your institution requires specific role assignments.

---

## 📄 License

This project is intended for educational and demonstration purposes.

Before redistributing the dataset, model artifacts, or project code, verify the applicable licenses and usage terms for each component. Add a specific open-source license to this repository only if you intend to publish the project under that license.

---

## 🙌 Acknowledgements

Thanks to the developers and maintainers of Python, Pandas, Scikit-learn, Streamlit, and the other open-source tools used in this project.

The IMDB movie review dataset provides the labelled text data used for sentiment classification.

---

**ReelSense — Understanding the audience, one review at a time.**





python -m streamlit run app.py