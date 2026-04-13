# Text Message Classifier

A machine learning project that classifies text messages into four categories:
Spam, Complaint, Query, and Feedback — built from scratch in 4 days.

Built by a beginner learning ML end-to-end for the first time.

---

## What This Project Does

Takes any text message as input and returns:
- The category it belongs to (Spam / Complaint / Query / Feedback)
- A confidence score showing how sure the model is

Example:
Input:  {"text": "I have a problem my order is damaged and delayed"}
Output: {"category": "Complaint", "confidence": 0.93}

---

## Tech Stack

- Python 3.11
- pandas       — loading and manipulating dataset
- nltk         — tokenization and stopword removal
- scikit-learn — TF-IDF vectorization and ML models
- FastAPI      — REST API framework
- uvicorn      — web server to run the API
- pickle       — saving and loading trained model

---

## Project Structure
text-classifier/
├── data/
│   └── dataset.csv          # SMS Spam Collection (5572 messages)
├── models/
│   ├── model.pkl            # Saved Logistic Regression model
│   └── vectorizer.pkl       # Saved TF-IDF vectorizer
├── src/
│   ├── preprocess.py        # Text cleaning and category labeling
│   ├── train.py             # Model training and evaluation
│   └── predict.py           # Prediction function
├── app/
│   └── main.py              # FastAPI web server
├── requirements.txt         # All dependencies
└── README.md                # Project documentation

## Setup and Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Train the model
python src/train.py

### 3. Test predictions
python src/predict.py

### 4. Start the API
uvicorn app.main:app --reload

### 5. Open interactive API docs
http://127.0.0.1:8000/docs

## How It Works — Step by Step

### Step 1 — Preprocessing (preprocess.py)
Every message goes through a cleaning pipeline:
- Converted to lowercase
- Punctuation and numbers removed using regex
- Tokenized into individual words using nltk
- Stopwords removed (the, is, a, an, to...)
- Tokens joined back into a clean string

Each message is then labeled into one of 4 categories
using keyword matching rules:
- Spam      → original spam label from dataset
- Complaint → keywords: broken, refund, damaged, failed...
- Feedback  → keywords: great, love, excellent, thanks...
- Query     → keywords: how, what, when, where, help...

### Step 2 — Training (train.py)
- TF-IDF vectorization with 10000 features and bigrams
- Dataset balanced using oversampling
  (all 4 categories given equal number of examples)
- Two models trained and compared:
  Naive Bayes:          94.19%
  Logistic Regression:  98.74% (winner)
- Best model and vectorizer saved as .pkl files

### Step 3 — Prediction (predict.py)
- Loads saved model and vectorizer from disk
- Accepts raw text input
- Runs same cleaning pipeline as training
- Returns category + confidence score

### Step 4 — API (app/main.py)
- FastAPI creates a POST /predict endpoint
- Pydantic validates incoming request format
- Any application can call this API and get predictions
- Interactive docs available at /docs

---

## Model Performance

Overall Accuracy: 98.74%

| Category  | Precision | Recall | F1-Score |
|-----------|-----------|--------|----------|
| Complaint | 1.00      | 1.00   | 1.00     |
| Feedback  | 0.98      | 0.99   | 0.99     |
| Query     | 0.98      | 0.97   | 0.98     |
| Spam      | 0.99      | 0.99   | 0.99     |

---

## Sample API Predictions

| Input Message                              | Category  | Confidence |
|--------------------------------------------|-----------|------------|
| Free entry win a prize click now           | Spam      | 0.96       |
| I have a problem my order is damaged       | Complaint | 0.93       |
| How do I reset my password?                | Query     | 0.57       |
| Great experience loved the service         | Feedback  | 0.91       |

---

## Mistakes Made and How I Debugged Them

### Mistake 1 — Wrong terminal folder
Running commands from C:\Users\madhu instead of
the project folder caused ModuleNotFoundError.

How I fixed it:
Always navigated to project folder first:
cd C:\Users\madhu\text-classifier
before running any command.

Lesson: Always check your terminal path before running.

---

### Mistake 2 — Double file extension
Dataset downloaded as dataset.csv.csv because
Windows hides file extensions by default.
This caused a FileNotFoundError when loading data.

How I fixed it:
Enabled "File name extensions" in Windows File Explorer
and renamed the file correctly to dataset.csv.

Lesson: Always enable file extensions on Windows.

---

### Mistake 3 — Column name error
Dataset columns were named v1 and v2 but code
was looking for label and text causing a KeyError.

How I fixed it:
Used usecols=['v1','v2'] in read_csv and then
renamed columns manually using df.columns.

Lesson: Always explore your dataset before writing code.

---

### Mistake 4 — Typos in function names
Typed words_tokenize instead of word_tokenize
and tranform instead of transform causing NameError.

How I fixed it:
Read the error message carefully — Python itself
suggested the correct spelling in the error output.

Lesson: Read error messages fully before panicking.

---

### Mistake 5 — Class imbalance
Complaint had only 87 examples vs Query with 4286.
Model could only find 7% of real Complaint messages
(recall = 0.07).

How I fixed it:
Used sklearn resample to oversample all categories
to equal size (4259 examples each).
Complaint recall jumped from 0.07 to 1.00.

Lesson: Always check category distribution before training.

---

### Mistake 6 — Wrong elif order
Complaint messages were being predicted as Query
because the Query elif block was checked first.
Any message with "how" or "what" was labeled Query
before even reaching the Complaint check.

How I fixed it:
Reordered the elif blocks so Complaint is checked
before Query:
Spam → Complaint → Feedback → Query

Lesson: In rule-based systems, order of conditions matters.
First match wins — put specific rules before general ones.

---

### Mistake 7 — Low prediction confidence
Model was predicting correct categories but
with low confidence (0.33 to 0.55).

How I fixed it:
Three changes made together:
1. Expanded keyword lists for all 4 categories
2. Increased TF-IDF features from 5000 to 10000
3. Added bigrams (ngram_range=1,2) so model learns
   word pairs like "not working" and "want refund"

Lesson: More features and better keywords = higher confidence.

---

### Mistake 8 — Vectorizer not saved separately
Initially unclear why vectorizer needed to be saved
alongside the model.

How I understood it:
During training the vectorizer learns a fixed vocabulary:
Position 0 = "free", Position 1 = "win" etc.
New messages must use the exact same vocabulary mapping.
A new vectorizer would assign different positions
making all predictions wrong.

Lesson: Always save the vectorizer with the model.
They are a pair — you need both to predict correctly.

---

### Mistake 9 — psot typo in FastAPI
Typed @app.psot instead of @app.post causing
FastAPI to not find the predict endpoint.

How I fixed it:
Read the error: Attribute "app" not found.
Checked main.py carefully and spotted the typo.

Lesson: Decorator names must be exact — @app.post not @app.psot.

---

### Mistake 10 — Test code outside if __name__ block
The for loop testing predictions was outside the
if __name__ == '__main__': block in predict.py.
When FastAPI imported predict.py it tried to run
the test code and crashed with NameError.

How I fixed it:
Indented the for loop inside the if __name__ block
so it only runs when predict.py is run directly,
not when it is imported by another file.

Lesson: Always put test code inside if __name__ == '__main__'
so it does not run on import.

---

## Known Limitations

- Labeling is keyword-based not human-labeled
- Ambiguous messages produce low confidence scores
- Model accuracy can be improved with a larger
  human-labeled dataset
- 100% accuracy is not realistic — even humans
  disagree on ambiguous messages

---

## What I Learned

- Full ML pipeline from raw data to live API
- Text preprocessing and NLP concepts
- TF-IDF vectorization and why it beats Bag of Words
- Difference between training and testing data
- Why class imbalance breaks models and how to fix it
- Precision, recall, F1-score and confusion matrix
- How to read and debug Python error messages
- FastAPI and REST API concepts
- Git and GitHub for version control

---

## Dataset

SMS Spam Collection Dataset
Source: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
Size: 5572 messages
Original labels: ham, spam
Relabeled into: Spam, Complaint, Query, Feedback

---

## Author

Madhu Shree Paineni
Text Message Classifier — 4 Day Beginner ML Project
GitHub: https://github.com/Madhushreepaineni/Text-classifier
