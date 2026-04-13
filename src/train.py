import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import load_and_prepare_data


def train_model():
    
    print("Loading data...")
    df = load_and_prepare_data()

    # Balance the dataset - oversample minority classes
    from sklearn.utils import resample

    max_size = df['category'].value_counts().max()
    
    balanced_dfs = []
    for category in df['category'].unique():
        subset = df[df['category'] == category]
        oversampled = resample(subset, replace=True, n_samples=max_size, random_state=42)
        balanced_dfs.append(oversampled)
    
    df = pd.concat(balanced_dfs)
    print("Balanced category counts:\n", df['category'].value_counts())
    
    X = df['clean_text']
    y = df['category']

    
    X = df['clean_text']
    y = df['category']

    
    print("Converting text to numbers...")
    vectorizer = TfidfVectorizer(max_features=10000,ngram_range=(1,2))
    X_vectorized = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42
    )

    print("Training data size:", X_train.shape)
    print("Testing data size:", X_test.shape)

    
    print("\nTraining Naive Bayes...")
    nb_model = MultinomialNB()
    nb_model.fit(X_train, y_train)
    nb_predictions = nb_model.predict(X_test)
    nb_accuracy = accuracy_score(y_test, nb_predictions)
    print("Naive Bayes Accuracy:", round(nb_accuracy * 100, 2), "%")

    
    print("\nTraining Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(X_train, y_train)
    lr_predictions = lr_model.predict(X_test)
    lr_accuracy = accuracy_score(y_test, lr_predictions)
    print("Logistic Regression Accuracy:", round(lr_accuracy * 100, 2), "%")
    print("Logistic Regression Accuracy:", round(lr_accuracy * 100, 2), "%")

    # Evaluation metrics
    print("\n--- Model Evaluation ---")
    print("\nClassification Report:")
    print(classification_report(y_test, lr_predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, lr_predictions))

    
    print("\nComparing models...")
    if lr_accuracy > nb_accuracy:
        best_model = lr_model
        print("Best model: Logistic Regression")
    else:
        best_model = nb_model
        print("Best model: Naive Bayes")

    
    print("\nSaving model...")
    pickle.dump(best_model, open('models/model.pkl', 'wb'))
    pickle.dump(vectorizer, open('models/vectorizer.pkl', 'wb'))
    print("Model saved successfully!")

    return best_model, vectorizer


if __name__ == '__main__':
    train_model()