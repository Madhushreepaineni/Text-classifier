import pickle
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

MODEL_PATH ='models/model.pkl'
VECTORIZER_PATH='models/vectorizer.pkl'
model=pickle.load(open(MODEL_PATH,'rb'))
vectorizer=pickle.load(open(VECTORIZER_PATH,'rb'))

def predict(text):
    cleaned=clean_text(text)
    vectorized=vectorizer.transform([cleaned])
    category=model.predict(vectorized)[0]
    probabilities=model.predict_proba(vectorized)[0]
    confidence=float(round(max(probabilities),2))

    return{
        "category": category,
        "confidence": confidence
    }

if __name__ == '__main__':
    test_messages = [
        "Free entry win a prize now click here",
        "How do I reset my password?",
        "Your service is completely broken and I want a refund",
        "I have a problem with my order it is damaged and delayed",
        "Great experience loved the service",
        "When does the offer expire?"
    ]

    for msg in test_messages:
        result = predict(msg)
        print(f"Message: {msg}")
        print(f"Result: {result}\n")