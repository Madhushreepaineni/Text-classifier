from fastapi import FastAPI
from pydantic import BaseModel
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__),'..','src'))
from predict import predict
app=FastAPI()
class TextInput(BaseModel):
    text:str

@app.get("/")
def home():
    return {"Message": "Text Classifier API is running!"}

@app.post("/predict")
def predict_category(input:TextInput):
    result=predict(input.text)
    return result    