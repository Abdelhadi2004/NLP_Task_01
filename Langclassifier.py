import joblib
import emoji
import re
import pandas as pd
import string
import nltk 
from nltk.corpus import stopwords,wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
Languagemapping={0:'Arabic',1:'English'}
class LanguageClassifier:
    def __init__(self,model_path='Langclassifier_model.joblib'):
        data=joblib.load(model_path)
        self.model=data['model']
        self.vectorizer=data['vectorizer']
    def remove_punctuation(self, text):
        return re.sub(r'[^\w\s]', '', text)
    def clean_text(self,text):
        text=emoji.replace_emoji(text,replace='')
        text=self.remove_punctuation(text)
        return text
    def predict_language(self,text):
        text=self.clean_text(text)
        x=self.vectorizer.transform([text])
        prediction =self.model.predict(x)
        return Languagemapping.get(prediction[0], "Unknown")