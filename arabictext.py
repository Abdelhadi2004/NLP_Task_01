import joblib
import emoji
import re
import pandas as pd
import nltk 
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

class Arabic:
    
    def __init__(self,model_path='sentiment_model.joblib'):
        self.stop_words = set(stopwords.words('arabic'))
        self.stemmer = nltk.ISRIStemmer()
        data=joblib.load(model_path)
        self.model=data['model']
        self.vectorizer=data['vectorizer']
        self.label=data['encoder']

    
    def remove_punctuation(self, text):
        return re.sub(r'[^\w\s]', '', text)
    
    def clean_text(self, text):
        text = emoji.replace_emoji(text, replace='')
        text = self.remove_punctuation(text)
        
        tokens = word_tokenize(text)
        
        new_tokens = [
            self.stemmer.stem(word)
            for word in tokens
            if word not in self.stop_words
        ]
        
        return ' '.join(new_tokens)
    
    def predict_sentiment(self,text):
        text=self.clean_text(text)
        x=self.vectorizer.transform([text])
        prediction = self.model.predict(x)
        return self.label.inverse_transform(prediction)[0]
