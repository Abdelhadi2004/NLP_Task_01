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
mapping = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}

class English:
    
    def __init__(self,model_path='English_sentiment_model.joblib'):
        self.stop_words = set(stopwords.words('english'))
        self.punctuation = set(string.punctuation)
        self.lemmatizer = WordNetLemmatizer()
        data=joblib.load(model_path)
        self.model=data['model']
        self.vectorizer=data['vectorizer']
    
    def get_pos(self, tag):
        if tag.startswith('J'):
            return wordnet.ADJ
        elif tag.startswith('V'):
            return wordnet.VERB
        elif tag.startswith('R'):
            return wordnet.ADV
        elif tag.startswith('N'):
            return wordnet.NOUN
        return wordnet.NOUN
    
    def clean_text(self, text):
        text = emoji.replace_emoji(text, replace='')
        
        tokens = word_tokenize(text)
        tags = pos_tag(tokens)

        new_tokens = [
            self.lemmatizer.lemmatize(word.lower(), self.get_pos(tag))
            for word, tag in tags
            if (word.lower() not in self.stop_words)
            and (word not in self.punctuation)
            and (not word.isdigit())
        ]

        return " ".join(new_tokens)
    def predict_sentiment(self,text):
        text=self.clean_text(text)
        x=self.vectorizer.transform([text])
        prediction = self.model.predict(x)
        return mapping.get(prediction[0], "Unknown")
