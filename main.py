import joblib
import emoji
import re
import pandas as pd
import string
import nltk 
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords,wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from Langclassifier import LanguageClassifier
from arabictext import Arabic
from Englishtext import English
import arabic_reshaper
from bidi.algorithm import get_display
LangClass = LanguageClassifier()
ArabicClassifier = Arabic()
EnglishClassifier = English()

def format_arabic(text):
    reshaped_text = arabic_reshaper.reshape(text)
    bidi_text = get_display(reshaped_text)
    return bidi_text

def analyze_text(text):
    language = LangClass.predict_language(text)
    
    if language == 'Arabic':
        sentiment = ArabicClassifier.predict_sentiment(text)
    elif language == 'English':
        sentiment = EnglishClassifier.predict_sentiment(text)
    else:
        sentiment = "Unknown"
    print("=" * 50)
    print(f"Text       : {format_arabic(text)}")
    print(f"Language   : {language}")
    print(f"Sentiment  : {sentiment}")
    print("=" * 50)

analyze_text("أنا سعيد جدًا بهذا المنتج")
analyze_text("الخدمة كانت ممتازة والتعامل رائع")
analyze_text("هذا الفيلم جميل جدًا واستمتعت به")
analyze_text("التجربة كانت رائعة وأنصح بها الجميع")
analyze_text("أحب هذا المكان، الأجواء فيه مريحة")


analyze_text("I really love this product, it's amazing")
analyze_text("The service was excellent and very professional")
analyze_text("This movie was fantastic, I enjoyed it a lot")
analyze_text("The experience was great, I highly recommend it")
analyze_text("I like this place, it feels very comfortable")


analyze_text("أنا حزين جدًا اليوم")
analyze_text("الخدمة كانت سيئة جدًا وغير مرضية")
analyze_text("هذا المنتج سيء ولا أنصح به")
analyze_text("التجربة كانت مزعجة للغاية")
analyze_text("لم يعجبني الفيلم، كان ممل جدًا")


analyze_text("I feel very sad today")
analyze_text("The service was terrible and disappointing")
analyze_text("This product is bad and not worth it")
analyze_text("The experience was awful")
analyze_text("I did not like the movie, it was very boring")