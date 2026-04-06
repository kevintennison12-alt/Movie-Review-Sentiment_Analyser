import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import joblib
import os

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

stemmer = PorterStemmer()

# Keep important negative words - don't remove them as stopwords
negative_words = {'not', 'no', 'never', 'neither', 'nobody', 'nothing', 'nowhere', 
                  'nor', 'none', 'hardly', 'scarcely', 'barely', "don't", "doesn't",
                  "didn't", "won't", "wouldn't", "shouldn't", "couldn't", "can't",
                  "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't"}

stop_words = set(stopwords.words('english')) - negative_words

def preprocess_text(text):
    """Preprocess text for sentiment analysis"""
    # Lowercase
    text = text.lower()
    
    # Keep important punctuation for negations
    text = text.replace("n't", " not")
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Tokenization and stopword removal (keeping negative words)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words or word in negative_words]
    
    return ' '.join(words)

def load_model():
    """Load trained model and vectorizer"""
    model_path = 'models/sentiment_model.pkl'
    vectorizer_path = 'models/vectorizer.pkl'
    
    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        print("Model loaded successfully!")
        return model, vectorizer
    else:
        print("Model not found. Please train the model first.")
        return None, None
