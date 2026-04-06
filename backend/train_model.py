import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
import os
from ml_model import preprocess_text

def train_models():
    """Train sentiment analysis models"""
    print("Loading dataset...")
    
    # For demo purposes, create sample data
    # In production, load IMDB dataset
    sample_data = {
        'review': [
            'This movie was absolutely fantastic! I loved every minute of it.',
            'Terrible film, waste of time and money.',
            'Amazing performances and great storyline.',
            'Boring and predictable, very disappointed.',
            'One of the best movies I have ever seen!',
            'Awful acting and poor direction.',
            'Brilliant cinematography and engaging plot.',
            'Complete disaster, do not watch.',
            'Masterpiece! Highly recommended.',
            'Worst movie ever made.',
            'Excellent movie with great acting and direction.',
            'Horrible, terrible, awful movie. Do not waste your time.',
            'Outstanding film! Best I have seen this year.',
            'Bad movie, poor script, terrible acting.',
            'Loved it! Amazing story and characters.',
            'Hated it. Boring and slow.',
            'Superb performances and beautiful cinematography.',
            'Disappointing and dull. Not worth watching.',
            'Incredible movie! Must watch!',
            'Pathetic film. Complete waste of money.',
            'Wonderful experience! Highly entertaining.',
            'Rubbish movie. Very bad.',
            'Fantastic direction and screenplay.',
            'Worst film I have ever seen. Terrible.',
            'Beautiful movie with touching story.',
            'Garbage. Do not recommend.',
            'Brilliant acting and great music.',
            'Awful experience. Very disappointing.',
            'Perfect movie! Loved everything about it.',
            'Horrible waste of time. Very bad acting.',
            'Great movie with excellent performances.',
            'Terrible direction and poor editing.',
            'Amazing film! Absolutely loved it.',
            'Bad acting and boring plot.',
            'Wonderful cinematography and music.',
            'Disappointing movie. Not good at all.',
            'Excellent story and character development.',
            'Poor quality film. Very bad.',
            'Outstanding performances by all actors.',
            'Worst experience. Terrible movie.',
            'Loved the movie! Great entertainment.',
            'Hated every minute of it. Boring.',
            'Superb direction and acting.',
            'Pathetic story and bad acting.',
            'Incredible performances! Must see.',
            'Rubbish film. Complete disaster.',
            'Beautiful story and great acting.',
            'Garbage movie. Waste of money.',
            'Fantastic film! Highly recommended.',
            'Awful movie. Very disappointing.'
        ],
        'sentiment': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                     1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                     1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                     1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                     1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    }
    
    df = pd.DataFrame(sample_data)
    
    print("Preprocessing text...")
    df['processed_review'] = df['review'].apply(preprocess_text)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_review'], df['sentiment'], test_size=0.2, random_state=42, stratify=df['sentiment']
    )
    
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Train multiple models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, C=1.0),
        'Naive Bayes': MultinomialNB(alpha=0.1),
        'Passive Aggressive': PassiveAggressiveClassifier(max_iter=1000, random_state=42, C=0.5)
    }
    
    best_model = None
    best_accuracy = 0
    best_name = ''
    
    print("\nTraining models...")
    for name, model in models.items():
        print(f"\n{name}:")
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_name = name
    
    # Save best model
    os.makedirs('models', exist_ok=True)
    joblib.dump(best_model, 'models/sentiment_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    
    print(f"\nBest model: {best_name} with accuracy: {best_accuracy:.4f}")
    print("Model saved successfully!")
    
    return best_model, vectorizer

if __name__ == '__main__':
    train_models()
