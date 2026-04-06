from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from ml_model import preprocess_text, load_model
import os

app = Flask(__name__)
CORS(app)

# Load model on startup
model, vectorizer = load_model()

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Preprocess and predict
        processed_text = preprocess_text(text)
        features = vectorizer.transform([processed_text])
        prediction = model.predict(features)[0]
        confidence = model.predict_proba(features)[0]
        
        sentiment = 'Positive' if prediction == 1 else 'Negative'
        confidence_score = float(max(confidence)) * 100
        
        return jsonify({
            'sentiment': sentiment,
            'confidence': round(confidence_score, 2),
            'emoji': '😊' if sentiment == 'Positive' else '😡'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    try:
        data = request.json
        reviews = data.get('reviews', [])
        
        if not reviews:
            return jsonify({'error': 'No reviews provided'}), 400
        
        results = []
        for review in reviews:
            processed_text = preprocess_text(review)
            features = vectorizer.transform([processed_text])
            prediction = model.predict(features)[0]
            confidence = model.predict_proba(features)[0]
            
            sentiment = 'Positive' if prediction == 1 else 'Negative'
            confidence_score = float(max(confidence)) * 100
            
            results.append({
                'text': review[:100] + '...' if len(review) > 100 else review,
                'sentiment': sentiment,
                'confidence': round(confidence_score, 2)
            })
        
        # Calculate statistics
        positive_count = sum(1 for r in results if r['sentiment'] == 'Positive')
        negative_count = len(results) - positive_count
        
        return jsonify({
            'results': results,
            'stats': {
                'positive': positive_count,
                'negative': negative_count,
                'total': len(results)
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_loaded': model is not None})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
