# 🎬 Movie Review Sentiment Analysis System

A complete Machine Learning-powered sentiment analysis system with a modern, interactive UI for analyzing movie reviews.

## ✨ Features

- **Single Review Analysis**: Analyze individual movie reviews with confidence scores
- **Batch Processing**: Upload and analyze multiple reviews at once
- **Interactive Dashboard**: Visualize sentiment distribution with charts
- **Dark/Light Mode**: Toggle between themes for comfortable viewing
- **Real-time Predictions**: Instant sentiment analysis using trained ML models
- **Modern UI**: Clean, responsive interface with animations

## 🤖 Machine Learning

### Models Implemented
- Logistic Regression
- Naive Bayes
- Passive Aggressive Classifier

### NLP Techniques
- Text preprocessing (lowercasing, special character removal)
- Stopword removal
- Stemming (Porter Stemmer)
- TF-IDF Vectorization

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip

### Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Train the model:
```bash
cd backend
python train_model.py
```

3. Start the Flask backend:
```bash
python app.py
```

4. Open the frontend:
```bash
cd ../frontend
# Open index.html in your browser or use a local server:
python -m http.server 8000
```

5. Access the application:
- Frontend: http://localhost:8000
- Backend API: http://localhost:5000

## 📁 Project Structure

```
├── backend/
│   ├── app.py              # Flask API server
│   ├── train_model.py      # Model training script
│   └── ml_model.py         # ML utilities and preprocessing
├── frontend/
│   ├── index.html          # Main HTML page
│   ├── style.css           # Styling
│   └── script.js           # Frontend logic
├── models/                 # Trained models (generated)
│   ├── sentiment_model.pkl
│   └── vectorizer.pkl
├── requirements.txt        # Python dependencies
└── README.md
```

## 🎯 Usage

### Single Review Analysis
1. Navigate to "Single Review" tab
2. Enter or paste a movie review
3. Click "Analyze Sentiment"
4. View sentiment (Positive/Negative) with confidence score

### Batch Analysis
1. Navigate to "Batch Analysis" tab
2. Paste multiple reviews (one per line)
3. Click "Analyze All"
4. View statistics and individual results

### Dashboard
1. Navigate to "Dashboard" tab
2. View pie chart and bar chart of all analyzed reviews
3. Track sentiment distribution over time

## 🔌 API Endpoints

### POST /api/predict
Analyze a single review
```json
{
  "text": "This movie was amazing!"
}
```

Response:
```json
{
  "sentiment": "Positive",
  "confidence": 95.67,
  "emoji": "😊"
}
```

### POST /api/batch-predict
Analyze multiple reviews
```json
{
  "reviews": ["Review 1", "Review 2"]
}
```

### GET /api/health
Check API health status

## 🎨 Customization

### Using Real IMDB Dataset
Replace the sample data in `train_model.py` with the actual IMDB dataset:
```python
# Load IMDB dataset
df = pd.read_csv('IMDB_Dataset.csv')
```

### Adding More Models
Add new models in `train_model.py`:
```python
models = {
    'Your Model': YourModelClass(),
    # ... existing models
}
```

## 🚀 Deployment

### Backend (Render/Railway)
1. Push code to GitHub
2. Connect repository to Render/Railway
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `cd backend && python app.py`

### Frontend (Vercel/Netlify)
1. Deploy the `frontend` folder
2. Update `API_URL` in `script.js` to your backend URL

## 📊 Model Performance

The system trains multiple models and automatically selects the best performer based on accuracy. Typical performance:
- Accuracy: 85-95% (depends on dataset)
- Training time: < 1 minute (sample data)

## 🔧 Troubleshooting

**CORS Error**: Make sure Flask-CORS is installed and backend is running

**Model Not Found**: Run `python train_model.py` first

**NLTK Data Error**: The script auto-downloads required data, but you can manually run:
```python
import nltk
nltk.download('stopwords')
```

## 📝 License

MIT License - feel free to use for learning and projects!

## 🤝 Contributing

Contributions welcome! Feel free to submit issues and pull requests.
