
import joblib
import argparse
from train import preprocess_text

def predict_sentiment(text):
    """Predicts the sentiment of a single tweet."""
    # Load model and vectorizer
    model = joblib.load('models/sentiment_model.pkl')
    vectorizer = joblib.load('models/vectorizer.pkl')

    # Preprocess and predict
    processed_text = preprocess_text(text)
    text_vec = vectorizer.transform([processed_text])
    prediction = model.predict(text_vec)
    probability = model.predict_proba(text_vec).max()

    return prediction[0], probability

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict tweet sentiment.')
    parser.add_argument('tweet', type=str, help='The tweet to analyze.')
    args = parser.parse_args()

    label, prob = predict_sentiment(args.tweet)
    sentiment = 'Positive' if label == 1 else 'Negative'
    print(f"Sentiment: {sentiment} (Probability: {prob:.2f})")
