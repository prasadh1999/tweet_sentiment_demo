
import pandas as pd
import re
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')

def preprocess_text(text):
    """Basic text preprocessing."""
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove mentions
    text = re.sub(r'@\w+', '', text)
    # Lowercasing
    text = text.lower()
    # Simple tokenization
    tokens = word_tokenize(text)
    return ' '.join(tokens)

def train_model(data_path='data/sample_tweets.csv'):
    """Trains the sentiment analysis model."""
    # Load data
    df = pd.read_csv(data_path)

    # Preprocess text data
    df['processed_text'] = df['tweet'].apply(preprocess_text)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['processed_text'], df['label'], test_size=0.2, random_state=42
    )

    # Vectorize text
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train model
    model = LogisticRegression(random_state=42)
    model.fit(X_train_vec, y_train)

    # Evaluate model
    y_pred = model.predict(X_test_vec)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print(classification_report(y_test, y_pred))

    # Save model and vectorizer
    joblib.dump(model, 'models/sentiment_model.pkl')
    joblib.dump(vectorizer, 'models/vectorizer.pkl')
    print("Model and vectorizer saved to models/")

if __name__ == '__main__':
    train_model()
