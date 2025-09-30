
import streamlit as st
import joblib
import sys
sys.path.append('src')
from train import preprocess_text

# Load model and vectorizer
model = joblib.load('models/sentiment_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

st.title('Tweet Sentiment Analysis')

# Text input
tweet_input = st.text_area("Enter a tweet:", "I love Streamlit! It's so easy to use.")

# Example tweets
if st.button('Example 1: Positive'):
    tweet_input = "This is the best day ever! #happy"
if st.button('Example 2: Negative'):
    tweet_input = "I'm so sad, it's raining. #sad"

# Prediction
if st.button('Predict'):
    # Preprocess and predict
    processed_text = preprocess_text(tweet_input)
    text_vec = vectorizer.transform([processed_text])
    prediction = model.predict(text_vec)
    probability = model.predict_proba(text_vec).max()

    # Display result
    sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
    st.write(f"**Sentiment:** {sentiment}")
    st.write(f"**Probability:** {probability:.2f}")

    # Explanation
    st.info("This prediction is based on a simple Logistic Regression model trained on a small dataset of tweets. The model uses TF-IDF to convert the text into numerical features.")
