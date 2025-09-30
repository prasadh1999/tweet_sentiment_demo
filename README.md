
# Tweet Sentiment Analysis Demo

This is a simple Streamlit web application that predicts the sentiment of a tweet (positive or negative) using a machine learning model.

## Features

-   Simple and intuitive user interface.
-   Predicts sentiment of a tweet as positive or negative.
-   Displays the probability of the prediction.
-   Includes a command-line interface for prediction.

## Project Structure

```
.tweet-sentiment-demo/
├── app/
│   └── app.py
├── data/
│   └── sample_tweets.csv
├── models/
├── src/
│   ├── predict.py
│   └── train.py
├── README.md
└── requirements.txt
```

## Setup and Run

### Prerequisites

-   Python 3.7+
-   `pip` and `venv`

### Instructions

1.  **Clone the repository (or download the files):**

2.  **Create and activate a virtual environment:**

    **On Windows:**

    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```

    **On macOS and Linux:**

    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required packages:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Train the model:**

    ```bash
    python src/train.py
    ```

    This will train a simple Logistic Regression model on the sample data and save the model and vectorizer to the `models/` directory.

5.  **Run the Streamlit app:**

    ```bash
    streamlit run app/app.py
    ```

    This will open the web application in your browser.

## Command-Line Prediction

To predict the sentiment of a single tweet from the command line:

```bash
python src/predict.py "Your tweet text here"
```

## Using a Larger Dataset

To use a larger dataset (e.g., from Kaggle):

1.  Download the dataset as a CSV file.
2.  Replace `data/sample_tweets.csv` with your new dataset.
3.  Make sure your CSV has a 'tweet' column with the tweet text and a 'label' column with the sentiment (0 for negative, 1 for positive).
4.  Update the `train_model` function in `src/train.py` if your column names are different.
5.  Retrain the model using `python src/train.py`. 
