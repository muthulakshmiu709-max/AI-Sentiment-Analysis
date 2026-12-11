# ReviewSense AI — Amazon Product Review Sentiment Analysis

An intermediate-level machine-learning internship project. It classifies product review text as **positive** or **negative** using TF-IDF features and Logistic Regression.

## Features
- Review text cleaning and normalization
- TF-IDF text vectorization (unigrams and bigrams)
- Train/test split with stratification
- Scikit-learn Logistic Regression classifier
- Accuracy, weighted F1-score, classification report and confusion matrix
- New review prediction with model confidence
- CSV upload for a labelled dataset
- Prediction history for the current app session
- Responsive dark teal dashboard

## Dataset format
Upload a CSV with these exact column names:

| review | sentiment |
|---|---|
| The product is excellent | positive |
| It stopped working quickly | negative |

Use a genuine, appropriately licensed Amazon product review dataset for your final experiment. Ensure it contains both positive and negative labels. Do not publish private or personally identifiable data.

`sample_reviews.csv` is a small hand-written illustrative dataset to test the application workflow. It is **not** a representative Amazon dataset. Metrics from it must not be presented as real-world performance.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Start the website:
   `streamlit run app.py`
5. In the sidebar, click **Train sentiment model**. The built-in illustrative sample is selected by default, or upload your own labelled CSV first.
6. Paste a review and click **Analyze sentiment**.

## Train from terminal
`python train_model.py --data your_reviews.csv`

This saves `sentiment_model.joblib` and `metrics.json` in the project folder.

## Methodology
1. Load labelled review text with Pandas.
2. Clean text: lowercase, remove URLs/HTML and non-letter characters, normalize whitespace.
3. Split data into training and testing sets (75/25, stratified).
4. Convert text to numeric TF-IDF features.
5. Train Logistic Regression.
6. Evaluate only on the held-out test split using accuracy, weighted F1-score and a confusion matrix.
7. Predict sentiment for new review text.

## GitHub
Create a public repository named `reviewsense-ai` and upload the project files. Include your dataset source and license details in the README when using a real dataset. Do not upload a large dataset unless its license permits redistribution.

## Deploy as a website (Streamlit Community Cloud)
1. Push `app.py`, `sample_reviews.csv`, and `requirements.txt` to GitHub.
2. Sign in to Streamlit Community Cloud.
3. Create a new app and select your repository, branch `main`, and main file `app.py`.
4. Deploy. Copy the published app URL for your internship dashboard.
