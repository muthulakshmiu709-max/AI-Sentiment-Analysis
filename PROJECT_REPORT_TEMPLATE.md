# Project Report — ReviewSense AI

## 1. Aim
To develop a machine-learning application that classifies product reviews as positive or negative.

## 2. Tools and Technologies
Python, Google Colab, Pandas, NumPy, Scikit-learn, TF-IDF, Logistic Regression, Streamlit.

## 3. Workflow
Dataset collection → text cleaning → train/test split → TF-IDF feature extraction → model training → evaluation → prediction interface.

## 4. Text preprocessing
- Convert text to lowercase.
- Remove URLs and HTML tags.
- Remove non-letter characters.
- Normalize repeated whitespace.
- Convert review text into numerical TF-IDF features.

## 5. Model
A Scikit-learn Pipeline combines TfidfVectorizer (unigrams and bigrams) with LogisticRegression.

## 6. Evaluation
Report accuracy, weighted F1-score, per-class precision/recall/F1 and the confusion matrix from a held-out test set. Fill in these values only after training on your chosen real labelled dataset:
- Dataset name/source and license:
- Number of labelled reviews:
- Training rows:
- Testing rows:
- Accuracy:
- Weighted F1-score:
- Positive class F1:
- Negative class F1:

## 7. Conclusion
The project demonstrates an end-to-end text classification workflow and a web interface for predicting sentiment. Model performance depends on dataset quality, label balance, and how representative the test data is.
