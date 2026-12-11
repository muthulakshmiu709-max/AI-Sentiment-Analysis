"""Train and evaluate ReviewSense AI on a labelled CSV dataset.

CSV columns required: review,sentiment
sentiment values: positive or negative
"""
import argparse, re, joblib, json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="sample_reviews.csv", help="Path to labelled review CSV")
args = parser.parse_args()
df = pd.read_csv(args.data)[["review","sentiment"]].dropna()
df["review"] = df["review"].map(clean_text)
df["sentiment"] = df["sentiment"].str.lower().str.strip()
df = df[df.sentiment.isin(["positive","negative"])]
X_train, X_test, y_train, y_test = train_test_split(
    df.review, df.sentiment, test_size=0.25, random_state=42, stratify=df.sentiment
)
model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=12000, stop_words="english")),
    ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
metrics = {
    "accuracy": float(accuracy_score(y_test,pred)),
    "weighted_f1": float(f1_score(y_test,pred,average="weighted")),
    "report": classification_report(y_test,pred,output_dict=True,zero_division=0),
    "train_rows": len(X_train), "test_rows": len(X_test)
}
joblib.dump(model,"sentiment_model.joblib")
with open("metrics.json","w",encoding="utf-8") as f: json.dump(metrics,f,indent=2)
print(json.dumps(metrics,indent=2))
