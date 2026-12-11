import streamlit as st
import pandas as pd
import re, string
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

st.set_page_config(page_title="ReviewSense AI", page_icon="✦", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {background: radial-gradient(circle at 85% 0%, #163b43 0, transparent 28%), #0b1420; color:#edf4f2;}
.block-container {max-width:1180px; padding-top:2rem;}
h1,h2,h3 {font-family:'Manrope',sans-serif; color:#f2f7f5;}
.hero {padding:28px 30px; border:1px solid #29434b; border-radius:22px; background:linear-gradient(120deg,#132a35,#10211f); margin-bottom:20px;}
.eyebrow {color:#75d8b1; letter-spacing:2px; font-size:11px; font-weight:700;}
.hero-title {font-size:36px; font-weight:800; line-height:1.15; margin:8px 0;}
.hero-copy {color:#a9bfbd; max-width:700px;}
.metric {background:#12232c; border:1px solid #29434b; border-radius:16px; padding:18px;}
.metric-label {font-size:11px; color:#91aaa7; letter-spacing:1px; font-weight:700;}
.metric-value {font-size:27px; font-weight:800; color:#7ce0b8; margin-top:6px;}
div.stButton > button {background:#45c99a; color:#071a17; border:0; border-radius:10px; font-weight:800; min-height:44px;}
div.stButton > button:hover {background:#6de0b5; color:#071a17;}
div[data-testid="stTextArea"] textarea {background:#10212a; color:#f2f7f5; border:1px solid #34505a; border-radius:12px;}
div[data-testid="stFileUploader"] {background:#10212a; border:1px dashed #42616a; border-radius:12px; padding:10px;}
small, .stCaption {color:#9ab0ad !important;}
[data-testid="stTabs"] button {color:#b7c9c6;}
</style>
""", unsafe_allow_html=True)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

@st.cache_data
def load_sample():
    return pd.read_csv("sample_reviews.csv")

def train(df):
    df = df[["review", "sentiment"]].dropna().copy()
    df["review"] = df["review"].astype(str).map(clean_text)
    df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
    df = df[df["sentiment"].isin(["positive", "negative"])]
    if len(df) < 10 or df["sentiment"].nunique() < 2:
        raise ValueError("Please upload at least 10 labelled reviews with both positive and negative classes.")
    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["sentiment"], test_size=0.25, random_state=42, stratify=df["sentiment"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), max_features=12000, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    return model, {
        "accuracy": accuracy_score(y_test, preds),
        "f1": f1_score(y_test, preds, average="weighted"),
        "report": classification_report(y_test, preds, output_dict=True, zero_division=0),
        "matrix": confusion_matrix(y_test, preds, labels=["negative","positive"]),
        "train_size": len(X_train), "test_size": len(X_test), "total": len(df)
    }

if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.metrics = None
    st.session_state.history = []
    st.session_state.dataset_label = ""

st.markdown("""
<div class="hero">
  <div class="eyebrow">INTELLIGENCE FOR EVERY REVIEW</div>
  <div class="hero-title">ReviewSense <span style="color:#65d9ad">AI</span></div>
  <div class="hero-copy">Understand customer voice in seconds. Analyze product reviews, classify sentiment, and explore model performance with a clean machine-learning workflow.</div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ✦ ReviewSense AI")
    st.caption("MODEL WORKSPACE")
    uploaded = st.file_uploader("Upload labelled review CSV", type=["csv"])
    st.caption("Required columns: review, sentiment (positive / negative)")
    if st.button("Train sentiment model", use_container_width=True):
        try:
            data = pd.read_csv(uploaded) if uploaded is not None else load_sample()
            st.session_state.model, st.session_state.metrics = train(data)
            st.session_state.dataset_label = "Uploaded dataset" if uploaded is not None else "Built-in illustrative sample"
            st.session_state.history = []
            st.success("Model trained successfully.")
        except Exception as e:
            st.error(str(e))
    st.divider()
    st.caption("WORKFLOW")
    st.write("01 · Load labelled reviews")
    st.write("02 · Clean and vectorize text")
    st.write("03 · Train Logistic Regression")
    st.write("04 · Evaluate and predict")

if st.session_state.model is None:
    st.info("👈 Select **Train sentiment model** in the sidebar to get started. The built-in sample is for demonstrating the workflow only; use a real labelled Amazon review dataset for meaningful evaluation.")
else:
    m = st.session_state.metrics
    c1,c2,c3,c4 = st.columns(4)
    for col,label,value in [
        (c1,"TEST ACCURACY",f"{m['accuracy']:.1%}"),
        (c2,"WEIGHTED F1-SCORE",f"{m['f1']:.3f}"),
        (c3,"TRAINING REVIEWS",str(m["train_size"])),
        (c4,"TEST REVIEWS",str(m["test_size"]))
    ]:
        with col:
            st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
    st.caption(f"Dataset: {st.session_state.dataset_label} · {m['total']} labelled rows. Metrics are based only on the selected dataset and its held-out test split.")
    if "illustrative" in st.session_state.dataset_label.lower():
        st.warning("Demo dataset notice: these sample reviews are hand-written examples, not a representative Amazon dataset. Do not report these metrics as real-world model performance.")

    tab1,tab2,tab3 = st.tabs(["✦ Analyze a review","Model evaluation","Prediction history"])
    with tab1:
        st.subheader("What are customers saying?")
        review = st.text_area("Paste a product review", placeholder="Example: The quality is excellent and delivery was fast...", height=130)
        if st.button("Analyze sentiment", key="analyze"):
            if not review.strip():
                st.warning("Enter a review before analyzing.")
            else:
                cleaned = clean_text(review)
                prediction = st.session_state.model.predict([cleaned])[0]
                probabilities = st.session_state.model.predict_proba([cleaned])[0]
                classes = st.session_state.model.classes_
                confidence = float(max(probabilities))
                st.session_state.history.insert(0, {"Review":review, "Prediction":prediction.title(), "Confidence":f"{confidence:.1%}"})
                if prediction == "positive":
                    st.success(f"POSITIVE SENTIMENT · {confidence:.1%} model confidence")
                else:
                    st.error(f"NEGATIVE SENTIMENT · {confidence:.1%} model confidence")
                st.progress(confidence, text="Model confidence (not a guarantee)")
                st.caption("Predictions are model estimates and may be wrong, especially for sarcasm, mixed opinions, or unfamiliar products.")
    with tab2:
        st.subheader("Held-out test performance")
        report = pd.DataFrame(m["report"]).T
        st.dataframe(report.round(3), use_container_width=True)
        cm = pd.DataFrame(m["matrix"], index=["Actual negative","Actual positive"], columns=["Predicted negative","Predicted positive"])
        st.write("Confusion matrix")
        st.dataframe(cm, use_container_width=True)
    with tab3:
        st.subheader("Recent predictions")
        if st.session_state.history:
            st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)
        else:
            st.caption("Your analyzed reviews will appear here during this session.")

st.divider()
st.caption("ReviewSense AI · Academic internship project · Python · Pandas · Scikit-learn · TF-IDF · Logistic Regression")
