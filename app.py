import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import numpy as np

for pkg in ['stopwords','wordnet','omw-1.4','averaged_perceptron_tagger','averaged_perceptron_tagger_eng']:
    try:
        nltk.data.find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg)

STOPWORDS = set(stopwords.words('english')) - {'not', 'no', 'never', "n't"}
lemmatizer = WordNetLemmatizer()

def get_pos(word):
    try:
        tag = nltk.pos_tag([word])[0][1][0].upper()
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng")
        tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_dict = {"J": wordnet.ADJ, "N": wordnet.NOUN, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_dict.get(tag, wordnet.NOUN)

def preprocess_review(review):
    """Negation-aware preprocessing"""
    review = re.sub(r"[^a-zA-Z']", ' ', review)
    review = review.lower().split()
    tokens = [lemmatizer.lemmatize(w, get_pos(w)) for w in review if w not in STOPWORDS]
    
    # Combine negation + next word
    new_tokens = []
    i = 0
    while i < len(tokens):
        if tokens[i] in ['not', 'no', 'never', "n't"] and i + 1 < len(tokens):
            new_tokens.append(f"{tokens[i]}_{tokens[i+1]}")
            i += 2
        else:
            new_tokens.append(tokens[i])
            i += 1
    return " ".join(new_tokens)

# load models
try:
    tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
    scaler = pickle.load(open('models/scaler.pkl', 'rb'))
    model = pickle.load(open('models/model_xgb.pkl', 'rb'))
except FileNotFoundError:
    st.error("❌ Model files not found in the 'models' directory.")
    st.stop()

# --------------------- Streamlit UI ---------------------
st.set_page_config(page_title="Amazon Alexa Sentiment", page_icon="🗣️", layout="centered")
st.title("🗣️ Amazon Alexa Review Sentiment Analysis")
st.markdown("Enter an Amazon Alexa review to predict its sentiment.")

# Input box
user_review = st.text_area("📝 Enter your review here:", height=150)

# Predict button
if st.button("🔍 Predict Sentiment"):
    if user_review.strip() == "":
        st.warning("⚠️ Please enter a review to analyze.")
    else:
        # Preprocess review
        clean_review = preprocess_review(user_review)
        
        # Vectorize & scale
        vectorized_review = tfidf.transform([clean_review]).toarray()
        scaled_review = scaler.transform(vectorized_review)
        
        # Predict probabilities
        probs = model.predict_proba(scaled_review)[0]
        neg_prob, pos_prob = probs[0], probs[1]
        
        # Decision threshold
        sentiment = "😊 Positive" if pos_prob >= 0.55 else "😞 Negative"
        color = "green" if pos_prob >= 0.55 else "red"
        
        # Display results
        st.markdown(f"### Prediction: <span style='color:{color}'>{sentiment}</span>", unsafe_allow_html=True)
        st.progress(float(pos_prob))
        st.info(f"**Positive Probability:** {pos_prob*100:.2f}%")
        st.info(f"**Negative Probability:** {neg_prob*100:.2f}%")
        
        # Optional: show cleaned text
        with st.expander("🔍 View cleaned input text"):
            st.write(clean_review)
