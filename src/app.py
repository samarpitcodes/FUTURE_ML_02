import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text


#load data

data = pd.read_csv("data/customer_support_tickets.csv")

data.rename(columns={
    "Ticket Description": "text",
    "Ticket Type": "category",
    "Ticket Priority": "priority"
}, inplace=True)

data = data[['text', 'category', 'priority']].dropna()
data['text'] = data['text'].apply(clean_text)

# Feature extraction (TF-IDF)

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000,
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(data['text'])


# Train models for category and priority

model_category = LogisticRegression(max_iter=2000)
model_category.fit(X, data['category'])

model_priority = LogisticRegression(max_iter=2000)
model_priority.fit(X, data['priority'])

#streamlit ui

st.title("Support Ticket Classifier")
st.markdown("### AI-powered support ticket classification system")

user_input = st.text_area("Enter your issue")

if st.button("Predict"):

    if not user_input.strip():
        st.warning("Please enter an issue description")

    else:
        cleaned_input = clean_text(user_input)
        user_vec = vectorizer.transform([cleaned_input])

        # Predictions
        category = model_category.predict(user_vec)[0]
        priority = model_priority.predict(user_vec)[0]

        # Confidence scores
        cat_conf = model_category.predict_proba(user_vec).max()
        pri_conf = model_priority.predict_proba(user_vec).max()

        # Output (clean UI)
        st.success(f"Category: {category}")
        #st.caption(f"Confidence: {cat_conf:.2f}")

        st.info(f"Priority: {priority}")
        #st.caption(f"Confidence: {pri_conf:.2f}")