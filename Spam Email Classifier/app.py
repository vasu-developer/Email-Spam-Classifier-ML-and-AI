import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
@st.cache_data
def load_data():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    df['label_num'] = df.label.map({'ham':0, 'spam':1})
    return df

df = load_data()

# Train model
@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label_num'], test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    return model, vectorizer

model, vectorizer = train_model()

# Streamlit UI
st.title("📧 Spam Email Classifier")
st.write("Enter a message below and find out if it's spam or ham!")

user_input = st.text_area("Type your message here:")

if st.button("Predict"):
    if user_input.strip() != "":
        input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(input_tfidf)[0]
        label = "🚨 Spam" if prediction == 1 else "✅ Ham (Not Spam)"
        st.success(f"Prediction: {label}")
    else:
        st.warning("Please enter a message before predicting.")

st.write("---")
st.write("This app uses a Naive Bayes classifier trained on the SMS Spam dataset.")
st.write("Developed with ❤️ using Streamlit by Vasudev Verma.")
    