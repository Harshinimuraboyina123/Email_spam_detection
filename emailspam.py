# app.py

# Step 1: Import required libraries
import streamlit as st
import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# Step 2: Preprocessing function for cleaning text
def preprocess_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'\d+', '', text)  # remove numbers
    text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
    text = text.strip()  # remove spaces
    return text

# Step 3: Load dataset and train model
@st.cache_data
def load_model():
    # Load your dataset
    df = pd.read_csv('/home/harshini/Downloads/spam.csv', encoding='latin-1')
    
    # Keep only the required columns
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    
    # Encode labels (ham=0, spam=1)
    le = LabelEncoder()
    df['label_encoded'] = le.fit_transform(df['label'])
    
    # Preprocess messages
    df['clean_message'] = df['message'].apply(preprocess_text)
    
    # TF-IDF feature extraction
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(df['clean_message']).toarray()
    y = df['label_encoded']
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    return model, tfidf, le

# Step 4: Load trained model
model, tfidf, le = load_model()

# Step 5: Streamlit UI
st.title("📧 Spam Email Detection App")
st.write("Enter a message below and find out if it's **Spam 🚨** or **Not Spam ✅**")

# Input box
user_input = st.text_area("✍️ Type your email/message here:")

if st.button("🔍 Check Message"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message before checking.")
    else:
        # Preprocess user input
        clean_input = preprocess_text(user_input)
        vectorized_input = tfidf.transform([clean_input]).toarray()
        
        # Prediction
        prediction = model.predict(vectorized_input)[0]
        
        if prediction == 1:
            st.error("🚨 This looks like **SPAM!**")
        else:
            st.success("✅ This message is **NOT SPAM**")

# Step 6: Footer
st.markdown("---")
st.caption("Built with ❤️ using Streamlit, Scikit-learn, and Python")