import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
import pandas as pd
import numpy as np

# --- Load CSV and tokenizer ---
df = pd.read_csv('tmdb_5000_movies.csv', on_bad_lines='skip')
titles = df['original_title'].dropna().tolist()

tokenizer = Tokenizer()
tokenizer.fit_on_texts(titles)
total_words = len(tokenizer.word_index) + 1

# --- Load saved model ---
model = load_model('model.h5')

# --- Calculate max sequence length ---
input_sequences = []
for title in titles:
    token_list = tokenizer.texts_to_sequences([title])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)
max_sequence_len = max([len(seq) for seq in input_sequences])

# --- Function to predict next words ---
def predict_next_words(seed_text, next_words=1):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
        predicted = model.predict(token_list, verbose=0)
        predicted_word_index = np.argmax(predicted, axis=1)[0]
        output_word = ''
        for word, index in tokenizer.word_index.items():
            if index == predicted_word_index:
                output_word = word
                break
        seed_text += ' ' + output_word
    return seed_text

# --- Streamlit UI ---
st.set_page_config(page_title="Next Word Prediction", page_icon="🎬")
st.title("🎬 Movie Title Next Word Predictor")
st.write("Type the beginning of a movie title, and the model will predict the next words!")

seed_text = st.text_input("Enter movie title seed text:", "The Avengers")
next_words = st.slider("Select number of words to predict:", 1, 5, 3)

if st.button("Predict"):
    if seed_text.strip() == "":
        st.warning("Please enter some text!")
    else:
        predicted_text = predict_next_words(seed_text, next_words)
        st.success(f"Predicted Text: {predicted_text}")

st.markdown("---")
st.write("Powered by LSTM model & TensorFlow")
