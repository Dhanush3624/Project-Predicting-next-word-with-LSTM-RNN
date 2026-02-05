import pickle
import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# load the model
model = load_model("next_word_lstm.h5")

#load the tokenizer
with open('tokenizer.pickel','rb') as handle:
    tokenizer = pickle.load(handle)


# function to predict the next word
def predict_next_word(model,tokeniser,text,max_sequence_len):
    token_list = tokeniser.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):]
    token_list = pad_sequences([token_list],max_sequence_len-1,padding='pre')
    predicted = model.predict(token_list,verbose=0)
    predict_word_index = np.argmax(predicted,axis = 1)
    for word,index in tokeniser.word_index.items():
        if index == predict_word_index:
            return word
    return None

#streamlit app

st.title("Next_word_prediction")
input_text = st.text_input("enter the text")
if st.button("predict"):
    max_sequence_len = model.input_shape[1]+1
    next_word = predict_next_word(model,tokenizer,input_text,max_sequence_len)
    st.write(f"next word:{next_word}")