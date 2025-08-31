#SREAMLIT
import streamlit as st
from predict import predict_message
st.title("Spam message detector")
user_input=st.text_area("enter the message to check:")
if st.button("Predict"):
    result=predict_message(user_input)
    st.write(f"### Result: {result}")
