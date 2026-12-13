import os

import streamlit as st
from openai import OpenAI

MODEL_NAME = os.getenv("MODEL_NAME", "models/merged_model")
client = OpenAI(
    base_url=os.getenv("VLLM_URL", "http://localhost:8000/v1"),
    api_key="EMPTY",
)

st.title("NexaShop Customer Support")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("How can we help?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_area = st.empty()
        response = ""
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=st.session_state.messages,
            stream=True,
        )
        for chunk in stream:
            response += chunk.choices[0].delta.content or ""
            response_area.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
