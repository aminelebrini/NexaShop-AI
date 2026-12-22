import os

import streamlit as st
from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, OpenAI

load_dotenv()

MODEL_NAME = os.getenv("LLM_MODEL") or os.getenv("MODEL_NAME", "")
API_URL = os.getenv("LLM_API_URL") or os.getenv(
    "VLLM_URL", "http://localhost:11434/v1"
)
API_URL = API_URL.rstrip("/")
if API_URL.endswith("/chat/completions"):
    API_URL = API_URL.removesuffix("/chat/completions")

client = OpenAI(
    base_url=API_URL,
    api_key=os.getenv("LLM_API_KEY") or "ollama",
)

st.title("NexaShop Customer Support")
st.caption("Ask us anything about NexaShop.")

if not MODEL_NAME:
    st.warning("Set LLM_MODEL in your .env file to the name of your Ollama model.")

if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("Clear conversation"):
    st.session_state.messages = []
    st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("How can we help?", disabled=not MODEL_NAME):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response_area = st.empty()
        response = ""
        try:
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=st.session_state.messages,
                stream=True,
            )
            for chunk in stream:
                response += chunk.choices[0].delta.content or ""
                response_area.markdown(response)
        except (APIConnectionError, APIStatusError) as error:
            st.error(
                "Could not reach the chat model. Check that Ollama is running "
                f"and LLM_API_URL is correct. Details: {error}"
            )

    if response:
        st.session_state.messages.append({"role": "assistant", "content": response})
