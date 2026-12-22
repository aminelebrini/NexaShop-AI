# NexaShop-AI

## Run the Streamlit chat UI with Ollama

The chat UI uses Ollama's OpenAI-compatible API. Make sure Ollama is running
and the model you want to chat with is available locally.

Set these values in `.env`:

```env
LLM_API_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=tawsiltech-qwen:latest
```

`LLM_API_URL` can be the Ollama OpenAI-compatible base URL (`/v1`) or the full
chat completions URL (`/v1/chat/completions`).

Install the dependencies and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run src/app/app.py
```

Then open `http://localhost:8501`.

On Linux, you can also start the UI with Docker Compose:

```bash
docker compose up --build
```

The Compose service uses host networking to connect to Ollama on the host.
