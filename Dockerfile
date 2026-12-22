FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir streamlit openai python-dotenv
COPY src/app/app.py src/app/app.py

EXPOSE 8501
CMD ["streamlit", "run", "src/app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
