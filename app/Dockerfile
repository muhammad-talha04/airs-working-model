FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=8501
# The hosted service runs the API behind the showcase page. For the Streamlit app locally: python -m streamlit run streamlit_app.py
CMD uvicorn api:app --host 0.0.0.0 --port $PORT
