FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# compile the DTW once at build time (numba cache), so the first request is fast
RUN python -c "import numpy as np; from airs_app import model as M; M.distance(np.zeros((3,21)), np.zeros((4,21)), np.ones(21))"
ENV PORT=8501
# The hosted service runs the API behind the showcase page. For the Streamlit app locally: python -m streamlit run streamlit_app.py
CMD uvicorn api:app --host 0.0.0.0 --port $PORT
