FROM python:3.11-slim
WORKDIR /srv
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy pandas fastapi uvicorn httpx
COPY app app
COPY src src
COPY checkpoints checkpoints
COPY data/processed/scaler.json data/processed/scaler.json
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
