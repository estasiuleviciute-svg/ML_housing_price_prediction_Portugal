# syntax=docker/dockerfile:1

FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (better Docker layer caching -- only reinstalls
# if requirements.txt changes, not on every code edit)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and the trained model
COPY preprocessing.py .
COPY app.py .
COPY models/ ./models/

# Cloud Run injects the PORT environment variable; default to 8080 locally
ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
