FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    HOST=0.0.0.0

WORKDIR /app

# Install system build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and models
COPY configs/ ./configs/
COPY data/ ./data/
COPY src/ ./src/
COPY models/ ./models/
COPY reports/ ./reports/
COPY params.yaml .

EXPOSE 8000

CMD ["uvicorn", "src.engagement.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
