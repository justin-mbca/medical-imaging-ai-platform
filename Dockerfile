"""Dockerfile for medical imaging AI platform."""

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY medical_imaging_ai/ ./medical_imaging_ai/

# Create data directories
RUN mkdir -p /app/data/raw /app/data/processed /app/data/metadata
RUN mkdir -p /app/models/registry /app/logs

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV ENVIRONMENT=production
ENV AUDIT_LOG_PATH=/app/logs/audit.log

# Default command
CMD ["python", "medical_imaging_ai/main.py"]
