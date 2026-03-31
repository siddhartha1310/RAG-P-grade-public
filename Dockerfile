# Use the official Python 3.14 slim image
FROM python:3.14-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set the working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file and install Python dependencies
COPY requirements.prod.txt .
RUN pip install --no-cache-dir -r requirements.prod.txt

# Copy the rest of the application code
COPY src/ /app/src/
COPY docs/sample_policy.txt /app/docs/sample_policy.txt

# Create a placeholder for the ChromaDB persistence directory
RUN mkdir -p /app/chroma_db

# Default command (can be overridden by docker-compose)
CMD ["python", "src/generator.py"]
