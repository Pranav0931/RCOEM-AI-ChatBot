# Use a lightweight official Python runtime as a parent image
FROM python:3.10-slim

# Set environment variables to optimize Python execution in containers
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8501

# Set working directory inside the container
WORKDIR /app

# Install basic build tools (needed by some deep learning libraries on build)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements.txt to leverage Docker layer caching
COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy all project files into the container
COPY . .

# Create directory structure for saved models if not exists
RUN mkdir -p model/fine_tuned_distilgpt2

# Expose the default Streamlit web port
EXPOSE 8501

# Add standard health check to monitor container status
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
  CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Execute Streamlit on container startup
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
