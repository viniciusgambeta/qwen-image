# Qwen Image Edit - Docker Image
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install PyTorch with CUDA support
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
RUN pip3 install -r requirements.txt

# Copy application code
COPY app.py .

# Expose port
EXPOSE 7860

# Default command
CMD ["python3", "app.py", "--host", "0.0.0.0", "--port", "7860"]
