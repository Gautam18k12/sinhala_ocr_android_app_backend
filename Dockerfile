
# Base image with Python
FROM python:3.9-slim

ENV PYTHONPATH=/app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    tesseract-ocr-sin \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    poppler-utils \
    && apt-get clean

# Set work directory
WORKDIR /app

# Copy code
COPY . .

# Upgrade pip and install PyTorch CPU wheels
RUN pip install --upgrade pip
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install OpenCV
RUN pip install opencv-python==4.9.0.80
# RUN pip install opencv-python-headless==4.9.0.80  # for headless option if needed

# Install other Python dependencies
RUN pip install -r requirements.txt

# Add entrypoint for Django-specific setup
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Expose Django default port
EXPOSE 8000

# Entrypoint
ENTRYPOINT ["/entrypoint.sh"]
