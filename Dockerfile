# Serves the fine-tuned model with Flask + gunicorn on port 8000.
# Build after training (the model folder is copied into the image):
#   docker build --build-arg MODEL_PATH=models/finbert -t financial-sentiment .
#   docker run -p 8000:8000 financial-sentiment
FROM python:3.11-slim

WORKDIR /app
COPY app/requirements.txt app/requirements.txt
# CPU-only PyTorch keeps the image much smaller (works on Intel and Apple Silicon)
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r app/requirements.txt

ARG MODEL_PATH=models/finbert
COPY src/ src/
COPY app/ app/
COPY ${MODEL_PATH}/ model/
ENV MODEL_DIR=/app/model

EXPOSE 8000
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--timeout", "120", "app.app:create_app()"]
