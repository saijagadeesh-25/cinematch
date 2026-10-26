# One image for both the MLflow tracking server and `mlflow models serve`.
# Contains only what the pyfunc model needs at inference time (numpy, pandas, cryptography)
# - no Spark. The decryption key is NOT in the image: compose mounts it as a secret.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/tmp \
    MLFLOW_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=true

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --uid 1000 --create-home cinematch

WORKDIR /mlflow
USER 1000
EXPOSE 5000 5001
