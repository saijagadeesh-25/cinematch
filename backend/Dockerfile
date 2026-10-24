FROM python:3.11-slim

# the query embedding model must be the one the search index was built with (params.yaml
# search.model); it is downloaded at build time so the container never needs the internet
ARG SEARCH_MODEL=BAAI/bge-small-en-v1.5

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    SEARCH_MODEL=${SEARCH_MODEL}

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt && useradd --uid 1000 --create-home cinematch
RUN python -c "from fastembed import TextEmbedding; \
TextEmbedding('${SEARCH_MODEL}', cache_dir='/opt/fastembed')" \
    && chmod -R a+rwX /opt/fastembed
COPY app ./app

USER 1000
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
