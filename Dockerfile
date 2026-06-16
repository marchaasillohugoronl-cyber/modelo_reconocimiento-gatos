FROM python:3.12-slim

WORKDIR /app

# Dependencias del sistema mínimas para TF + OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
      libglib2.0-0 libgl1 && \
    rm -rf /var/lib/apt/lists/*

# Dependencias Python
COPY requirements.docker.txt .
RUN pip install --no-cache-dir -r requirements.docker.txt

# Código y modelo
COPY modelo/   modelo/
COPY web/      web/

EXPOSE 5000

ENV TF_CPP_MIN_LOG_LEVEL=2

# 1 worker (el modelo no es thread-safe sin lock)
CMD ["gunicorn", \
     "--workers=1", \
     "--threads=4", \
     "--bind=0.0.0.0:5000", \
     "--timeout=120", \
     "--chdir=web", \
     "app:app"]
