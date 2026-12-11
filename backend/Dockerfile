FROM node:22-bookworm-slim AS node-runtime
FROM python:3.12-slim-trixie

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg fontconfig fonts-liberation fonts-noto-core tzdata \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 clipforge \
    && install -d -o clipforge -g clipforge /data /models

COPY --from=node-runtime /usr/local/bin/node /usr/local/bin/node

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
USER clipforge
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
