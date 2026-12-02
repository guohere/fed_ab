# Enclave-ready Flower SuperNode / FedAb screening container image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY configs ./configs
COPY src ./src

# Install CPU-compatible runtime by default; swap torch wheel index for CUDA enclaves.
RUN pip install --upgrade pip setuptools wheel && \
    pip install -e . && \
    pip install --no-deps PyTDC

# Default entrypoint exposes the fedab screening/audit CLI; override with `flower-supernode` in FL deployments.
ENTRYPOINT ["fedab"]
CMD ["--help"]
