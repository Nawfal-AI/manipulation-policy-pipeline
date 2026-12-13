# Policy inference server (serve.py). Multi-stage: build tools never reach the final image.
# CPU build by default; for a GPU image pass --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

FROM python:3.13-slim AS builder
ARG TORCH_INDEX_URL
WORKDIR /build
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --target=/build/deps --extra-index-url ${TORCH_INDEX_URL} -r requirements-serve.txt

FROM python:3.13-slim
WORKDIR /app
COPY --from=builder /build/deps /usr/local/lib/python3.11/site-packages
COPY models.py serve.py ./
# Deliberately NOT copying checkpoints/: weights are mounted at runtime (volume, PVC or
# ConfigMap - see k8s/helm), so a new training run does not require rebuilding the image.

# Run as a fixed non-root UID so Kubernetes can enforce runAsNonRoot.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001

ENV CHECKPOINT_PATH=/app/checkpoints/bc_policy.pt \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["python", "-m", "uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
