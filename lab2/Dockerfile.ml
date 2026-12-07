FROM python:3.14-slim

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY fiber ./fiber
COPY ml_common ./ml_common

ENV APP_PORT=8082 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4
EXPOSE 8082
# Drop-in ml-compat. Torch в этот образ не ставится: ens_gen2 без весов и torch отвечает 503.
# Полный CPU-образ — Dockerfile.ml-runner. fiber/api.py в образы не входит (корневой .dockerignore);
# локальный запуск fiber.api:app из репозитория работает как раньше.
CMD ["uvicorn", "ml_common.service.app:app", "--host", "0.0.0.0", "--port", "8082", "--workers", "1"]
