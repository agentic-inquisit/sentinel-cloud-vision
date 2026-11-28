# One image for user_app, admin_app and the migrate job.
# Build from the repo root:  docker build -f serving/Dockerfile -t sentinel-serving .
#   APP=user_app | admin_app   selects the app (default user_app)
#   PORT                       set by Cloud Run (8080); compose sets 8000 / 8002
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP=user_app

WORKDIR /app
COPY serving/requirements.txt serving/requirements.txt
RUN pip install -r serving/requirements.txt

COPY models.py ./
COPY migrations/ migrations/
COPY edge/__init__.py edge/preprocess.py edge/
COPY serving/ serving/

RUN useradd --uid 10001 --no-create-home app
USER app

EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn serving.${APP}:create_app --factory --host 0.0.0.0 --port ${PORT:-8080}"]
