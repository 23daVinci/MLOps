FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first: this layer stays cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY train.py .

# Non-root user. /models is created here and owned by it, so an empty named
# volume mounted at /models inherits this ownership on first use.
RUN useradd --uid 10001 --create-home appuser \
    && mkdir /models && chown appuser /models
USER appuser

CMD ["python", "train.py"]
