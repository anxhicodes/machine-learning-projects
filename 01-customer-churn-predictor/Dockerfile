FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    CHURN_MODEL_NAME=hist_gradient_boosting \
    CHURN_MAX_BATCH_SIZE=1000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY examples ./examples
COPY src ./src

RUN mkdir -p /app/artifacts /app/reports \
    && useradd --create-home --shell /sbin/nologin appuser \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["sh", "-c", "if [ ! -f /app/artifacts/churn_model.joblib ]; then python -m churn_predictor train --data examples/customer_churn_sample.csv --model ${CHURN_MODEL_NAME} --optimize-threshold --artifact-out /app/artifacts/churn_model.joblib --report-json /app/reports/evaluation.json --report-md /app/reports/evaluation.md; fi && python -m churn_predictor serve --artifact /app/artifacts/churn_model.joblib --host 0.0.0.0 --port 8000 --max-batch-size ${CHURN_MAX_BATCH_SIZE}"]
