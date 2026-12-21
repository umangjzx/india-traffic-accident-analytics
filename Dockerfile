FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000 TRAFFIC_MODEL=/models/traffic_model.joblib TRAFFIC_FACTORS=/models/traffic_factors.csv
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY trafficrisk ./trafficrisk
USER nobody
EXPOSE 8000
# mount trained artifacts (python -m trafficrisk.train) at /models
CMD ["python", "-m", "trafficrisk.api"]
