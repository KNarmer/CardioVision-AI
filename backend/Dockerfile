# Backend image (CPU). Build the frontend first (`make build`) to serve it from here too.
FROM python:3.12-slim
WORKDIR /srv/cardiovision
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend backend
COPY frontend/dist frontend/dist
ENV CARDIOVISION_DATA_DIR=/data CARDIOVISION_MODELS_DIR=/models
VOLUME ["/data", "/models"]
EXPOSE 8000
WORKDIR /srv/cardiovision/backend
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
