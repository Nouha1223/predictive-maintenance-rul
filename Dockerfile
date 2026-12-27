# Serves the trained model as a REST API.
# Build:  docker build -t rul-api .
# Run:    docker run -p 8000:8000 rul-api      then open http://localhost:8000/docs
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .

COPY api ./api
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
