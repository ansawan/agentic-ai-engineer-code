# Build from the repository root:  docker build -f ch48_deploy/Dockerfile -t handbook-api .
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY common ./common
COPY ch25_rag ./ch25_rag
COPY ch48_deploy ./ch48_deploy
EXPOSE 8000
CMD ["uvicorn", "ch48_deploy.main:app", "--host", "0.0.0.0", "--port", "8000"]
