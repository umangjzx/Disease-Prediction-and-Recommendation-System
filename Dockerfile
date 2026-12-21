FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV HOST=0.0.0.0 PORT=5000 DB_ENABLED=0
# Train at build time so the container starts instantly.
RUN python disease_prediction.py train
EXPOSE 5000
CMD ["uvicorn", "disease_prediction:app", "--host", "0.0.0.0", "--port", "5000"]
