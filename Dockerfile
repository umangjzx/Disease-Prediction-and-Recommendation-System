FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn
COPY . .
ENV HOST=0.0.0.0 PORT=5000 DB_ENABLED=0
EXPOSE 5000
# Train on first start if no saved model, then serve.
CMD ["sh", "-c", "python disease_prediction.py train && gunicorn -b 0.0.0.0:5000 disease_prediction:app"]
