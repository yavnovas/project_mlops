FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    MODEL_PATH=/artifacts/model.pkl

COPY requirements-model.txt requirements-train.txt ./
RUN python -m pip install --no-cache-dir -r requirements-train.txt

COPY train.py .
CMD ["python", "train.py"]
