FROM python:3.12-slim
WORKDIR /code
# CPU-only PyTorch keeps the image much smaller
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY app ./app
COPY models/best ./models/best
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
