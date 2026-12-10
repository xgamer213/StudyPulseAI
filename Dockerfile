FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PATH="/home/user/.local/bin:$PATH"

RUN useradd -m -u 1000 user && mkdir -p /app /app/data /home/user/.cache/huggingface

WORKDIR /app

COPY requirements.txt requirements-local.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-local.txt

COPY backend ./backend
COPY frontend ./frontend

RUN chown -R user:user /app /home/user

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
