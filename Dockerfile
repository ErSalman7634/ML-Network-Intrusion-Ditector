FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN useradd --create-home --uid 10001 appuser
COPY requirements.txt .
RUN python -m pip install --upgrade pip && pip install -r requirements.txt
COPY --chown=appuser:appuser . .
USER appuser
ENTRYPOINT ["python", "ML_Network_Intrusion_Detector.py"]
CMD ["--data-dir", "/data", "--require-independent"]
