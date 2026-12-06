# One image, two entry points: the REST API (default) and the Streamlit dashboard.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TORCH_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

# CPU-only PyTorch keeps the image small; inference runs on CPU within free-tier memory limits.
RUN pip install --no-cache-dir torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY app ./app
COPY dashboard ./dashboard
COPY .streamlit ./.streamlit
COPY models ./models
COPY results ./results

# Render clones without git-lfs pull; if models/best_model.pt is an LFS pointer, fetch the real binary.
RUN python -c "import hashlib, pathlib, urllib.request; p = pathlib.Path('models/best_model.pt'); raw = p.read_bytes(); url = 'https://media.githubusercontent.com/media/harika-2007/diabetic-retinopathy-detection/main/models/best_model.pt'; tmp = p.with_suffix('.tmp'); (urllib.request.urlretrieve(url, tmp), tmp.replace(p)) if len(raw) < 4096 and raw.startswith(b'version https://git-lfs.github.com/spec/v1') else None; assert p.stat().st_size > 1000000, f'Invalid model size: {p.stat().st_size}'; assert hashlib.sha256(p.read_bytes()).hexdigest() == 'c6e2dda9794740c1d7328eea75d69d2ca10b03a6ca7a8230ae0d41a149901545', 'Model checksum mismatch'"

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import os,urllib.request,sys; p=os.environ.get('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://localhost:{p}/health').status==200 else 1)" || exit 1

CMD ["sh", "-c", "uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
