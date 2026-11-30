# Isolated runtime for generated experiment code.
# Build: docker build -t scidiscovery-sandbox:latest sandbox/
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg

RUN pip install --no-cache-dir \
        numpy==1.26.4 pandas==2.2.3 scipy==1.13.1 scikit-learn==1.5.2 matplotlib==3.9.2 \
    && pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu \
    && rm -rf /root/.cache

# Pre-warm matplotlib font cache so the read-only runtime does not need to write it
RUN python -c "import matplotlib.pyplot as plt; plt.figure(); plt.close()"

RUN mkdir -p /workspace/code /workspace/output && chown -R 65534:65534 /workspace/output
WORKDIR /workspace/output
USER 65534:65534
CMD ["python", "/workspace/code/experiment.py"]
