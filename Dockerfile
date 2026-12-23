# Container image for the Streamlit UI. Used by Railway / Render / any
# Docker host. Local CLI usage (python -m pipelines.runner) still works
# the same way outside the container.

FROM python:3.11-slim

# System deps RDKit needs at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libsm6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so source changes don't bust the layer cache.
COPY requirements.txt .
# CPU-only torch from the PyTorch index (smaller image than the default
# CUDA build, which is ~2 GB). Other deps from PyPI.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    -r requirements.txt

COPY . .

# Railway / Render inject $PORT; default to 8501 for local docker run.
ENV PORT=8501

# Pool sizing is left to pipelines/workers.py, which reads the cgroup
# CPU quota and memory limit. Verified on Railway, where it reports:
#
#   host_cpus=48  cgroup_cpu_quota=8.0  cgroup_memory=7629MB  usable_cpus=8
#
# Note host_cpus=48 against a quota of 8: a bare multiprocessing.Pool()
# asks os.cpu_count() and would spawn 48 torch+RDKit+PoseBusters workers
# into an 8-vCPU container, which is what killed the server with
# "RuntimeError: can't start new thread".
#
# MOL_PIPELINE_WORKERS raises or lowers the default worker ceiling
# (MAX_WORKERS, 8) on a host where detection is wrong or a node is
# bigger. It is a ceiling only: the CPU quota, the memory budget and the
# task count still apply, so a high value cannot start workers that do
# not fit. The "[workers]" line logged at startup shows what was found.
EXPOSE 8501

# --server.address=0.0.0.0 so the host can reach us; --server.headless=true
# so streamlit doesn't try to open a browser.
CMD streamlit run app.py \
    --server.port=${PORT} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=true \
    --server.maxUploadSize=10000
