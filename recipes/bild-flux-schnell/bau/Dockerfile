# ComfyUI für linux/arm64 mit CUDA 13.0 (DGX Spark, GB10). Gebaut auf dem Gerät von start.sh, Schritte in BAUEN.md.
# Kontext: ein Ordner mit ComfyUI am festen Commit unter ComfyUI/ und daneben anforderungen.txt aus diesem Ordner.
# Basis per Digest; alle Python-Pakete per SHA-256 (pip --require-hashes, nur Räder).
ARG BASIS=nvidia/cuda@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1
FROM ${BASIS}

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# Python 3.12 aus Ubuntu 24.04. Die Paketquellen von Ubuntu sind signiert, ihre Versionen aber nicht festgeschrieben.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-venv ca-certificates libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY anforderungen.txt /opt/anforderungen.txt
RUN python3.12 -m venv /opt/venv \
 && /opt/venv/bin/pip install --require-hashes --no-deps --only-binary=:all: \
      --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu130 \
      -r /opt/anforderungen.txt

COPY ComfyUI /opt/ComfyUI
RUN rm -rf /opt/ComfyUI/.git

ENV PATH=/opt/venv/bin:$PATH HOME=/work
WORKDIR /opt/ComfyUI
EXPOSE 8188
ENTRYPOINT ["python3", "/opt/ComfyUI/main.py"]
