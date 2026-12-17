FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive

ARG IDEOGRAM_REPO=https://github.com/ideogram-oss/ideogram4.6.git
ARG IDEOGRAM_REF=8d4685de27e2ba222dee8c757842c923f4cbb67d

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git gcc g++ python3 python3-venv python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
      torch torchvision && \
    pip install --no-cache-dir \
      "transformers>=5.7.0,<5.40" \
      "safetensors>=0.4.5" \
      "accelerate>=1.0.0" \
      "einops>=0.7.0" \
      sentencepiece pillow "peft>=0.18.1" opencv-python-headless requests "bitsandbytes>=0.49.2"

WORKDIR /app/ideogram4.6
RUN git init -q && \
    git fetch -q --depth 1 "${IDEOGRAM_REPO}" "${IDEOGRAM_REF}" && \
    git checkout -q FETCH_HEAD && \
    pip install --no-cache-dir --no-deps -e .

COPY server/nvfp4_linear.py /app/server/nvfp4_linear.py
COPY server/ideogram_opts.py /app/server/ideogram_opts.py
COPY server/merge_magic_prompt.py /app/server/merge_magic_prompt.py
COPY server/server.py /app/server/server.py
RUN chmod 0755 /app/server/server.py /app/server/merge_magic_prompt.py

WORKDIR /work
ENV PYTHONPATH="/app/server" \
    SERVER_HOST=0.0.0.0 \
    SERVER_PORT=8000 \
    LD_LIBRARY_PATH="/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64"

EXPOSE 8000
ENTRYPOINT ["python3", "/app/server/server.py"]
