FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl gcc g++ python3 python3-venv python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 \
      torch torchvision && \
    pip install --no-cache-dir \
      "transformers>=5.27.0,<5.40" \
      "safetensors>=0.4.5" \
      "accelerate>=1.0.0" \
      "einops>=0.7.0" \
      pillow

COPY server/nvfp4_linear.py /app/server/nvfp4_linear.py
COPY server/wan_vae22.py /app/server/wan_vae22.py
COPY server/qi21_engine.py /app/server/qi21_engine.py
COPY server/qi21_server.py /app/server/qi21_server.py
RUN chmod 0755 /app/server/qi21_server.py

WORKDIR /work
ENV PYTHONPATH="/app/server" \
    SERVER_HOST=0.0.0.0 \
    SERVER_PORT=8195 \
    LD_LIBRARY_PATH="/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64"

EXPOSE 8195
ENTRYPOINT ["python3", "/app/server/qi21_server.py"]
