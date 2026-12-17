# Multi-stage ARM64-Build für OvisOCR3 auf DGX Spark (Blackwell sm_121):
# TensorFold (Commit 294f8936 + TensorCore-Vision-Attention-Patch) + gepinnte Bildbibliotheken
# (libjpeg-turbo 3.1.4.1 & libwebp 1.6.0, die tensorfold-native exakt verlangt).

FROM nvidia/cuda:13.0.1-devel-ubuntu24.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive

ARG TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git
ARG TENSORFOLD_COMMIT=294f893695205c007b504a6e2bf55f12f9f51161
ARG ZIG_VERSION=0.17.0
ARG LIBJPEG_TAG=3.1.4.1
ARG LIBWEBP_TAG=v1.6.0

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git xz-utils cmake ninja-build build-essential pkg-config nasm \
    && rm -rf /var/lib/apt/lists/*

# 1. Zig 0.17.0 (ARM64)
RUN ARCH="$(uname -m)" && \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-${ARCH}-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz && \
    tar -xf /tmp/zig.tar.xz -C /opt && \
    rm /tmp/zig.tar.xz
ENV PATH="/opt/zig-aarch64-linux-${ZIG_VERSION}:/opt/zig-x86_64-linux-${ZIG_VERSION}:/usr/local/cuda/bin:${PATH}"

# 2. Exakt gepinnte Bilddecoder (libjpeg-turbo 3.1.4.1, libwebp 1.6.0)
WORKDIR /src
RUN git clone --depth 1 --branch "${LIBJPEG_TAG}" https://github.com/libjpeg-turbo/libjpeg-turbo.git && \
    cmake -S libjpeg-turbo -B libjpeg-turbo/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/tf-vision \
      -DCMAKE_INSTALL_LIBDIR=lib && \
    cmake --build libjpeg-turbo/build && \
    cmake --install libjpeg-turbo/build && \
    git clone --depth 1 --branch "${LIBWEBP_TAG}" https://chromium.googlesource.com/webm/libwebp.git && \
    cmake -S libwebp -B libwebp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DBUILD_SHARED_LIBS=ON \
      -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
      -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF \
      -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF \
      -DCMAKE_INSTALL_PREFIX=/opt/tf-vision \
      -DCMAKE_INSTALL_LIBDIR=lib && \
    cmake --build libwebp/build && \
    cmake --install libwebp/build

# 3. TensorFold bauen + TensorCore Vision-Attention Patch (tf_qv_attention64_tc)
COPY bau/qwen-vision-tc-attn64.patch /tmp/qwen-vision-tc-attn64.patch
RUN git init /src/TensorFold && cd /src/TensorFold && \
    git fetch --depth 1 "${TENSORFOLD_REPO}" "${TENSORFOLD_COMMIT}" && \
    git checkout FETCH_HEAD && \
    git apply /tmp/qwen-vision-tc-attn64.patch && \
    zig build -Dgpu=sm_121 -Dnvcc=/usr/local/cuda/bin/nvcc

FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/TensorFold/zig-out/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
COPY --from=builder /opt/tf-vision/lib/libturbojpeg.so* /usr/local/lib/tf-vision/
COPY --from=builder /opt/tf-vision/lib/libwebpdecoder.so* /usr/local/lib/tf-vision/
RUN chmod 0755 /usr/local/bin/tensorfold-native && ldconfig /usr/local/lib/tf-vision

ENV LD_LIBRARY_PATH="/usr/local/lib/tf-vision:/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64" \
    DO_NOT_TRACK=1

WORKDIR /work
EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/tensorfold-native"]
