FROM nvidia/cuda:13.0.1-devel-ubuntu24.04 AS build
ENV DEBIAN_FRONTEND=noninteractive

ARG TENSORFOLD_REPO=https://github.com/lailab-laihub/TensorFold.git
ARG TENSORFOLD_REF=d51c958b72a74fc1fc37f00c7727168d0a298c0f
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256=""

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git xz-utils gcc g++ \
    && rm -rf /var/lib/apt/lists/*

RUN arch=$(uname -m) && \
    curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-${arch}-linux-${ZIG_VERSION}.tar.xz" -o /tmp/zig.tar.xz && \
    if [ -n "${ZIG_SHA256}" ]; then echo "${ZIG_SHA256}  /tmp/zig.tar.xz" | sha256sum -c -; fi && \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm -f /tmp/zig.tar.xz

WORKDIR /src/tensorfold
RUN git init -q && git fetch -q --depth 1 "${TENSORFOLD_REPO}" "${TENSORFOLD_REF}" && git checkout -q FETCH_HEAD

ENV PATH="/opt/zig:/usr/local/cuda/bin:${PATH}"
ENV NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++"
RUN zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast -j8

FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /src/tensorfold/zig-out/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
RUN chmod 0755 /usr/local/bin/tensorfold-native

WORKDIR /work
ENV LD_LIBRARY_PATH=/usr/local/cuda/targets/sbsa-linux/lib:/usr/local/cuda/lib64

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/tensorfold-native"]
