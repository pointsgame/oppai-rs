# Image for running zero-train self-play training on NVIDIA GPUs, e.g. on vast.ai.
#
# Devel, not runtime: CubeCL compiles kernels with NVRTC at run time and needs
# the CUDA headers from /usr/local/cuda/include. The CUDA version also limits
# the hosts it runs on: their driver has to support it.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git build-essential pkg-config cmake zstd tmux nano \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable

# Training has to run from here or below, so that burn.toml is picked up.
WORKDIR /opt/oppai-rs
COPY . .
RUN cargo build --release -p oppai-zero-train \
      --no-default-features --features dsu,unsafe,cuda \
    && cp target/release/oppai-zero-train /usr/local/bin/ \
    && rm -rf target /opt/cargo/registry /opt/cargo/git \
    # The training scripts locate the repo with `git rev-parse --show-toplevel`.
    && git init -q

# synchronous_loop.sh and carry_games.sh pick the binary up from here.
ENV BIN=/usr/local/bin/oppai-zero-train
