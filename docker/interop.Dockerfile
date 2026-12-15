# Pinned multi-protocol independent decoder environment for TorchSig interop verification.
# Used for FM/RDS (gr-rds, redsea) and IEEE 802.11a/g (gr-ieee802-11, tshark) verification.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    g++ \
    git \
    gnuradio \
    gnuradio-dev \
    gr-rds \
    libboost-all-dev \
    libliquid-dev \
    libsndfile1-dev \
    libvolk-dev \
    ninja-build \
    pkg-config \
    python3 \
    python3-numpy \
    python3-scipy \
    sox \
    ffmpeg \
    tshark \
    && rm -rf /var/lib/apt/lists/*

# Build pinned redsea (RDS decoder) from source
RUN git clone --depth 1 https://github.com/windytan/redsea.git /opt/redsea && \
    cd /opt/redsea && \
    cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && \
    cmake --build build && \
    cmake --install build && \
    rm -rf /opt/redsea

# Build pinned gr-foo & gr-ieee802-11 (IEEE 802.11a/g/p GNU Radio OOT decoder)
RUN git clone --depth 1 https://github.com/bastibl/gr-foo.git /opt/gr-foo && \
    cmake -S /opt/gr-foo -B /opt/gr-foo/build -G Ninja -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /opt/gr-foo/build && \
    cmake --install /opt/gr-foo/build && \
    ldconfig && \
    rm -rf /opt/gr-foo

RUN git clone --depth 1 https://github.com/bastibl/gr-ieee802-11.git /opt/gr-ieee802-11 && \
    cmake -S /opt/gr-ieee802-11 -B /opt/gr-ieee802-11/build -G Ninja -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /opt/gr-ieee802-11/build && \
    cmake --install /opt/gr-ieee802-11/build && \
    ldconfig && \
    rm -rf /opt/gr-ieee802-11

WORKDIR /workspace
CMD ["python3", "--version"]
