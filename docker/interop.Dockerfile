# Pinned multi-protocol independent decoder environment for TorchSig interop verification.
# Used for FM/RDS (gr-rds, redsea) and IEEE 802.11a/g (gr-ieee802-11, tshark) verification.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    ffmpeg \
    g++ \
    git \
    gnuradio \
    gnuradio-dev \
    gr-rds \
    libboost-all-dev \
    libfmt-dev \
    libgmp-dev \
    libitpp-dev \
    libliquid-dev \
    libsndfile1-dev \
    libspdlog-dev \
    libvolk-dev \
    meson \
    ninja-build \
    nlohmann-json3-dev \
    pkg-config \
    pybind11-dev \
    python3 \
    python3-numpy \
    python3-pygccxml \
    python3-scipy \
    python3-yaml \
    sox \
    tshark \
    && rm -rf /var/lib/apt/lists/*

# Build pinned redsea (RDS decoder) from source via Meson
RUN git clone https://github.com/windytan/redsea.git /opt/redsea && \
    cd /opt/redsea && \
    git checkout b16943e17f6b954c87a70a35307691fc1bf5b735 && \
    meson setup build --buildtype=release -Dbuild_tests=false && \
    ninja -C build && \
    ninja -C build install && \
    ldconfig && \
    rm -rf /opt/redsea

# Build pinned gr-foo & gr-ieee802-11 (maint-3.10 GNU Radio OOT decoders)
RUN git clone --branch maint-3.10 https://github.com/bastibl/gr-foo.git /opt/gr-foo && \
    cd /opt/gr-foo && \
    git checkout 4c2a471b0453b9dca669b2d9dfcbfba6278741d7 && \
    cmake -S /opt/gr-foo -B /opt/gr-foo/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DENABLE_DOXYGEN=OFF && \
    cmake --build /opt/gr-foo/build && \
    cmake --install /opt/gr-foo/build && \
    ldconfig && \
    rm -rf /opt/gr-foo

RUN git clone --branch maint-3.10 https://github.com/bastibl/gr-ieee802-11.git /opt/gr-ieee802-11 && \
    cd /opt/gr-ieee802-11 && \
    git checkout ad0598e4a874f4b8e1f391a1e0323e80df2b34ff && \
    cmake -S /opt/gr-ieee802-11 -B /opt/gr-ieee802-11/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DENABLE_DOXYGEN=OFF && \
    cmake --build /opt/gr-ieee802-11/build && \
    cmake --install /opt/gr-ieee802-11/build && \
    ldconfig && \
    rm -rf /opt/gr-ieee802-11

RUN apt-get update && apt-get install -y --no-install-recommends \
        dump1090-mutability \
        gnss-sdr \
        python3-pip \
        rtl-433 && \
    pip3 install --no-cache-dir --break-system-packages pyais && \
    rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages py3gpp==0.6.0 && \
    git clone https://github.com/tapparelj/gr-lora_sdr.git /opt/gr-lora_sdr && \
    cd /opt/gr-lora_sdr && \
    git checkout 862746dd1cf635c9c8a4bfbaa2c3a0ec3a5306c9 && \
    cmake -S /opt/gr-lora_sdr -B /opt/gr-lora_sdr/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local && \
    cmake --build /opt/gr-lora_sdr/build && \
    cmake --install /opt/gr-lora_sdr/build && \
    cd /tmp && \
    rm -rf /opt/gr-lora_sdr && \
    git clone https://github.com/muccc/gr-iridium.git /opt/gr-iridium && \
    cd /opt/gr-iridium && \
    git checkout a09b2546194a644bc756c6f25589ba8869c45433 && \
    cmake -S /opt/gr-iridium -B /opt/gr-iridium/build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local && \
    cmake --build /opt/gr-iridium/build && \
    cmake --install /opt/gr-iridium/build && \
    cd /tmp && \
    rm -rf /opt/gr-iridium && \
    git clone https://github.com/muccc/iridium-toolkit.git /opt/iridium-toolkit && \
    cd /opt/iridium-toolkit && \
    git checkout f32730ffb1efcf0f1a543602dafd38246d356016 && \
    ldconfig

ENV PYTHONPATH="/usr/local/lib/python3/dist-packages:/usr/local/lib/python3.12/dist-packages:/usr/local/lib/python3.12/site-packages:/opt/iridium-toolkit"

WORKDIR /workspace
CMD ["python3", "--version"]
