# GenRecon (https://github.com/kasothaphie/GenRecon) ready to run on a rented GPU box (vast.ai):
# CUDA 12.6, Python 3.10, torch 2.6.0, flash-attn 2.7.3 and every CUDA extension GenRecon needs, prebuilt.
#
# Not in the image: model weights (fetched at run time by fetch_weights.sh: GenRecon checkpoints from TUM,
# TRELLIS from Hugging Face), DINOv3 (gated by Meta; the user supplies their own copy at
# /root/weights/dinov3-vitl16) and any scene data.
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04

# 8.0 A100, 8.6 RTX 3090/A40/A6000, 8.9 RTX 4090/L40S; +PTX lets newer GPUs (H100) JIT-compile.
ARG TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9+PTX"
ARG MAX_JOBS=4
ARG GENRECON_SHA=eaf1468118d20469d17079a4a19737297d2ef87b
ARG CUMESH_SHA=12289e1062f0603f2f0d0771b02e1395d247f26f
ARG FLEXGEMM_SHA=6dd94a859c26ee8246888502eada3dd8ad85532e
ARG UTILS3D_SHA=9a4eb15e4021b67b12c460c7057d642626897ec8

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS}

# archive.ubuntu.com and security.ubuntu.com were both unreachable on 2026-12-01 (the build and a
# vast box failed on them); Canonical's Azure mirror carries the same packages and stayed up.
# Kept in the image so apt on a rented box uses it too.
ARG UBUNTU_MIRROR=http://azure.archive.ubuntu.com/ubuntu
RUN sed -i -e "s#http://archive.ubuntu.com/ubuntu#${UBUNTU_MIRROR}#g" \
           -e "s#http://security.ubuntu.com/ubuntu#${UBUNTU_MIRROR}#g" /etc/apt/sources.list

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip python-is-python3 \
        git wget curl ca-certificates rsync tmux openssh-server build-essential ninja-build \
        libgl1 libegl1 libglib2.0-0 libgomp1 libjpeg-dev libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel \
 && pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126

# GenRecon setup.sh --basic (pillow-simd skipped: it does not build here and plain pillow works),
# plus what reconstruct_scene.py / chunked_to_glb.py import, plus the vast.ai CLI for self-stop.
RUN pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh \
        transformers==4.57.3 gradio==6.0.1 tensorboard pandas lpips zstandard kornia timm plyfile \
        open3d matplotlib scipy huggingface_hub vastai \
 && pip install "git+https://github.com/EasternJournalist/utils3d.git@${UTILS3D_SHA}"

# torch 2.6.0+cu126 wheels use the C++11 ABI (checked on a box: compiled_with_cxx11_abi() == True).
RUN pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiTRUE-cp310-cp310-linux_x86_64.whl"

RUN git clone https://github.com/kasothaphie/GenRecon.git /opt/GenRecon \
 && cd /opt/GenRecon && git checkout ${GENRECON_SHA} && git submodule update --init --recursive \
 && sed -i 's#"facebook/dinov3-vitl16-pretrain-lvd1689m"#"/root/weights/dinov3-vitl16"#' configs/pipelines/*.json

# CUDA extensions, the same set as setup.sh --nvdiffrast --nvdiffrec --cumesh --flexgemm --o-voxel.
# o-voxel goes in with --no-deps: its deps name CuMesh/FlexGEMM as git URLs, which makes pip clone them
# (and their gitlab submodules) again; both are already installed here.
RUN mkdir -p /tmp/ext && cd /tmp/ext \
 && git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git \
 && pip install ./nvdiffrast --no-build-isolation \
 && git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git \
 && pip install ./nvdiffrec --no-build-isolation \
 && git clone https://github.com/JeffreyXiang/CuMesh.git && cd CuMesh && git checkout ${CUMESH_SHA} \
 && git submodule update --init --recursive && cd .. && pip install ./CuMesh --no-build-isolation \
 && git clone https://github.com/JeffreyXiang/FlexGEMM.git && cd FlexGEMM && git checkout ${FLEXGEMM_SHA} \
 && git submodule update --init --recursive && cd .. && pip install ./FlexGEMM --no-build-isolation \
 && cp -r /opt/GenRecon/o-voxel ./o-voxel && pip install ./o-voxel --no-build-isolation --no-deps \
 && cd / && rm -rf /tmp/ext

# What vast.ai's SSH launch mode apt-installs before sshd starts; with it already here that step
# needs no network (box 63517023 never accepted SSH while it waited on apt). Installed after pip:
# it brings Debian Python packages (blinker 1.4 among them) that pip cannot uninstall. They land in
# /usr/lib/python3/dist-packages, behind pip's /usr/local copies on sys.path.
RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common sudo locales less lsb-release \
    && rm -rf /var/lib/apt/lists/*

# aria2: fetch_weights.sh downloads the TUM checkpoints over parallel ranges. Single connections to
# that server often crawl at ~0.3 MB/s (an 8 h download), while 16 ranges with slow ones dropped
# reached 115 MiB/s on 2026-12-01.
#
# No CUDA forward-compat libraries: when the host driver is older than this CUDA (555 vs 12.6's 560
# on box 63532147), the NVIDIA container hook puts /usr/local/cuda-*/compat first on the loader
# path, and on a non-datacenter GPU (RTX A6000) CUDA then fails with error 803. Without them CUDA
# 12.x runs on any 12.x driver through minor-version compatibility.
RUN apt-get update && apt-get install -y --no-install-recommends aria2 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/local/cuda-*/compat && ldconfig

COPY scripts/ /opt/genrecon-run/
RUN chmod +x /opt/genrecon-run/*.sh

LABEL org.opencontainers.image.source="https://github.com/aviadarn/genrecon-docker" \
      org.opencontainers.image.description="GenRecon with all CUDA extensions prebuilt (no weights, no data)" \
      org.opencontainers.image.licenses="MIT"

WORKDIR /opt/GenRecon
