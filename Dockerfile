# CUDA runtime image for training on a GPU box or a rented server. 
# The control plane (agent) runs on the laptop; this image only needs the train extra. 
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 
 
ENV DEBIAN_FRONTEND=noninteractive \ 
    PYTHONUNBUFFERED=1 \ 
    PYTHONUTF8=1 \ 
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True 
 
RUN apt-get update && apt-get install -y --no-install-recommends \ 
        python3 python3-venv python3-pip git openssh-client ca-certificates \ 
    && rm -rf /var/lib/apt/lists/* 
 
WORKDIR /workspace 
COPY . /workspace 
RUN python3 -m venv /opt/venv \ 
    && /opt/venv/bin/pip install --upgrade pip \ 
    && /opt/venv/bin/pip install ".[train]" 
ENV PATH="/opt/venv/bin:$PATH" 
 
ENTRYPOINT ["brewery"] 
CMD ["--help"] 
