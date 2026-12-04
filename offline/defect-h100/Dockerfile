# Optional manual build recipe; never auto-starts a scheduler.
FROM nvidia/cuda:12.9.1-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends python3.12 python3.12-venv ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/traxis
ENV PATH="/opt/traxis/bin:${PATH}"
COPY offline/defect-h100/requirements.txt /tmp/traxis-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/traxis-requirements.txt
WORKDIR /workspace/TRAXIS
COPY . /workspace/TRAXIS
CMD ["bash"]
