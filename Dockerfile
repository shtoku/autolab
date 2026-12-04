FROM pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel

WORKDIR /workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --break-system-packages langgraph httpx

RUN curl -fsSL https://opencode.ai/install | bash
ENV PATH="/root/.local/bin:/root/.opencode/bin:${PATH}"

RUN git config --global user.email "research-bot@local" && \
    git config --global user.name "MetaResearchBot" && \
    git config --global --add safe.directory /workspace

CMD ["bash"]