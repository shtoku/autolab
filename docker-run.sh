#!/bin/bash

docker rm -f autolab 2>/dev/null || true

docker run -d \
  --name autolab \
  --restart unless-stopped \
  --gpus all \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$(pwd)":/workspace \
  -w /workspace \
  -e LLAMA_BASE_URL="http://127.0.0.1:8080" \
  -e STRATA_BASE_URL="http://127.0.0.1:8080" \
  -e INNER_STEPS="10" \
  -e META_GENERATIONS="10" \
  autolab \
  tail -f /dev/null