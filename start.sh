#!/bin/bash
# 启动 OpenAI 兼容服务 (参数透传给 server.py, 比如 --port 8000 --cache-dir /path/to/cache)
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
conda activate local_llm
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}"
set +u
source "$CANN_HOME/set_env.sh"
set -u
exec python -u server.py --port 8001 --cache-dir ../glm53_cache --sampler-rootfs ../sampler_rootfs.tar
