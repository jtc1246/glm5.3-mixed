#!/bin/bash
# 本人本地使用的启动脚本, server.py 参数和路径都写死为本机配置, 其它环境按需修改 (或直接 python -u server.py 加自己的参数)
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
conda activate local_llm
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}" # 默认值是本机安装路径, 按需修改或用环境变量覆盖
set +u
source "$CANN_HOME/set_env.sh"
set -u
exec python -u server.py --port 8001 --cache-dir ../glm53_cache --sampler-rootfs ../sampler_rootfs.tar
