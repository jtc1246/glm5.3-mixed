#!/bin/bash
# hf_mirror_cuda.py 启动脚本: 用同目录下入库的 libggml-base.so (与量化本地权重时逐字节相同), 其余参数原样透传
set -e
set -o pipefail
DIR="$(readlink -f "$(dirname "$0")")"
exec python3 -u "$DIR/hf_mirror_cuda.py" --ggml "$DIR/libggml-base.so" "$@"
