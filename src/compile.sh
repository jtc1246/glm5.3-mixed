#!/bin/bash
set -e
set -o pipefail
cd "$(readlink -f "$(dirname "$0")")"
source ~/.bashrc
conda activate local_llm
export CANN_HOME="${CANN_HOME:-/root/ascend-npu-test/cann/ascend-toolkit/latest}"
set +u
source "$CANN_HOME/set_env.sh"
set -u
rm -rf cmake_build
cmake -S . -B cmake_build
cmake --build cmake_build -j
echo "✅ 编译完成: $(readlink -f cmake_build/libglm.so)"
