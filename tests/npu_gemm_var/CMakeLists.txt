cmake_minimum_required(VERSION 3.20)
project(npu_gemm_var LANGUAGES C CXX)
# 微基准: 合成数据对比 gemm/链路 kernel 变体, 复用 engine 的 kernel 源
set(CANN_HOME "$ENV{CANN_HOME}")
if(NOT CANN_HOME)
    message(FATAL_ERROR "❌ 需要设置环境变量 CANN_HOME")
endif()
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")
set(ASCEND_CANN_PACKAGE_PATH "${CANN_HOME}" CACHE STRING "CANN installation directory")
set(SOC_VERSION "Ascend310P3" CACHE STRING "Target Ascend SoC")
set(RUN_MODE "npu")
set(ASCEND_KERNEL_LAUNCH_ONLY ON)
include("${CANN_HOME}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
ascendc_library(bench_kernels STATIC ${CMAKE_SOURCE_DIR}/../../engine/npu/kernels_glm_npu.cpp)
add_executable(bench bench.cpp)
target_include_directories(bench PRIVATE "${CANN_HOME}/x86_64-linux/include")
target_link_directories(bench PRIVATE "${CANN_HOME}/x86_64-linux/lib64")
target_link_libraries(bench PRIVATE bench_kernels ascendcl pthread)
target_link_options(bench PRIVATE
    -Wl,-rpath,${CANN_HOME}/x86_64-linux/lib64
    -Wl,-rpath,/usr/local/Ascend/driver/lib64/driver
    -Wl,-rpath,/usr/local/Ascend/driver/lib64/common
    -Wl,-rpath-link,${CANN_HOME}/x86_64-linux/lib64
    -Wl,-rpath-link,/usr/local/Ascend/driver/lib64/driver
    -Wl,-rpath-link,/usr/local/Ascend/driver/lib64/common)
