#!/usr/bin/env bash
# Source from Bash to select the Python interpreter, CMake, and a single visible GPU.
export PYTHON="${PYTHON:-python}"
export CMAKE="${CMAKE:-cmake}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Standard SDK installations are detected by CMake.
# export CUDAToolkit_ROOT=/usr/local/cuda
# export TENSORRT_ROOT=/opt/TensorRT
# export OpenCV_DIR=/opt/opencv/lib/cmake/opencv4
