cmake_minimum_required(VERSION 3.18)
project(yolo_rfdetr_prunetrt LANGUAGES CXX)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS "${TENSORRT_ROOT}" ENV TENSORRT_ROOT
    PATH_SUFFIXES include include/x86_64-linux-gnu REQUIRED)
find_library(TENSORRT_LIBRARY NAMES nvinfer libnvinfer.so.10
    HINTS "${TENSORRT_ROOT}" ENV TENSORRT_ROOT
    PATH_SUFFIXES lib lib64 lib/x86_64-linux-gnu REQUIRED)

add_executable(yolo_trt src/main.cpp)
set_target_properties(yolo_trt PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(yolo_trt PRIVATE include)
target_include_directories(yolo_trt SYSTEM PRIVATE "${TENSORRT_INCLUDE_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_trt PRIVATE CUDA::cudart "${TENSORRT_LIBRARY}" ${OpenCV_LIBS})
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(yolo_trt PRIVATE -Wall -Wextra -Wpedantic)
endif()
