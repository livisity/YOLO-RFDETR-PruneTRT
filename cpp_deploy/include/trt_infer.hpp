#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include "deployment_meta.hpp"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace yolo {

inline void cudaCheck(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

inline std::size_t deviceUsedBytes() {
    std::size_t free{}, total{};
    cudaCheck(cudaMemGetInfo(&free, &total), "sample device memory");
    return total - free;
}

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "TensorRT " << message << '\n';
        }
    }
};

class CudaStream {
public:
    CudaStream() { cudaCheck(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create CUDA stream"); }
    ~CudaStream() { cudaStreamDestroy(value); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    cudaStream_t value{};
};

class CudaEvent {
public:
    CudaEvent() { cudaCheck(cudaEventCreate(&value), "create CUDA event"); }
    ~CudaEvent() { cudaEventDestroy(value); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    cudaEvent_t value{};
};

class CudaBuffer {
public:
    explicit CudaBuffer(bool pinned) : pinned_(pinned) {}
    ~CudaBuffer() {
        if (data) {
            pinned_ ? cudaFreeHost(data) : cudaFree(data);
        }
    }
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    void allocate(std::size_t elements) {
        bytes = sizeof(float) * elements;
        void* address{};
        const auto result = pinned_ ? cudaMallocHost(&address, bytes) : cudaMalloc(&address, bytes);
        cudaCheck(result, pinned_ ? "allocate pinned memory" : "allocate device memory");
        data = static_cast<float*>(address);
    }

    float* data{};
    std::size_t bytes{};

private:
    bool pinned_;
};

struct TransferTimes {
    float h2d;
    float engine;
    float d2h;
};

class TrtDetector {
public:
    TrtDetector(const std::string& path, Head head, const std::string& metadata = {}, bool probeMemory = false)
        : head_(head), meta_(engineMetadata(path, head, metadata)) {
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            throw std::runtime_error("Could not open TensorRT engine " + path);
        }
        const std::vector<char> bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) {
            throw std::runtime_error("Could not create TensorRT runtime");
        }
        engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (probeMemory) loadedBytes = deviceUsedBytes();
        const bool rfDetr = head_ == Head::RfDetr;
        if (!engine_ || engine_->getNbIOTensors() != (rfDetr ? 3 : 2)) {
            throw std::runtime_error("TensorRT I/O count does not match the selected detection head");
        }
        context_.reset(engine_->createExecutionContext());
        if (probeMemory) contextBytes = deviceUsedBytes();
        if (!context_) {
            throw std::runtime_error("Could not create TensorRT execution context");
        }
        const auto inputName = tensor(nvinfer1::TensorIOMode::kINPUT);
        const auto outputName = rfDetr ? "dets" : tensor(nvinfer1::TensorIOMode::kOUTPUT);
        const auto inputShape = engine_->getTensorShape(inputName);
        const auto outputShape = engine_->getTensorShape(outputName);
        if (inputShape.nbDims != 4 || inputShape.d[0] != 1 || inputShape.d[1] != 3
            || inputShape.d[2] <= 0 || inputShape.d[2] != inputShape.d[3]) {
            throw std::runtime_error("Expected one static NCHW RGB input");
        }
        side = static_cast<int>(inputShape.d[2]);
        if (meta_.side && side != meta_.side) {
            throw std::runtime_error("Engine input disagrees with metadata dimensions");
        }
        if (outputShape.nbDims != 3 || outputShape.d[0] != 1
            || outputShape.d[1] <= 0 || outputShape.d[2] <= 0) {
            throw std::runtime_error("TensorRT output shape does not match the selected detection head");
        }
        if (rfDetr) {
            const auto labels = engine_->getTensorShape("labels");
            if (outputShape.d[2] != 4 || labels.nbDims != 3 || labels.d[0] != 1
                || labels.d[1] != outputShape.d[1] || labels.d[2] != meta_.classes + 1
                || (meta_.queries && meta_.queries != labels.d[1])) {
                throw std::runtime_error("RF-DETR requires matching dets and labels query dimensions");
            }
            classSlots_ = static_cast<int>(labels.d[2]);
            bind("labels", static_cast<std::size_t>(labels.d[1]) * classSlots_, labels_, labelsDevice_);
        } else if ((head_ == Head::EndToEnd && (outputShape.d[2] != 6
                   || (meta_.side && outputShape.d[1] != static_cast<int>(meta_.numSelect))))
                   || (head_ == Head::Raw && outputShape.d[1] != 4 + meta_.classes)) {
            throw std::runtime_error("TensorRT output shape does not match the selected YOLO head");
        }
        count = static_cast<std::size_t>(head_ == Head::Raw ? outputShape.d[2] : outputShape.d[1]);
        bind(inputName, static_cast<std::size_t>(3) * side * side, input_, inputDevice_);
        bind(outputName, static_cast<std::size_t>(outputShape.d[1]) * outputShape.d[2], output_, outputDevice_);
    }

    float* input() { return input_.data; }
    const float* output() const { return output_.data; }

    ImageTransform prepare(const cv::Mat& image) {
        return preprocess(image, side, input(), head_, preprocessBuffers_);
    }

    void writeRaw(std::ostream& stream) const {
        stream.write(reinterpret_cast<const char*>(output()), output_.bytes);
        if (head_ == Head::RfDetr) {
            stream.write(reinterpret_cast<const char*>(labels_.data), labels_.bytes);
        }
    }

    void forward(bool timed) {
        const auto stream = stream_.value;
        if (timed) record(copyIn_);
        cudaCheck(cudaMemcpyAsync(inputDevice_.data, input_.data, input_.bytes,
                                 cudaMemcpyHostToDevice, stream), "H2D input copy");
        if (timed) record(inference_);
        if (!context_->enqueueV3(stream)) {
            throw std::runtime_error("TensorRT enqueueV3 failed");
        }
        if (timed) record(copyOut_);
        cudaCheck(cudaMemcpyAsync(output_.data, outputDevice_.data, output_.bytes,
                                 cudaMemcpyDeviceToHost, stream), "D2H detection copy");
        if (head_ == Head::RfDetr) {
            cudaCheck(cudaMemcpyAsync(labels_.data, labelsDevice_.data, labels_.bytes,
                                     cudaMemcpyDeviceToHost, stream), "D2H classification copy");
        }
        if (timed) record(finished_);
        cudaCheck(cudaStreamSynchronize(stream), "wait for TensorRT output");
    }

    TransferTimes timings() const {
        return {elapsed(copyIn_, inference_), elapsed(inference_, copyOut_), elapsed(copyOut_, finished_)};
    }

    std::vector<Detection> detections(const ImageTransform& transform, float confidence, float iou) const {
        if (head_ == Head::RfDetr) {
            return decodeRfDetr(output(), labels_.data, count, classSlots_,
                                {transform.originalWidth, transform.originalHeight}, confidence, meta_.numSelect);
        }
        auto result = head_ == Head::EndToEnd ? decodeEndToEnd(output(), count, confidence, meta_.classes)
                         : classAwareNms(decodeRaw(output(), count, confidence, meta_.classes), iou, meta_.numSelect);
        restoreCoordinates(result, transform);
        return result;
    }

    int side{};
    std::size_t count{};
    std::size_t loadedBytes{}, contextBytes{};
    int classes() const { return meta_.classes; }
    std::int64_t enqueueBytes() const { return engine_->getDeviceMemorySizeV2(); }

private:
    PreprocessBuffers preprocessBuffers_;
    const char* tensor(nvinfer1::TensorIOMode mode) const {
        for (int index = 0; index < engine_->getNbIOTensors(); ++index) {
            const auto* name = engine_->getIOTensorName(index);
            if (engine_->getTensorIOMode(name) == mode) {
                return name;
            }
        }
        throw std::runtime_error("TensorRT engine is missing an I/O tensor");
    }

    void bind(const char* name, std::size_t size, CudaBuffer& host, CudaBuffer& device) {
        if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT
            || engine_->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR) {
            throw std::runtime_error(std::string("Expected linear FP32 model I/O for ") + name);
        }
        host.allocate(size);
        device.allocate(size);
        if (!context_->setTensorAddress(name, device.data)) {
            throw std::runtime_error(std::string("Could not bind TensorRT I/O tensor ") + name);
        }
    }

    void record(const CudaEvent& event) {
        cudaCheck(cudaEventRecord(event.value, stream_.value), "record CUDA event");
    }

    static float elapsed(const CudaEvent& start, const CudaEvent& stop) {
        float milliseconds{};
        cudaCheck(cudaEventElapsedTime(&milliseconds, start.value, stop.value), "read CUDA event");
        return milliseconds;
    }

    Head head_;
    DeploymentMeta meta_;
    int classSlots_{};
    Logger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    CudaBuffer input_{true}, output_{true}, inputDevice_{false}, outputDevice_{false};
    CudaBuffer labels_{true}, labelsDevice_{false};
    CudaStream stream_;
    CudaEvent copyIn_, inference_, copyOut_, finished_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
};

} // namespace yolo
