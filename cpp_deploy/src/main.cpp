#include "detection.hpp"
#include "trt_infer.hpp"

#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using yolo::Detection;
using yolo::Head;

double milliseconds(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::ifstream readFile(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Could not read " + path);
    return stream;
}

std::ofstream writeFile(const std::string& path) {
    std::ofstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::badbit | std::ios::failbit);
    stream << std::setprecision(10);
    return stream;
}

cv::Mat image(const std::string& path) {
    cv::Mat result = cv::imread(path, cv::IMREAD_COLOR);
    if (result.empty()) throw std::runtime_error("Could not decode " + path);
    return result;
}

std::vector<std::string> paths(const std::string& list) {
    auto stream = readFile(list);
    std::vector<std::string> rows;
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) rows.push_back(line);
    }
    if (rows.empty()) throw std::runtime_error("Empty image list " + list);
    return rows;
}

float probability(const std::string& value) {
    const auto result = std::stof(value);
    if (!std::isfinite(result) || result < 0 || result > 1) {
        throw std::runtime_error("Expected a threshold between zero and one");
    }
    return result;
}

Head detectionHead(const std::string& head) {
    if (head == "end2end") return Head::EndToEnd;
    if (head == "raw") return Head::Raw;
    if (head == "rfdetr") return Head::RfDetr;
    throw std::runtime_error("Expected head 'raw', 'end2end', or 'rfdetr'");
}

void writeDetection(std::ostream& stream, const Detection& detection) {
    stream << detection.label << '\t' << detection.score;
    for (const float value : detection.xyxy) {
        stream << '\t' << value;
    }
    stream << '\n';
}

void writeTensors(const std::vector<std::string>& files, const std::string& output, int side, Head head) {
    if (side < 1) throw std::runtime_error("Invalid input size");
    std::vector<float> tensor(static_cast<std::size_t>(3) * side * side);
    yolo::PreprocessBuffers buffers;
    auto stream = writeFile(output);
    for (const auto& path : files) {
        yolo::preprocess(image(path), side, tensor.data(), head, buffers);
        stream.write(reinterpret_cast<const char*>(tensor.data()), tensor.size() * sizeof(float));
    }
    stream.close();
}

void writeDecodedImages(const std::string& list, const std::string& output) {
    auto stream = writeFile(output);
    for (const auto& path : paths(list)) {
        const auto frame = image(path);
        for (int row = 0; row < frame.rows; ++row) {
            stream.write(reinterpret_cast<const char*>(frame.ptr(row)), frame.cols * frame.elemSize());
        }
    }
}

void infer(yolo::TrtDetector& detector, const std::string& list, const std::string& output,
           float confidence, float iou) {
    auto stream = writeFile(output);
    const auto files = paths(list);
    for (std::size_t index = 0; index < files.size(); ++index) {
        const auto transform = detector.prepare(image(files[index]));
        detector.forward(false);
        for (const auto& detection : detector.detections(transform, confidence, iou)) {
            stream << index << '\t';
            writeDetection(stream, detection);
        }
    }
    stream.close();
    std::cout << "{\"images\":" << files.size() << "}\n";
}

void writeRawOutputs(yolo::TrtDetector& detector, const std::string& list, const std::string& output) {
    auto stream = writeFile(output);
    for (const auto& path : paths(list)) {
        detector.prepare(image(path));
        detector.forward(false);
        detector.writeRaw(stream);
    }
    stream.close();
}

struct FrameTimes {
    double preprocess;
    yolo::TransferTimes gpu;
    double postprocess;
    double endToEnd;
};

void benchmark(yolo::TrtDetector& detector, const std::string& list, const std::string& output,
               float confidence, float iou, int warmup, int frames, std::size_t maxCached = 0,
               std::size_t deviceBaseline = 0) {
    if (warmup < 0 || frames < 1) throw std::runtime_error("Invalid timed frame count");
    std::vector<cv::Mat> inputs;
    std::size_t frameBytes = 0;
    for (const auto& path : paths(list)) {
        inputs.push_back(image(path));
        frameBytes += inputs.back().total() * inputs.back().elemSize();
        if (maxCached && inputs.size() == maxCached) break;
    }
    std::size_t initialized = maxCached ? yolo::deviceUsedBytes() : 0;
    std::size_t peak = std::max({initialized, detector.loadedBytes, detector.contextBytes});

    for (int step = 0; step < warmup; ++step) {
        const auto transform = detector.prepare(inputs[step % inputs.size()]);
        detector.forward(true);
        detector.detections(transform, confidence, iou);
        if (maxCached) peak = std::max(peak, yolo::deviceUsedBytes());
    }

    std::vector<FrameTimes> measurements;
    measurements.reserve(frames);
    std::size_t totalBoxes = 0;
    const auto loopBegin = Clock::now();
    for (int step = 0; step < frames; ++step) {
        const auto begin = Clock::now();
        const auto transform = detector.prepare(inputs[step % inputs.size()]);
        const auto prepared = Clock::now();
        detector.forward(true);
        const auto copied = Clock::now();
        const auto result = detector.detections(transform, confidence, iou);
        const auto done = Clock::now();
        totalBoxes += result.size();
        measurements.push_back({milliseconds(begin, prepared), detector.timings(),
                                milliseconds(copied, done), milliseconds(begin, done)});
    }
    const auto loopEnd = Clock::now();

    auto stream = writeFile(output);
    stream << "preprocess_ms,h2d_ms,engine_ms,d2h_ms,postprocess_ms,end_to_end_ms\n";
    for (const auto& frame : measurements) {
        stream << frame.preprocess << ',' << frame.gpu.h2d << ',' << frame.gpu.engine << ','
               << frame.gpu.d2h << ',' << frame.postprocess << ',' << frame.endToEnd << '\n';
    }
    stream.close();
    std::cout << std::setprecision(10) << "{\"timed_frames\":" << frames << ",\"warmup\":" << warmup
              << ",\"wall_seconds\":" << milliseconds(loopBegin, loopEnd) / 1000
              << ",\"total_boxes\":" << totalBoxes;
    if (maxCached) {
        const std::size_t resident = yolo::deviceUsedBytes();
        peak = std::max(peak, resident);
        const auto incremental = [deviceBaseline](std::size_t bytes) {
            return static_cast<std::int64_t>(bytes) - static_cast<std::int64_t>(deviceBaseline);
        };
        std::size_t rss = 0, hwm = 0;
        auto status = readFile("/proc/self/status");
        for (std::string line; std::getline(status, line);) {
            std::istringstream entry(line);
            std::string key;
            entry >> key;
            if (key == "VmRSS:") entry >> rss;
            if (key == "VmHWM:") entry >> hwm;
        }
        std::cout << ",\"frame_cache_images\":" << inputs.size() << ",\"frame_cache_bytes\":" << frameBytes
                  << ",\"memory\":{\"gpu_baseline_bytes\":" << deviceBaseline
                  << ",\"gpu_loaded_increment_bytes\":" << incremental(detector.loadedBytes)
                  << ",\"gpu_context_increment_bytes\":" << incremental(detector.contextBytes)
                  << ",\"gpu_pre_warmup_increment_bytes\":" << incremental(initialized)
                  << ",\"gpu_resident_increment_bytes\":" << incremental(resident)
                  << ",\"gpu_sampled_peak_increment_bytes\":" << incremental(peak)
                  << ",\"tensorrt_enqueue_bytes\":" << detector.enqueueBytes()
                  << ",\"host_rss_bytes\":" << rss * 1024 << ",\"host_peak_rss_bytes\":" << hwm * 1024 << '}';
    }
    std::cout << "}\n";
}

void benchmarkNms(const std::string& input, const std::string& output, float iou, int warmup, int runs,
                  yolo::DeploymentMeta meta = {}) {
    if (warmup < 0 || runs < 1) throw std::runtime_error("Invalid NMS repetition count");
    auto stream = readFile(input);
    std::vector<Detection> candidates;
    for (Detection box; stream >> box.label >> box.score >> box.xyxy[0] >> box.xyxy[1]
                                >> box.xyxy[2] >> box.xyxy[3];) {
        if (!yolo::validBox(box.xyxy) || !std::isfinite(box.score) || box.label < 0 || box.label >= meta.classes) {
            throw std::runtime_error("Invalid fixed NMS candidate");
        }
        candidates.push_back(box);
    }
    if (candidates.empty() || !stream.eof()) throw std::runtime_error("Invalid or empty NMS candidate file");
    for (int step = 0; step < warmup; ++step) yolo::classAwareNms(candidates, iou, meta.numSelect);

    std::vector<double> times;
    times.reserve(runs);
    const std::size_t retained = yolo::classAwareNms(candidates, iou, meta.numSelect).size();
    for (int step = 0; step < runs; ++step) {
        const auto begin = Clock::now();
        const auto result = yolo::classAwareNms(candidates, iou, meta.numSelect);
        const auto end = Clock::now();
        if (result.size() != retained) throw std::runtime_error("NMS retained count changed for identical input");
        times.push_back(milliseconds(begin, end));
    }
    auto outputStream = writeFile(output);
    outputStream << "nms_ms\n";
    for (const double value : times) outputStream << value << '\n';
    outputStream.close();
    std::cout << "{\"candidates\":" << candidates.size() << ",\"retained\":" << retained
              << ",\"runs\":" << runs << ",\"warmup\":" << warmup << "}\n";
}

void decodeFixture(const std::string& rawPath, const std::string& list, const std::string& metaPath,
                   const std::string& output, float confidence) {
    const auto meta = yolo::readDeploymentMeta(metaPath, Head::RfDetr);
    const auto count = static_cast<std::size_t>(meta.queries);
    const int slots = meta.classes + 1;
    auto input = readFile(rawPath);
    auto tsv = writeFile(output);
    std::vector<float> values(count * (4 + slots));
    std::size_t index = 0;
    for (const auto& name : paths(list)) {
        if (!input.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(float))) {
            throw std::runtime_error("Truncated RF-DETR raw output");
        }
        for (const auto& box : yolo::decodeRfDetr(values.data(), values.data() + 4 * count, count, slots,
                                                 image(name).size(), confidence, meta.numSelect)) {
            tsv << index << '\t';
            writeDetection(tsv, box);
        }
        ++index;
    }
    if (input.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Unexpected extra RF-DETR raw output");
}

void benchmarkRfDetrPost(const std::string& input, const std::string& referenceImage,
                        std::size_t queries, const std::string& output, float confidence,
                        int warmup, int runs) {
    if (warmup < 0 || runs < 1 || queries == 0) {
        throw std::runtime_error("Invalid RF-DETR postprocessing experiment size");
    }
    constexpr int slots = yolo::kClasses + 1;
    std::vector<float> raw(queries * (4 + slots));
    auto stream = readFile(input);
    if (!stream.read(reinterpret_cast<char*>(raw.data()), raw.size() * sizeof(float))
        || stream.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("RF-DETR fixture must contain one frame of dets followed by labels");
    }
    const auto geometry = image(referenceImage).size();
    const auto decode = [&]() {
        return yolo::decodeRfDetr(raw.data(), raw.data() + 4 * queries, queries, slots, geometry, confidence);
    };
    for (int step = 0; step < warmup; ++step) decode();
    const auto retained = decode().size();
    std::vector<double> times;
    times.reserve(runs);
    for (int step = 0; step < runs; ++step) {
        const auto begin = Clock::now();
        const auto result = decode();
        const auto end = Clock::now();
        if (result.size() != retained) throw std::runtime_error("Fixed RF-DETR output changed");
        times.push_back(milliseconds(begin, end));
    }
    auto csv = writeFile(output);
    csv << "rf_post_ms\n";
    for (const double value : times) csv << value << '\n';
    csv.close();
    std::cout << "{\"queries\":" << queries << ",\"retained\":" << retained
              << ",\"runs\":" << runs << ",\"warmup\":" << warmup << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        cv::setNumThreads(1);
        const std::string command = argc > 1 ? argv[1] : "";
        if ((command == "preprocess" || command == "preprocess-list") && (argc == 5 || argc == 6)) {
            const auto head = argc == 6 ? detectionHead(argv[5]) : Head::Raw;
            const auto files = command == "preprocess" ? std::vector<std::string>{argv[2]} : paths(argv[2]);
            writeTensors(files, argv[3], std::stoi(argv[4]), head);
        } else if (command == "bgr-list" && argc == 4) {
            writeDecodedImages(argv[2], argv[3]);
        } else if (command == "infer" && (argc == 8 || argc == 9)) {
            yolo::TrtDetector detector(argv[2], detectionHead(argv[3]), argc == 9 ? argv[8] : "");
            infer(detector, argv[4], argv[5], probability(argv[6]), probability(argv[7]));
        } else if (command == "raw-output" && argc == 6) {
            yolo::TrtDetector detector(argv[2], detectionHead(argv[3]));
            writeRawOutputs(detector, argv[4], argv[5]);
        } else if (command == "bench" && argc >= 10 && argc <= 12) {
            const auto cache = argc >= 11 ? std::stoul(argv[10]) : 0;
            if (argc >= 11 && cache < 1) throw std::runtime_error("Expected positive benchmark cache size");
            if (cache) yolo::cudaCheck(cudaFree(nullptr), "initialize CUDA for memory baseline");
            const auto baseline = cache ? yolo::deviceUsedBytes() : 0;
            yolo::TrtDetector detector(argv[2], detectionHead(argv[3]), argc == 12 ? argv[11] : "", cache != 0);
            benchmark(detector, argv[4], argv[5], probability(argv[6]), probability(argv[7]),
                      std::stoi(argv[8]), std::stoi(argv[9]), cache, baseline);
        } else if (command == "candidates" && argc == 6) {
            yolo::TrtDetector detector(argv[2], Head::Raw);
            detector.prepare(image(argv[3]));
            detector.forward(false);
            auto stream = writeFile(argv[4]);
            for (const auto& box : yolo::decodeRaw(detector.output(), detector.count, probability(argv[5]), detector.classes())) {
                writeDetection(stream, box);
            }
            stream.close();
        } else if (command == "nms" && (argc == 7 || argc == 8)) {
            benchmarkNms(argv[2], argv[3], probability(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]),
                         argc == 8 ? yolo::readDeploymentMeta(argv[7], Head::Raw) : yolo::DeploymentMeta{});
        } else if (command == "rf-decode" && argc == 7) {
            decodeFixture(argv[2], argv[3], argv[4], argv[5], probability(argv[6]));
        } else if (command == "rfdetr-post" && argc == 9) {
            benchmarkRfDetrPost(argv[2], argv[3], std::stoul(argv[4]), argv[5], probability(argv[6]),
                                std::stoi(argv[7]), std::stoi(argv[8]));
        } else {
            std::cerr << "Usage:\n"
                      << "  yolo_trt preprocess IMAGE FP32_BIN SIZE [HEAD]\n"
                      << "  yolo_trt preprocess-list LIST FP32_BIN SIZE [HEAD]\n"
                      << "  yolo_trt bgr-list LIST BGR_BIN\n"
                      << "  yolo_trt infer ENGINE HEAD LIST DETECTIONS_TSV CONF IOU [META]\n"
                      << "  yolo_trt raw-output ENGINE HEAD LIST FP32_BIN\n"
                      << "  yolo_trt bench ENGINE HEAD LIST TIMINGS_CSV CONF IOU WARMUP FRAMES [CACHE [META]]\n"
                      << "  yolo_trt candidates RAW_ENGINE IMAGE CANDIDATES_TSV CONF\n"
                      << "  yolo_trt nms CANDIDATES_TSV TIMINGS_CSV IOU WARMUP FRAMES [META]\n"
                      << "  yolo_trt rf-decode RAW_BIN LIST META DETECTIONS_TSV CONF\n"
                      << "  yolo_trt rfdetr-post RAW_BIN IMAGE QUERIES TIMINGS_CSV CONF WARMUP RUNS\n";
            return 2;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
