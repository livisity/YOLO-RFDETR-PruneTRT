#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace yolo {

constexpr int kClasses = 6;
constexpr std::size_t kMaxDetections = 300;

enum class Head { Raw, EndToEnd, RfDetr };

struct ImageTransform {
    double scale;
    int left;
    int top;
    int originalWidth;
    int originalHeight;
};

struct Detection {
    std::array<float, 4> xyxy;
    float score;
    int label;
};

struct PreprocessBuffers {
    cv::Mat unit;
    cv::Mat resized;
    cv::Mat padded;
};

inline ImageTransform preprocess(const cv::Mat& image, int side, float* input, Head head,
                                 PreprocessBuffers& buffers) {
    if (image.empty() || image.type() != CV_8UC3 || side <= 0) {
        throw std::runtime_error("Preprocessing expects a nonempty BGR image and positive input size");
    }
    const auto plane = static_cast<std::size_t>(side) * side;
    if (head == Head::RfDetr) {
        image.convertTo(buffers.unit, CV_32FC3, 1.0 / 255.0);
        cv::resize(buffers.unit, buffers.resized, cv::Size(side, side), 0, 0, cv::INTER_LINEAR);
        constexpr std::array mean{0.485F, 0.456F, 0.406F};
        constexpr std::array stdev{0.229F, 0.224F, 0.225F};
        for (int row = 0; row < side; ++row) {
            const auto* pixels = buffers.resized.ptr<cv::Vec3f>(row);
            for (int col = 0; col < side; ++col) {
                const auto index = static_cast<std::size_t>(row) * side + col;
                input[index] = (pixels[col][2] - mean[0]) / stdev[0];
                input[plane + index] = (pixels[col][1] - mean[1]) / stdev[1];
                input[2 * plane + index] = (pixels[col][0] - mean[2]) / stdev[2];
            }
        }
        return {1.0, 0, 0, image.cols, image.rows};
    }
    const bool square = image.cols == image.rows;
    const double scale = std::min(static_cast<double>(side) / image.cols,
                                  static_cast<double>(side) / image.rows);
    const int width = square ? side : std::max(1, static_cast<int>(std::nearbyint(image.cols * scale)));
    const int height = square ? side : std::max(1, static_cast<int>(std::nearbyint(image.rows * scale)));
    const int left = (side - width) / 2;
    const int top = (side - height) / 2;
    // Preserve the uint8 interpolation used by the trained YOLO checkpoints.
    const cv::Mat* prepared = &image;
    if (width != image.cols || height != image.rows) {
        cv::resize(image, buffers.resized, cv::Size(width, height), 0, 0, cv::INTER_LINEAR);
        prepared = &buffers.resized;
    }
    if (!square) {
        cv::copyMakeBorder(*prepared, buffers.padded, top, side - height - top, left, side - width - left,
                           cv::BORDER_CONSTANT, cv::Scalar::all(114));
        prepared = &buffers.padded;
    }
    for (int row = 0; row < side; ++row) {
        const auto* pixels = prepared->ptr<cv::Vec3b>(row);
        for (int col = 0; col < side; ++col) {
            const auto index = static_cast<std::size_t>(row) * side + col;
            input[index] = static_cast<float>(pixels[col][2]) / 255.0F;
            input[plane + index] = static_cast<float>(pixels[col][1]) / 255.0F;
            input[2 * plane + index] = static_cast<float>(pixels[col][0]) / 255.0F;
        }
    }
    return {scale, left, top, image.cols, image.rows};
}

inline bool validBox(const std::array<float, 4>& box) {
    return std::all_of(box.begin(), box.end(), [](float x) { return std::isfinite(x); })
        && box[2] > box[0] && box[3] > box[1];
}

inline std::vector<Detection> decodeRaw(const float* output, std::size_t columns, float threshold, int classes = kClasses) {
    std::vector<Detection> detections;
    for (std::size_t col = 0; col < columns; ++col) {
        int label = 0;
        float score = output[4 * columns + col];
        for (int cls = 1; cls < classes; ++cls) {
            const float candidate = output[(4 + cls) * columns + col];
            if (candidate > score) {
                score = candidate;
                label = cls;
            }
        }
        if (!std::isfinite(score) || score < threshold) {
            continue;
        }
        const float x = output[col], y = output[columns + col];
        const float halfWidth = output[2 * columns + col] / 2;
        const float halfHeight = output[3 * columns + col] / 2;
        const std::array<float, 4> box{x - halfWidth, y - halfHeight, x + halfWidth, y + halfHeight};
        if (validBox(box)) {
            detections.push_back({box, score, label});
        }
    }
    return detections;
}

inline std::vector<Detection> decodeEndToEnd(const float* output, std::size_t rows, float threshold, int classes = kClasses) {
    std::vector<Detection> detections;
    for (std::size_t index = 0; index < rows; ++index) {
        const auto* row = output + index * 6;
        if (!std::isfinite(row[4]) || row[4] < threshold) {
            continue;
        }
        if (!std::isfinite(row[5]) || row[5] < 0 || row[5] >= classes
            || std::abs(row[5] - std::round(row[5])) > 1e-3F) {
            throw std::runtime_error("End-to-end output carries an invalid class ID");
        }
        const std::array<float, 4> box{row[0], row[1], row[2], row[3]};
        if (validBox(box)) {
            detections.push_back({box, row[4], static_cast<int>(std::round(row[5]))});
        }
    }
    return detections;
}

inline std::vector<Detection> decodeRfDetr(const float* boxes, const float* logits, std::size_t queries,
                                           int classSlots, cv::Size original, float threshold,
                                           std::size_t maxDetections = kMaxDetections) {
    if (classSlots < 2 || maxDetections == 0) {
        throw std::runtime_error("RF-DETR needs foreground classes, a final background slot and a positive TopK");
    }
    const int classes = classSlots - 1;
    struct Candidate {
        float score;
        std::size_t queryClass;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(queries * classes);
    for (std::size_t query = 0; query < queries; ++query) {
        for (int label = 0; label < classes; ++label) {
            const float logit = logits[query * classSlots + label];
            const float score = 1.0F / (1.0F + std::exp(-logit));
            if (std::isfinite(logit) && score >= threshold) {
                candidates.push_back({score, query * classes + label});
            }
        }
    }
    const auto retained = std::min(maxDetections, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + retained, candidates.end(),
        [](const Candidate& a, const Candidate& b) {
            return a.score != b.score ? a.score > b.score : a.queryClass < b.queryClass;
        });
    std::vector<Detection> result;
    result.reserve(retained);
    for (std::size_t index = 0; index < retained; ++index) {
        const auto& candidate = candidates[index];
        const auto* box = boxes + 4 * (candidate.queryClass / classes);
        const float halfWidth = box[2] / 2, halfHeight = box[3] / 2;
        const auto x = [&](float value) { return std::clamp(value, 0.F, 1.F) * original.width; };
        const auto y = [&](float value) { return std::clamp(value, 0.F, 1.F) * original.height; };
        const std::array<float, 4> xyxy{x(box[0] - halfWidth), y(box[1] - halfHeight),
                                        x(box[0] + halfWidth), y(box[1] + halfHeight)};
        if (validBox(xyxy)) {
            result.push_back({xyxy, candidate.score, static_cast<int>(candidate.queryClass % classes)});
        }
    }
    return result;
}

inline float intersectionOverUnion(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    const float width = std::max(0.F, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float height = std::max(0.F, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float intersection = width * height;
    const float areaA = (a[2] - a[0]) * (a[3] - a[1]);
    const float areaB = (b[2] - b[0]) * (b[3] - b[1]);
    return intersection / (areaA + areaB - intersection);
}

inline std::vector<Detection> classAwareNms(std::vector<Detection> candidates, float threshold,
                                           std::size_t maxDetections = kMaxDetections) {
    std::stable_sort(candidates.begin(), candidates.end(),
        [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> retained;
    for (const auto& candidate : candidates) {
        const bool suppressed = std::any_of(retained.begin(), retained.end(), [&](const Detection& prior) {
            return candidate.label == prior.label
                && intersectionOverUnion(candidate.xyxy, prior.xyxy) > threshold;
        });
        if (!suppressed) {
            retained.push_back(candidate);
            if (retained.size() == maxDetections) {
                break;
            }
        }
    }
    return retained;
}

inline void restoreCoordinates(std::vector<Detection>& detections, const ImageTransform& transform) {
    for (auto& detection : detections) {
        auto& box = detection.xyxy;
        const auto x = [&](float value) {
            return static_cast<float>(std::clamp((value - transform.left) / transform.scale,
                                                0.0, static_cast<double>(transform.originalWidth)));
        };
        const auto y = [&](float value) {
            return static_cast<float>(std::clamp((value - transform.top) / transform.scale,
                                                0.0, static_cast<double>(transform.originalHeight)));
        };
        box = {x(box[0]), y(box[1]), x(box[2]), y(box[3])};
    }
    detections.erase(std::remove_if(detections.begin(), detections.end(),
        [](const Detection& detection) { return !validBox(detection.xyxy); }), detections.end());
}

} // namespace yolo
