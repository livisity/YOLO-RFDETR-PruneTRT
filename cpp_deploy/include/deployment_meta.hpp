#pragma once

#include "detection.hpp"

#include <filesystem>
#include <set>
#include <string>

namespace yolo {

struct DeploymentMeta {
    int classes{kClasses};
    int side{};
    int queries{};
    std::size_t numSelect{kMaxDetections};
};

inline DeploymentMeta readDeploymentMeta(const std::string& path, Head expected) {
    cv::FileStorage storage(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!storage.isOpened()) {
        throw std::runtime_error("Could not read deployment metadata " + path);
    }
    const auto requiredInt = [&](const char* name) {
        const auto node = storage[name];
        if (!node.isInt()) throw std::runtime_error("Expected an integer metadata field " + std::string(name));
        return static_cast<int>(node);
    };
    const std::string expectedName = expected == Head::RfDetr ? "rfdetr" : expected == Head::Raw ? "raw" : "end2end";
    const auto head = storage["head"];
    if (!head.isString() || static_cast<std::string>(head) != expectedName) {
        throw std::runtime_error("Deployment metadata specifies a different detection head");
    }
    const int side = requiredInt("input_size"), classes = requiredInt("num_classes");
    const int background = requiredInt("background_slot"), queries = requiredInt("queries");
    const int limit = requiredInt("num_select");
    const bool rf = expected == Head::RfDetr;
    if (classes < 1 || side < 1 || limit < 1 || background != (rf ? classes : -1)
        || (rf && (queries < 1 || limit > static_cast<long long>(queries) * classes))
        || (!rf && queries != 0)) {
        throw std::runtime_error("Invalid metadata dimensions or candidate limit");
    }
    const auto names = storage["classes"];
    if (!names.isSeq() || names.size() != static_cast<std::size_t>(classes)) {
        throw std::runtime_error("Metadata category names differ from category count");
    }
    std::set<std::string> unique;
    for (const auto& node : names) {
        if (!node.isString() || !unique.insert(static_cast<std::string>(node)).second
            || static_cast<std::string>(node).empty()) {
            throw std::runtime_error("Metadata category names must be distinct and nonempty");
        }
    }
    return {classes, side, queries, static_cast<std::size_t>(limit)};
}

inline DeploymentMeta engineMetadata(const std::string& engine, Head head, const std::string& overridePath) {
    if (!overridePath.empty()) return readDeploymentMeta(overridePath, head);
    auto path = std::filesystem::path(engine).replace_extension(".meta.json");
    if (std::filesystem::exists(path)) return readDeploymentMeta(path.string(), head);
    return {};
}

} // namespace yolo
