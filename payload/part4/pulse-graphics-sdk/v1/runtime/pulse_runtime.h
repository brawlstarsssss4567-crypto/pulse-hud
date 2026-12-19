#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace pulse::graphics::runtime {
constexpr std::uint32_t kRuntimeAbiVersion = 1;
constexpr std::uint64_t kMaxModelBytes = 512ull * 1024ull * 1024ull;
constexpr std::uint32_t kMaxTensorDimension = 8192;

enum class Precision : std::uint8_t { Int8, Float16, Float32, Unknown };
enum class Backend : std::uint8_t { None, Nnapi, Xnnpack, Cpu };
enum class ThermalTier : std::uint8_t { Nominal, Light, Moderate, Severe, Critical, Unknown };
enum class RuntimeStatus : std::uint8_t {
    Ready, InvalidModel, SignatureUnverified, RuntimeUnavailable, ThermalBlocked, NoCompatibleBackend
};

struct ModelManifest {
    std::uint32_t abiVersion = kRuntimeAbiVersion;
    std::string modelId;
    std::string version;
    std::uint64_t modelBytes = 0;
    std::uint64_t maxTensorBytes = 0;
    std::uint32_t inputWidth = 0;
    std::uint32_t inputHeight = 0;
    std::uint32_t inputChannels = 0;
    Precision precision = Precision::Unknown;
    std::string sha256;
    bool signatureVerified = false;
};

struct ProviderCapabilities {
    bool available = false;
    bool int8 = false;
    bool fp16 = false;
    bool fp32 = false;
    std::uint64_t maxAllocationBytes = 0;
};

struct RuntimeCapabilities {
    bool runtimeConnected = false;
    bool signatureVerifierAvailable = false;
    std::array<ProviderCapabilities, 3> providers{};
};

struct InferencePolicy {
    ThermalTier thermal = ThermalTier::Unknown;
    std::array<Backend, 3> preference{Backend::Nnapi, Backend::Xnnpack, Backend::Cpu};
};

struct BackendSelection {
    RuntimeStatus status = RuntimeStatus::RuntimeUnavailable;
    Backend backend = Backend::None;
};

inline bool validModelManifest(const ModelManifest& model) {
    if (model.abiVersion != kRuntimeAbiVersion || model.modelId.size() < 2 || model.modelId.size() > 64
        || model.version.empty() || model.version.size() > 32 || model.modelBytes == 0
        || model.modelBytes > kMaxModelBytes || model.maxTensorBytes == 0
        || model.maxTensorBytes > kMaxModelBytes || model.inputWidth == 0
        || model.inputHeight == 0 || model.inputWidth > kMaxTensorDimension
        || model.inputHeight > kMaxTensorDimension || model.inputChannels == 0
        || model.inputChannels > 4 || model.sha256.size() != 64)
        return false;

    // Reject unsupported enum values and manifests whose declared tensor budget
    // cannot even hold the input tensor for the selected precision.
    std::uint64_t bytesPerElement = 0;
    switch (model.precision) {
        case Precision::Int8: bytesPerElement = 1; break;
        case Precision::Float16: bytesPerElement = 2; break;
        case Precision::Float32: bytesPerElement = 4; break;
        default: return false;
    }
    const std::uint64_t requiredInputBytes = static_cast<std::uint64_t>(model.inputWidth)
        * model.inputHeight * model.inputChannels * bytesPerElement;
    if (requiredInputBytes == 0 || requiredInputBytes > model.maxTensorBytes) return false;
    for (char c : model.modelId) {
        const bool allowed = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
            || (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!allowed) return false;
    }
    if (!((model.modelId.front() >= 'a' && model.modelId.front() <= 'z')
        || (model.modelId.front() >= 'A' && model.modelId.front() <= 'Z')
        || (model.modelId.front() >= '0' && model.modelId.front() <= '9'))) return false;
    std::uint32_t versionSeparators = 0;
    bool versionComponentHasDigit = false;
    for (char c : model.version) {
        if (c == '.') {
            if (!versionComponentHasDigit) return false;
            ++versionSeparators;
            versionComponentHasDigit = false;
        } else {
            if (c < '0' || c > '9') return false;
            versionComponentHasDigit = true;
        }
    }
    if (versionSeparators != 2 || !versionComponentHasDigit) return false;
    for (char c : model.sha256) {
        const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!hex) return false;
    }
    return true;
}

inline BackendSelection selectInferenceBackend(const RuntimeCapabilities& caps,
                                                const ModelManifest& model,
                                                const InferencePolicy& policy) {
    if (!validModelManifest(model)) return {RuntimeStatus::InvalidModel, Backend::None};
    if (!model.signatureVerified || !caps.signatureVerifierAvailable)
        return {RuntimeStatus::SignatureUnverified, Backend::None};
    if (!caps.runtimeConnected) return {RuntimeStatus::RuntimeUnavailable, Backend::None};
    if (policy.thermal == ThermalTier::Severe || policy.thermal == ThermalTier::Critical)
        return {RuntimeStatus::ThermalBlocked, Backend::None};

    for (Backend backend : policy.preference) {
        if (backend == Backend::None) continue;
        const auto index = static_cast<std::size_t>(backend) - 1u;
        if (index >= caps.providers.size()) continue;
        const ProviderCapabilities& provider = caps.providers[index];
        if (!provider.available || model.modelBytes > provider.maxAllocationBytes
            || model.maxTensorBytes > provider.maxAllocationBytes) continue;
        const bool precisionSupported =
            (model.precision == Precision::Int8 && provider.int8)
            || (model.precision == Precision::Float16 && provider.fp16)
            || (model.precision == Precision::Float32 && provider.fp32);
        if (precisionSupported) return {RuntimeStatus::Ready, backend};
    }
    return {RuntimeStatus::NoCompatibleBackend, Backend::None};
}

class ResourceBudget {
public:
    ResourceBudget(std::uint64_t budgetBytes, std::uint64_t safetyReserveBytes)
        : budget_(budgetBytes), reserve_(safetyReserveBytes) {}

    bool reserve(std::uint64_t bytes) {
        if (bytes == 0 || reserve_ > budget_ || used_ > budget_ - reserve_) return false;
        const std::uint64_t available = budget_ - reserve_ - used_;
        if (bytes > available) return false;
        used_ += bytes;
        return true;
    }

    bool release(std::uint64_t bytes) {
        if (bytes == 0 || bytes > used_) return false;
        used_ -= bytes;
        return true;
    }

    std::uint64_t usedBytes() const { return used_; }
    std::uint64_t availableBytes() const {
        return reserve_ > budget_ || used_ > budget_ - reserve_ ? 0 : budget_ - reserve_ - used_;
    }

private:
    std::uint64_t budget_ = 0;
    std::uint64_t reserve_ = 0;
    std::uint64_t used_ = 0;
};

struct RayQueryCapabilities {
    bool rendererIntegrated = false;
    bool vulkan12OrNewer = false;
    bool rayQueryExtension = false;
    bool accelerationStructureExtension = false;
    bool bufferDeviceAddress = false;
    bool accelerationStructureBuild = false;
};

inline bool rayQueryAvailable(const RayQueryCapabilities& caps) {
    return caps.rendererIntegrated && caps.vulkan12OrNewer && caps.rayQueryExtension
        && caps.accelerationStructureExtension && caps.bufferDeviceAddress
        && caps.accelerationStructureBuild;
}

} // namespace pulse::graphics::runtime
