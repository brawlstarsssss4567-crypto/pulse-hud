#pragma once
#include <cstdint>

namespace pulse::graphics {
constexpr std::uint32_t kAbiVersion = 1;
constexpr std::uint32_t kSdkMajor = 1;
constexpr std::uint32_t kSdkMinor = 0;
constexpr std::uint32_t kMaxDimension = 8192;

enum class PixelFormat : std::uint32_t { Unknown = 0, Rgba8Unorm = 1, Rgba16Float = 2, Rg16Float = 3, R16Float = 4 };
enum class Feature : std::uint32_t { SpatialSuperResolution = 1, TemporalReconstruction = 2,
    FrameInterpolation = 3, Denoising = 4, ScreenSpaceAo = 5, ScreenSpaceReflections = 6, HardwareRayQuery = 7 };
enum class Availability : std::uint32_t { Available = 0, Experimental = 1,
    RequiresRendererIntegration = 2, MissingInputs = 3, Unavailable = 4 };

struct ImagePlane {
    std::uintptr_t nativeHandle = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    PixelFormat format = PixelFormat::Unknown;
};

struct FramePacket {
    std::uint32_t abiVersion = kAbiVersion;
    std::uint64_t frameId = 0;
    std::uint64_t timestampNs = 0;
    ImagePlane color;
    ImagePlane depth;
    ImagePlane motionVectors;
    bool hasDepth = false;
    bool hasMotionVectors = false;
    bool hasPreviousFrame = false;
};

struct RendererCapabilities { bool rendererIntegrated = false; bool computeBackend = false; bool vulkan = false; bool rayQuery = false; };
struct FeatureInputs { bool hasColor = false; bool hasDepth = false; bool hasMotionVectors = false; bool hasHistory = false; };
struct ValidationResult { bool valid = false; const char* reason = "invalid"; };

inline bool validPlane(const ImagePlane& plane) {
    return plane.nativeHandle != 0 && plane.width > 0 && plane.height > 0
        && plane.width <= kMaxDimension && plane.height <= kMaxDimension
        && plane.format != PixelFormat::Unknown;
}

inline ValidationResult validateFramePacket(const FramePacket& packet) {
    if (packet.abiVersion != kAbiVersion) return {false, "abi-version-mismatch"};
    if (packet.frameId == 0) return {false, "frame-id-required"};
    if (packet.timestampNs == 0) return {false, "timestamp-required"};
    if (!validPlane(packet.color)) return {false, "invalid-color-plane"};
    if (packet.hasDepth) {
        if (!validPlane(packet.depth)) return {false, "invalid-depth-plane"};
        if (packet.depth.width != packet.color.width || packet.depth.height != packet.color.height)
            return {false, "depth-dimensions-mismatch"};
    }
    if (packet.hasMotionVectors) {
        if (!validPlane(packet.motionVectors)) return {false, "invalid-motion-plane"};
        if (packet.motionVectors.width != packet.color.width || packet.motionVectors.height != packet.color.height)
            return {false, "motion-dimensions-mismatch"};
    }
    if (packet.hasMotionVectors && !packet.hasDepth) return {false, "motion-requires-depth"};
    return {true, "ok"};
}

inline Availability evaluateFeature(Feature feature, const RendererCapabilities& caps, const FeatureInputs& inputs) {
    if (!caps.rendererIntegrated) return Availability::RequiresRendererIntegration;
    if (!inputs.hasColor || !caps.computeBackend) return Availability::Unavailable;
    switch (feature) {
        case Feature::SpatialSuperResolution: return Availability::Experimental;
        case Feature::TemporalReconstruction:
        case Feature::FrameInterpolation:
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasHistory
                ? Availability::Experimental : Availability::MissingInputs;
        case Feature::Denoising:
        case Feature::ScreenSpaceAo:
        case Feature::ScreenSpaceReflections:
            return inputs.hasDepth ? Availability::Experimental : Availability::MissingInputs;
        case Feature::HardwareRayQuery:
            return caps.vulkan && caps.rayQuery ? Availability::Experimental : Availability::Unavailable;
        default: return Availability::Unavailable;
    }
}
} // namespace pulse::graphics
