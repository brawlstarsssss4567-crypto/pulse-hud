#pragma once
#include <cstdint>

namespace pulse::graphics {
constexpr std::uint32_t kAbiVersion = 1;
constexpr std::uint32_t kSdkMajor = 1;
constexpr std::uint32_t kSdkMinor = 1;
constexpr std::uint32_t kMaxDimension = 8192;

enum class PixelFormat : std::uint32_t { Unknown = 0, Rgba8Unorm = 1, Rgba16Float = 2, Rg16Float = 3, R16Float = 4 };
enum class Feature : std::uint32_t { SpatialSuperResolution = 1, TemporalReconstruction = 2,
    FrameInterpolation = 3, Denoising = 4, ScreenSpaceAo = 5, ScreenSpaceReflections = 6, HardwareRayQuery = 7, ScreenSpaceGi = 8, ScreenSpaceContactShadows = 9 };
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
    ImagePlane normals;
    ImagePlane motionVectors;
    ImagePlane reverseMotionVectors;
    bool hasDepth = false;
    bool hasNormals = false;
    bool hasMotionVectors = false;
    bool hasReverseMotionVectors = false;
    bool hasPreviousFrame = false;
    bool hasNextFrame = false;
};

struct RendererCapabilities {
    bool rendererIntegrated = false;
    bool computeBackend = false;
    bool vulkan = false;
    bool vulkan12OrNewer = false;
    bool rayQuery = false;
    bool accelerationStructures = false;
    bool bufferDeviceAddress = false;
    bool accelerationStructureBuild = false;
    bool framePacing = false;
};

struct FeatureInputs {
    bool hasColor = false;
    bool hasDepth = false;
    bool hasNormals = false;
    bool hasMotionVectors = false;
    bool hasReverseMotionVectors = false;
    bool hasHistory = false;
    bool hasPreviousFrame = false;
    bool hasNextFrame = false;
};

struct ValidationResult { bool valid = false; const char* reason = "invalid"; };

inline bool sameExtent(const ImagePlane& plane, const ImagePlane& color) {
    return plane.width == color.width && plane.height == color.height;
}
inline bool validPlane(const ImagePlane& plane, PixelFormat expected) {
    return plane.nativeHandle != 0 && plane.width > 0 && plane.height > 0
        && plane.width <= kMaxDimension && plane.height <= kMaxDimension
        && plane.format == expected;
}

inline ValidationResult validateFramePacket(const FramePacket& packet) {
    if (packet.abiVersion != kAbiVersion) return {false, "abi-version-mismatch"};
    if (packet.frameId == 0) return {false, "frame-id-required"};
    if (packet.timestampNs == 0) return {false, "timestamp-required"};
    if (!(validPlane(packet.color, PixelFormat::Rgba8Unorm)
        || validPlane(packet.color, PixelFormat::Rgba16Float))) return {false, "invalid-color-plane"};

    if (packet.hasDepth) {
        if (!validPlane(packet.depth, PixelFormat::R16Float)) return {false, "invalid-depth-plane"};
        if (!sameExtent(packet.depth, packet.color)) return {false, "depth-dimensions-mismatch"};
    }
    if (packet.hasNormals) {
        if (!validPlane(packet.normals, PixelFormat::Rgba16Float)) return {false, "invalid-normal-plane"};
        if (!sameExtent(packet.normals, packet.color)) return {false, "normal-dimensions-mismatch"};
    }
    if (packet.hasMotionVectors) {
        if (!validPlane(packet.motionVectors, PixelFormat::Rg16Float)) return {false, "invalid-motion-plane"};
        if (!sameExtent(packet.motionVectors, packet.color)) return {false, "motion-dimensions-mismatch"};
        if (!packet.hasDepth) return {false, "motion-requires-depth"};
    }
    if (packet.hasReverseMotionVectors) {
        if (!validPlane(packet.reverseMotionVectors, PixelFormat::Rg16Float)) return {false, "invalid-reverse-motion-plane"};
        if (!sameExtent(packet.reverseMotionVectors, packet.color)) return {false, "reverse-motion-dimensions-mismatch"};
        if (!packet.hasDepth || !packet.hasMotionVectors || !packet.hasPreviousFrame || !packet.hasNextFrame)
            return {false, "bidirectional-motion-requires-frame-pair"};
    }
    return {true, "ok"};
}

inline Availability evaluateFeature(Feature feature,
                                    const RendererCapabilities& caps,
                                    const FeatureInputs& inputs) {
    if (!caps.rendererIntegrated) return Availability::RequiresRendererIntegration;
    if (!inputs.hasColor || !caps.computeBackend) return Availability::Unavailable;
    switch (feature) {
        case Feature::SpatialSuperResolution:
            return Availability::Experimental;
        case Feature::TemporalReconstruction:
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasHistory && inputs.hasPreviousFrame
                ? Availability::Experimental : Availability::MissingInputs;
        case Feature::FrameInterpolation:
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasReverseMotionVectors
                && inputs.hasHistory && inputs.hasPreviousFrame && inputs.hasNextFrame && caps.framePacing
                ? Availability::Experimental : Availability::MissingInputs;
        case Feature::Denoising:
            return inputs.hasDepth ? Availability::Experimental : Availability::MissingInputs;
        case Feature::ScreenSpaceAo:
            return inputs.hasDepth && inputs.hasNormals ? Availability::Experimental : Availability::MissingInputs;
        case Feature::ScreenSpaceReflections:
        case Feature::ScreenSpaceGi:
        case Feature::ScreenSpaceContactShadows:
            return inputs.hasDepth && inputs.hasNormals ? Availability::Experimental : Availability::MissingInputs;
        case Feature::HardwareRayQuery:
            if (!caps.vulkan || !caps.vulkan12OrNewer || !caps.rayQuery
                || !caps.accelerationStructures || !caps.bufferDeviceAddress
                || !caps.accelerationStructureBuild) return Availability::Unavailable;
            return inputs.hasDepth && inputs.hasNormals
                ? Availability::Experimental : Availability::MissingInputs;
        default:
            return Availability::Unavailable;
    }
}
} // namespace pulse::graphics
