#pragma once
#include <array>
#include <cmath>
#include <cstdint>

namespace pulse::graphics {
constexpr std::uint32_t kAbiVersion = 1;
constexpr std::uint32_t kSdkMajor = 1;
constexpr std::uint32_t kSdkMinor = 3;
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

// Explicit pair of adjacent frames used by the frame-interpolation shader.
// Motion vectors are normalized UV displacement from frame0 to frame1 and
// from frame1 to frame0 respectively. Depth is positive linear view-space distance.
// Temporal reconstruction inputs. currentColor may be lower resolution;
 // history, motion and depth planes must match the requested output extent.
struct TemporalReconstructionPacket {
    std::uint32_t abiVersion = kAbiVersion;
    std::uint64_t frameId = 0;
    std::uint64_t timestampNs = 0;
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
    ImagePlane currentColor;
    ImagePlane historyColor;
    ImagePlane motionVectors;
    ImagePlane currentLinearDepth;
    ImagePlane historyLinearDepth;
};

struct FrameInterpolationPacket {
    std::uint32_t abiVersion = kAbiVersion;
    std::uint64_t frame0Id = 0;
    std::uint64_t frame1Id = 0;
    std::uint64_t frame0TimestampNs = 0;
    std::uint64_t frame1TimestampNs = 0;
    ImagePlane frame0Color;
    ImagePlane frame1Color;
    ImagePlane frame0Depth;
    ImagePlane frame1Depth;
    ImagePlane motion0;
    ImagePlane motion1;
};

// Explicit scene resources and camera/light constants required by hardware ray query.
struct RayQueryPacket {
    std::uint32_t abiVersion = kAbiVersion;
    std::uint64_t frameId = 0;
    std::uint64_t timestampNs = 0;
    std::uint32_t outputWidth = 0;
    std::uint32_t outputHeight = 0;
    std::uintptr_t sceneTlasHandle = 0;
    ImagePlane linearDepth;
    ImagePlane viewNormals;
    std::array<float, 16> inverseProjection{};
    std::array<float, 16> inverseView{};
    // xyz = direction toward the light in world space; w = max ray distance.
    std::array<float, 4> lightDirectionMaxDistance{};
    float normalBias = 0.0f;
    float minRayT = 0.0f;
    float intensity = 0.0f;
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
    bool hasTopLevelAccelerationStructure = false;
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

inline bool validColorPlane(const ImagePlane& plane) {
    return validPlane(plane, PixelFormat::Rgba8Unorm)
        || validPlane(plane, PixelFormat::Rgba16Float);
}

inline ValidationResult validateTemporalReconstructionPacket(const TemporalReconstructionPacket& packet) {
    if (packet.abiVersion != kAbiVersion) return {false, "abi-version-mismatch"};
    if (packet.frameId == 0 || packet.timestampNs == 0)
        return {false, "temporal-frame-identity-invalid"};
    if (packet.outputWidth == 0 || packet.outputHeight == 0
        || packet.outputWidth > kMaxDimension || packet.outputHeight > kMaxDimension)
        return {false, "temporal-output-extent-invalid"};
    if (!validColorPlane(packet.currentColor) || !validColorPlane(packet.historyColor))
        return {false, "invalid-temporal-color-plane"};
    if (packet.currentColor.width > packet.outputWidth
        || packet.currentColor.height > packet.outputHeight)
        return {false, "current-color-exceeds-output-extent"};
    if (!validPlane(packet.motionVectors, PixelFormat::Rg16Float))
        return {false, "invalid-temporal-motion-plane"};
    if (!validPlane(packet.currentLinearDepth, PixelFormat::R16Float)
        || !validPlane(packet.historyLinearDepth, PixelFormat::R16Float))
        return {false, "invalid-temporal-depth-plane"};

    const bool outputExtentMatches =
        packet.historyColor.width == packet.outputWidth
        && packet.historyColor.height == packet.outputHeight
        && packet.motionVectors.width == packet.outputWidth
        && packet.motionVectors.height == packet.outputHeight
        && packet.currentLinearDepth.width == packet.outputWidth
        && packet.currentLinearDepth.height == packet.outputHeight
        && packet.historyLinearDepth.width == packet.outputWidth
        && packet.historyLinearDepth.height == packet.outputHeight;
    if (!outputExtentMatches) return {false, "temporal-output-resource-dimensions-mismatch"};
    return {true, "ok"};
}

inline ValidationResult validateFrameInterpolationPacket(const FrameInterpolationPacket& packet) {
    if (packet.abiVersion != kAbiVersion) return {false, "abi-version-mismatch"};
    if (packet.frame0Id == 0 || packet.frame1Id == 0 || packet.frame0Id == packet.frame1Id)
        return {false, "frame-pair-ids-invalid"};
    if (packet.frame0TimestampNs == 0 || packet.frame1TimestampNs <= packet.frame0TimestampNs)
        return {false, "frame-pair-timestamps-invalid"};
    if (!validColorPlane(packet.frame0Color) || !validColorPlane(packet.frame1Color))
        return {false, "invalid-frame-color-plane"};
    if (!validPlane(packet.frame0Depth, PixelFormat::R16Float)
        || !validPlane(packet.frame1Depth, PixelFormat::R16Float))
        return {false, "invalid-frame-depth-plane"};
    if (!validPlane(packet.motion0, PixelFormat::Rg16Float)
        || !validPlane(packet.motion1, PixelFormat::Rg16Float))
        return {false, "invalid-bidirectional-motion-plane"};

    const ImagePlane& reference = packet.frame0Color;
    if (!sameExtent(packet.frame1Color, reference)
        || !sameExtent(packet.frame0Depth, reference)
        || !sameExtent(packet.frame1Depth, reference)
        || !sameExtent(packet.motion0, reference)
        || !sameExtent(packet.motion1, reference))
        return {false, "frame-pair-resource-dimensions-mismatch"};
    return {true, "ok"};
}

inline ValidationResult validateRayQueryPacket(const RayQueryPacket& packet) {
    if (packet.abiVersion != kAbiVersion) return {false, "abi-version-mismatch"};
    if (packet.frameId == 0 || packet.timestampNs == 0)
        return {false, "ray-query-frame-identity-invalid"};
    if (packet.sceneTlasHandle == 0) return {false, "scene-tlas-required"};
    if (packet.outputWidth == 0 || packet.outputHeight == 0
        || packet.outputWidth > kMaxDimension || packet.outputHeight > kMaxDimension)
        return {false, "ray-query-output-extent-invalid"};
    if (!validPlane(packet.linearDepth, PixelFormat::R16Float)
        || !validPlane(packet.viewNormals, PixelFormat::Rgba16Float))
        return {false, "invalid-ray-query-input-plane"};
    if (packet.linearDepth.width != packet.outputWidth
        || packet.linearDepth.height != packet.outputHeight
        || packet.viewNormals.width != packet.outputWidth
        || packet.viewNormals.height != packet.outputHeight)
        return {false, "ray-query-resource-dimensions-mismatch"};

    for (float value : packet.inverseProjection)
        if (!std::isfinite(value)) return {false, "non-finite-inverse-projection"};
    for (float value : packet.inverseView)
        if (!std::isfinite(value)) return {false, "non-finite-inverse-view"};
    for (float value : packet.lightDirectionMaxDistance)
        if (!std::isfinite(value)) return {false, "non-finite-light-parameters"};
    const float lightLengthSquared =
        packet.lightDirectionMaxDistance[0] * packet.lightDirectionMaxDistance[0]
        + packet.lightDirectionMaxDistance[1] * packet.lightDirectionMaxDistance[1]
        + packet.lightDirectionMaxDistance[2] * packet.lightDirectionMaxDistance[2];
    if (!std::isfinite(lightLengthSquared) || !(lightLengthSquared > 1e-6f)
        || !(packet.lightDirectionMaxDistance[3] > 0.0f))
        return {false, "invalid-light-direction-or-distance"};
    if (!std::isfinite(packet.normalBias) || packet.normalBias < 0.0f || packet.normalBias > 0.05f
        || !std::isfinite(packet.minRayT) || packet.minRayT <= 0.0f
        || packet.minRayT > packet.lightDirectionMaxDistance[3]
        || !std::isfinite(packet.intensity) || packet.intensity < 0.0f || packet.intensity > 1.0f)
        return {false, "invalid-ray-query-settings"};
    return {true, "ok"};
}

inline ValidationResult validateFramePacket(const FramePacket& packet) {
    if (packet.abiVersion != kAbiVersion) return {false, "abi-version-mismatch"};
    if (packet.frameId == 0) return {false, "frame-id-required"};
    if (packet.timestampNs == 0) return {false, "timestamp-required"};
    if (!validColorPlane(packet.color)) return {false, "invalid-color-plane"};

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
                && inputs.hasPreviousFrame && inputs.hasNextFrame && caps.framePacing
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
            return inputs.hasDepth && inputs.hasNormals && inputs.hasTopLevelAccelerationStructure
                ? Availability::Experimental : Availability::MissingInputs;
        default:
            return Availability::Unavailable;
    }
}
} // namespace pulse::graphics
