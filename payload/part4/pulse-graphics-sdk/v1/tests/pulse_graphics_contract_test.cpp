#include <cassert>
#include <iostream>
#include <limits>
#include "pulse_graphics.h"
using namespace pulse::graphics;

int main() {
    RayQueryPacket rayQuery;
    rayQuery.frameId = 30;
    rayQuery.timestampNs = 5000000;
    rayQuery.outputWidth = 1280;
    rayQuery.outputHeight = 720;
    rayQuery.sceneTlasHandle = 31;
    rayQuery.linearDepth = {32, 1280, 720, PixelFormat::R16Float};
    rayQuery.viewNormals = {33, 1280, 720, PixelFormat::Rgba16Float};
    for (std::size_t diagonal = 0; diagonal < 4; ++diagonal) {
        rayQuery.inverseProjection[diagonal * 5] = 1.0f;
        rayQuery.inverseView[diagonal * 5] = 1.0f;
    }
    rayQuery.lightDirectionMaxDistance = {0.0f, -1.0f, 0.0f, 5.0f};
    rayQuery.normalBias = 0.001f;
    rayQuery.minRayT = 0.01f;
    rayQuery.intensity = 0.8f;
    assert(validateRayQueryPacket(rayQuery).valid);
    RayQueryPacket badRayQuery = rayQuery;
    badRayQuery.sceneTlasHandle = 0;
    assert(validateRayQueryPacket(badRayQuery).reason == std::string("scene-tlas-required"));
    badRayQuery = rayQuery;
    badRayQuery.inverseView[0] = std::numeric_limits<float>::quiet_NaN();
    assert(validateRayQueryPacket(badRayQuery).reason == std::string("non-finite-inverse-view"));
    badRayQuery = rayQuery;
    badRayQuery.viewNormals.width = 640;
    assert(validateRayQueryPacket(badRayQuery).reason
        == std::string("ray-query-resource-dimensions-mismatch"));
    badRayQuery = rayQuery;
    badRayQuery.intensity = 1.5f;
    assert(validateRayQueryPacket(badRayQuery).reason == std::string("invalid-ray-query-settings"));

    FramePacket packet;
    packet.frameId = 1;
    packet.timestampNs = 1000000;
    packet.color = {1, 1280, 720, PixelFormat::Rgba16Float};
    packet.hasDepth = true;
    packet.depth = {2, 1280, 720, PixelFormat::R16Float};
    packet.hasNormals = true;
    packet.normals = {3, 1280, 720, PixelFormat::Rgba16Float};
    packet.hasMotionVectors = true;
    packet.motionVectors = {4, 1280, 720, PixelFormat::Rg16Float};
    packet.hasReverseMotionVectors = true;
    packet.reverseMotionVectors = {5, 1280, 720, PixelFormat::Rg16Float};
    packet.hasPreviousFrame = true;
    packet.hasNextFrame = true;
    assert(validateFramePacket(packet).valid);

    TemporalReconstructionPacket temporal;
    temporal.frameId = 20;
    temporal.timestampNs = 4000000;
    temporal.outputWidth = 1280;
    temporal.outputHeight = 720;
    temporal.currentColor = {21, 640, 360, PixelFormat::Rgba16Float};
    temporal.historyColor = {22, 1280, 720, PixelFormat::Rgba16Float};
    temporal.motionVectors = {23, 1280, 720, PixelFormat::Rg16Float};
    temporal.currentLinearDepth = {24, 1280, 720, PixelFormat::R16Float};
    temporal.historyLinearDepth = {25, 1280, 720, PixelFormat::R16Float};
    assert(validateTemporalReconstructionPacket(temporal).valid);
    TemporalReconstructionPacket badTemporal = temporal;
    badTemporal.currentColor.width = 1920;
    assert(validateTemporalReconstructionPacket(badTemporal).reason
        == std::string("current-color-exceeds-output-extent"));
    badTemporal = temporal;
    badTemporal.historyColor.height = 360;
    assert(validateTemporalReconstructionPacket(badTemporal).reason
        == std::string("temporal-output-resource-dimensions-mismatch"));
    badTemporal = temporal;
    badTemporal.historyLinearDepth.format = PixelFormat::Rgba16Float;
    assert(validateTemporalReconstructionPacket(badTemporal).reason
        == std::string("invalid-temporal-depth-plane"));
    badTemporal = temporal;
    badTemporal.frameId = 0;
    assert(validateTemporalReconstructionPacket(badTemporal).reason
        == std::string("temporal-frame-identity-invalid"));

    FrameInterpolationPacket framePair;
    framePair.frame0Id = 10;
    framePair.frame1Id = 11;
    framePair.frame0TimestampNs = 2000000;
    framePair.frame1TimestampNs = 3000000;
    framePair.frame0Color = {11, 1280, 720, PixelFormat::Rgba16Float};
    framePair.frame1Color = {12, 1280, 720, PixelFormat::Rgba16Float};
    framePair.frame0Depth = {13, 1280, 720, PixelFormat::R16Float};
    framePair.frame1Depth = {14, 1280, 720, PixelFormat::R16Float};
    framePair.motion0 = {15, 1280, 720, PixelFormat::Rg16Float};
    framePair.motion1 = {16, 1280, 720, PixelFormat::Rg16Float};
    assert(validateFrameInterpolationPacket(framePair).valid);
    FrameInterpolationPacket badPair = framePair;
    badPair.frame1TimestampNs = badPair.frame0TimestampNs;
    assert(validateFrameInterpolationPacket(badPair).reason
        == std::string("frame-pair-timestamps-invalid"));
    badPair = framePair;
    badPair.motion1.width = 640;
    assert(validateFrameInterpolationPacket(badPair).reason
        == std::string("frame-pair-resource-dimensions-mismatch"));
    badPair = framePair;
    badPair.frame1Depth.format = PixelFormat::Rgba16Float;
    assert(validateFrameInterpolationPacket(badPair).reason
        == std::string("invalid-frame-depth-plane"));
    badPair = framePair;
    badPair.frame1Id = badPair.frame0Id;
    assert(validateFrameInterpolationPacket(badPair).reason
        == std::string("frame-pair-ids-invalid"));

    FramePacket bad = packet;
    bad.abiVersion = 99;
    assert(!validateFramePacket(bad).valid);
    bad = packet;
    bad.motionVectors.width = 640;
    assert(!validateFramePacket(bad).valid);
    bad = packet;
    bad.depth.format = PixelFormat::Rgba8Unorm;
    assert(!validateFramePacket(bad).valid);
    bad = packet;
    bad.reverseMotionVectors.height = 360;
    assert(!validateFramePacket(bad).valid);
    bad = packet;
    bad.hasPreviousFrame = false;
    assert(!validateFramePacket(bad).valid);

    RendererCapabilities caps;
    FeatureInputs inputs{true, true, true, true, true, true, true, true};
    assert(evaluateFeature(Feature::SpatialSuperResolution, caps, inputs)
        == Availability::RequiresRendererIntegration);
    caps.rendererIntegrated = true;
    caps.computeBackend = true;
    caps.vulkan = true;
    caps.vulkan12OrNewer = true;
    caps.rayQuery = true;
    caps.accelerationStructures = true;
    caps.bufferDeviceAddress = true;
    caps.accelerationStructureBuild = true;
    caps.framePacing = true;
    assert(evaluateFeature(Feature::FrameInterpolation, caps, inputs) == Availability::Experimental);
    FeatureInputs noFrameHistory = inputs;
    noFrameHistory.hasHistory = false;
    assert(evaluateFeature(Feature::FrameInterpolation, caps, noFrameHistory) == Availability::Experimental);
    inputs.hasReverseMotionVectors = false;
    assert(evaluateFeature(Feature::FrameInterpolation, caps, inputs) == Availability::MissingInputs);
    inputs.hasReverseMotionVectors = true;
    caps.framePacing = false;
    assert(evaluateFeature(Feature::FrameInterpolation, caps, inputs) == Availability::MissingInputs);
    caps.framePacing = true;
    inputs.hasNormals = false;
    assert(evaluateFeature(Feature::ScreenSpaceReflections, caps, inputs) == Availability::MissingInputs);
    inputs.hasNormals = true;
    caps.accelerationStructures = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::Unavailable);
    caps.accelerationStructures = true;
    inputs.hasDepth = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::MissingInputs);
    inputs.hasDepth = true;
    inputs.hasNormals = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::MissingInputs);
    inputs.hasNormals = true;
    inputs.hasTopLevelAccelerationStructure = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::MissingInputs);
    inputs.hasTopLevelAccelerationStructure = true;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::Experimental);
    assert(evaluateFeature(Feature::ScreenSpaceGi, caps, inputs) == Availability::Experimental);
    assert(evaluateFeature(Feature::ScreenSpaceAo, caps, inputs) == Availability::Experimental);
    assert(evaluateFeature(Feature::ScreenSpaceContactShadows, caps, inputs) == Availability::Experimental);
    inputs.hasNormals = false;
    assert(evaluateFeature(Feature::ScreenSpaceAo, caps, inputs) == Availability::MissingInputs);
    assert(evaluateFeature(Feature::ScreenSpaceGi, caps, inputs) == Availability::MissingInputs);
    assert(evaluateFeature(Feature::ScreenSpaceContactShadows, caps, inputs) == Availability::MissingInputs);


    // Fail-closed validation for incomplete or malformed renderer inputs.
    bad = packet;
    bad.color.nativeHandle = 0;
    assert(validateFramePacket(bad).reason == std::string("invalid-color-plane"));
    bad = packet;
    bad.color.width = kMaxDimension + 1;
    assert(validateFramePacket(bad).reason == std::string("invalid-color-plane"));
    bad = packet;
    bad.normals.height = 360;
    assert(validateFramePacket(bad).reason == std::string("normal-dimensions-mismatch"));
    bad = packet;
    bad.hasMotionVectors = false;
    assert(validateFramePacket(bad).reason == std::string("bidirectional-motion-requires-frame-pair"));
    bad = packet;
    bad.hasDepth = false;
    assert(validateFramePacket(bad).reason == std::string("motion-requires-depth"));

    // Feature readiness must never be inferred from color alone.
    RendererCapabilities noCompute = caps;
    noCompute.computeBackend = false;
    assert(evaluateFeature(Feature::SpatialSuperResolution, noCompute, inputs)
        == Availability::Unavailable);
    FeatureInputs noColor = inputs;
    noColor.hasColor = false;
    assert(evaluateFeature(Feature::SpatialSuperResolution, caps, noColor)
        == Availability::Unavailable);
    FeatureInputs noHistory = inputs;
    noHistory.hasHistory = false;
    assert(evaluateFeature(Feature::TemporalReconstruction, caps, noHistory)
        == Availability::MissingInputs);
    FeatureInputs noMotion = inputs;
    noMotion.hasMotionVectors = false;
    assert(evaluateFeature(Feature::TemporalReconstruction, caps, noMotion)
        == Availability::MissingInputs);
    FeatureInputs noDepth = inputs;
    noDepth.hasDepth = false;
    assert(evaluateFeature(Feature::Denoising, caps, noDepth)
        == Availability::MissingInputs);
    assert(evaluateFeature(Feature::Denoising, caps, inputs) == Availability::Experimental);
    RendererCapabilities noVulkan = caps;
    noVulkan.vulkan = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, noVulkan, inputs)
        == Availability::Unavailable);
    RendererCapabilities noVulkan12 = caps;
    noVulkan12.vulkan12OrNewer = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, noVulkan12, inputs)
        == Availability::Unavailable);
    RendererCapabilities noBda = caps;
    noBda.bufferDeviceAddress = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, noBda, inputs)
        == Availability::Unavailable);
    RendererCapabilities noBuild = caps;
    noBuild.accelerationStructureBuild = false;
    assert(evaluateFeature(Feature::HardwareRayQuery, noBuild, inputs)
        == Availability::Unavailable);

    std::cout << "pulse_graphics_contract_test: PASS\n";
    return 0;
}
