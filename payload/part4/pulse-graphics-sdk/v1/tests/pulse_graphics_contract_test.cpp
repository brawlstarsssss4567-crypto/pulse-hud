#include <cassert>
#include <iostream>
#include "pulse_graphics.h"
using namespace pulse::graphics;

int main() {
    FramePacket packet;
    packet.frameId = 1;
    packet.timestampNs = 1000000;
    packet.color = {1, 1280, 720, PixelFormat::Rgba16Float};
    packet.hasDepth = true;
    packet.depth = {2, 1280, 720, PixelFormat::R16Float};
    packet.hasMotionVectors = true;
    packet.motionVectors = {3, 1280, 720, PixelFormat::Rg16Float};
    packet.hasPreviousFrame = true;
    assert(validateFramePacket(packet).valid);

    FramePacket bad = packet;
    bad.abiVersion = 99;
    assert(!validateFramePacket(bad).valid);
    bad = packet;
    bad.motionVectors.width = 640;
    assert(!validateFramePacket(bad).valid);
    bad = packet;
    bad.color.nativeHandle = 0;
    assert(!validateFramePacket(bad).valid);

    RendererCapabilities caps;
    FeatureInputs inputs{true, true, true, true};
    assert(evaluateFeature(Feature::SpatialSuperResolution, caps, inputs) == Availability::RequiresRendererIntegration);
    caps.rendererIntegrated = true;
    caps.computeBackend = true;
    assert(evaluateFeature(Feature::FrameInterpolation, caps, inputs) == Availability::Experimental);
    inputs.hasMotionVectors = false;
    assert(evaluateFeature(Feature::FrameInterpolation, caps, inputs) == Availability::MissingInputs);
    inputs.hasMotionVectors = true;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::Unavailable);
    caps.vulkan = true;
    caps.rayQuery = true;
    assert(evaluateFeature(Feature::HardwareRayQuery, caps, inputs) == Availability::Experimental);
    std::cout << "pulse_graphics_contract_test: PASS\n";
    return 0;
}
