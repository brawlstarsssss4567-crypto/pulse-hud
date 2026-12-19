#include <cassert>
#include <iostream>
#include "runtime/pulse_runtime.h"
using namespace pulse::graphics::runtime;

static ModelManifest validModel() {
    ModelManifest model;
    model.modelId = "pulse.reconstruction.mobile";
    model.version = "1.0.0";
    model.modelBytes = 32ull * 1024ull * 1024ull;
    model.maxTensorBytes = 16ull * 1024ull * 1024ull;
    model.inputWidth = 1280;
    model.inputHeight = 720;
    model.inputChannels = 4;
    model.precision = Precision::Float16;
    model.sha256 = std::string(64, 'a');
    model.signatureVerified = true;
    return model;
}

int main() {
    ModelManifest model = validModel();
    assert(validModelManifest(model));
    ModelManifest unsafeId = model;
    unsafeId.modelId = "../untrusted";
    assert(!validModelManifest(unsafeId));
    ModelManifest unsafeVersion = model;
    unsafeVersion.version = "1..2";
    assert(!validModelManifest(unsafeVersion));
    ModelManifest undersizedTensorBudget = model;
    undersizedTensorBudget.maxTensorBytes = 1;
    assert(!validModelManifest(undersizedTensorBudget));
    ModelManifest unsupportedPrecision = model;
    unsupportedPrecision.precision = static_cast<Precision>(99);
    assert(!validModelManifest(unsupportedPrecision));
    ModelManifest oversizedInputTensor = model;
    oversizedInputTensor.inputWidth = 8192;
    oversizedInputTensor.inputHeight = 8192;
    oversizedInputTensor.inputChannels = 4;
    oversizedInputTensor.precision = Precision::Float32;
    oversizedInputTensor.maxTensorBytes = kMaxModelBytes;
    assert(!validModelManifest(oversizedInputTensor));
    RuntimeCapabilities caps;
    caps.runtimeConnected = true;
    caps.signatureVerifierAvailable = true;
    caps.providers[0] = {true, true, true, false, 128ull * 1024ull * 1024ull};
    caps.providers[1] = {true, false, true, true, 256ull * 1024ull * 1024ull};
    caps.providers[2] = {true, true, true, true, 64ull * 1024ull * 1024ull};
    InferencePolicy policy;
    auto selected = selectInferenceBackend(caps, model, policy);
    assert(selected.status == RuntimeStatus::Ready && selected.backend == Backend::Nnapi);
    policy.thermal = ThermalTier::Severe;
    assert(selectInferenceBackend(caps, model, policy).status == RuntimeStatus::ThermalBlocked);
    policy.thermal = ThermalTier::Nominal;
    model.signatureVerified = false;
    assert(selectInferenceBackend(caps, model, policy).status == RuntimeStatus::SignatureUnverified);
    model = validModel();
    model.modelBytes = kMaxModelBytes + 1;
    assert(selectInferenceBackend(caps, model, policy).status == RuntimeStatus::InvalidModel);

    ResourceBudget budget(1024, 128);
    assert(budget.reserve(512));
    assert(!budget.reserve(400));
    assert(budget.usedBytes() == 512);
    assert(budget.release(256));
    assert(!budget.release(300));
    assert(budget.availableBytes() == 640);

    RayQueryCapabilities ray;
    assert(!rayQueryAvailable(ray));
    ray.rendererIntegrated = true;
    ray.vulkan12OrNewer = true;
    ray.rayQueryExtension = true;
    ray.accelerationStructureExtension = true;
    ray.bufferDeviceAddress = true;
    ray.accelerationStructureBuild = true;
    assert(rayQueryAvailable(ray));
    ray.accelerationStructureBuild = false;
    assert(!rayQueryAvailable(ray));
    std::cout << "pulse_graphics_runtime_test: PASS\n";
    return 0;
}
