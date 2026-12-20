#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

/**
 * Evidence produced by one PULSE Vulkan compute task.
 *
 * The current implementation is a deterministic integer vector-add smoke test,
 * not a production image/tensor inference backend.
 */
struct PulseComputeExecutionResult {
    bool commandSubmissionVerified = false;
    std::string status = "not_run";
    std::string reason = "COMPUTE_SHADER_NOT_RUN";
    bool dispatchCompleted = false;
    bool readbackVerified = false;
    uint32_t elementsValidated = 0;
    uint64_t bufferBytes = 0;
    uint64_t hostSubmitToFenceDurationNs = 0;
    uint64_t cpuReferenceValidationDurationNs = 0;
};

bool pulseRunVectorAddComputeSmokeTest(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    PFN_vkGetInstanceProcAddr getProcAddress,
    PulseComputeExecutionResult* result,
    bool* quarantineNativeContext
);
