#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

/** Evidence from a single RGBA8 storage-image compute task. */
struct PulseImageComputeResult {
    std::string status = "not_run";
    std::string reason = "IMAGE_COMPUTE_NOT_RUN";
    bool dispatchCompleted = false;
    bool readbackVerified = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t pixelsValidated = 0;
    uint32_t mismatchX = 0;
    uint32_t mismatchY = 0;
    uint32_t mismatchChannel = 0;
    uint64_t stagingBufferBytes = 0;
    uint64_t inputImageAllocationBytes = 0;
    uint64_t outputImageAllocationBytes = 0;
    uint64_t hostSubmitToFenceDurationNs = 0;
    uint64_t cpuReferenceValidationDurationNs = 0;
    std::string gpuTimestampStatus = "not_available";
    std::string gpuTimestampReason = "GPU_TIMESTAMP_NOT_ATTEMPTED";
    uint64_t gpuTimestampDurationNs = 0;
    uint32_t timestampValidBits = 0;
    double timestampPeriodNs = 0.0;
};

bool pulseRunImageTransformComputeSmokeTest(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    PFN_vkGetInstanceProcAddr getProcAddress,
    bool requiredFormatFeaturesVerified,
    uint32_t queueTimestampValidBits,
    bool timestampComputeAndGraphics,
    double timestampPeriodNs,
    PulseImageComputeResult* result,
    bool* quarantineNativeContext
);
