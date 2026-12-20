#include <vulkan/vulkan.h>
#include "pulse_vector_add_spv.h"
#include <jni.h>

#include <dlfcn.h>
#include <cstdint>
#include <chrono>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct ProbeResult {
    std::string status = "not_run";
    std::string reason = "VULKAN_PROBE_NOT_STARTED";
    std::string apiVersion;
    uint32_t deviceCount = 0;
    bool computeQueueVerified = false;
    bool commandSubmissionVerified = false;
    std::string computeStatus = "not_run";
    std::string computeReason = "COMPUTE_SHADER_NOT_RUN";
    bool computeDispatchCompleted = false;
    bool computeReadbackVerified = false;
    uint32_t computeElementsValidated = 0;
    uint64_t computeBufferBytes = 0;
    uint64_t hostSubmitToFenceDurationNs = 0;
    uint64_t cpuReferenceValidationDurationNs = 0;
    std::string rayStatus = "not_probed";
    bool bufferDeviceAddress = false;
    bool accelerationStructure = false;
    bool rayQuery = false;
};

std::string versionString(uint32_t version) {
    std::ostringstream out;
    out << VK_VERSION_MAJOR(version) << "."
        << VK_VERSION_MINOR(version) << "."
        << VK_VERSION_PATCH(version);
    return out.str();
}

std::string toJson(const ProbeResult& result) {
    std::ostringstream out;
    out << "{"
        << "\"probeStatus\":\"" << result.status << "\","
        << "\"reason\":\"" << result.reason << "\","
        << "\"apiVersion\":";
    if (result.apiVersion.empty()) out << "null";
    else out << "\"" << result.apiVersion << "\"";
    out << ",\"deviceCount\":" << result.deviceCount
        << ",\"computeQueueVerified\":" << (result.computeQueueVerified ? "true" : "false")
        << ",\"commandSubmissionVerified\":" << (result.commandSubmissionVerified ? "true" : "false")
        << ",\"computeShader\":{"
        << "\"shaderId\":\"" << kPulseVectorAddShaderId << "\","
        << "\"status\":\"" << result.computeStatus << "\","
        << "\"reason\":\"" << result.computeReason << "\","
        << "\"dispatchCompleted\":" << (result.computeDispatchCompleted ? "true" : "false") << ","
        << "\"readbackVerified\":" << (result.computeReadbackVerified ? "true" : "false") << ","
        << "\"elementsValidated\":" << result.computeElementsValidated << ","
        << "\"bufferBytes\":" << result.computeBufferBytes << ","
        << "\"hostSubmitToFenceDurationNs\":" << result.hostSubmitToFenceDurationNs << ","
        << "\"cpuReferenceValidationDurationNs\":" << result.cpuReferenceValidationDurationNs
        << "},\"rayTracing\":{"
        << "\"status\":\"" << result.rayStatus << "\","
        << "\"bufferDeviceAddress\":" << (result.bufferDeviceAddress ? "true" : "false") << ","
        << "\"accelerationStructure\":" << (result.accelerationStructure ? "true" : "false") << ","
        << "\"rayQuery\":" << (result.rayQuery ? "true" : "false")
        << "}}";
    return out.str();
}

bool hasExtension(const std::vector<VkExtensionProperties>& extensions, const char* name) {
    for (const auto& extension : extensions) {
        if (std::string(extension.extensionName) == name) return true;
    }
    return false;
}

uint32_t minVersion(uint32_t left, uint32_t right) {
    return left < right ? left : right;
}

struct ComputeFunctions {
    PFN_vkDestroyDevice destroyDevice = nullptr;
    PFN_vkGetDeviceQueue getDeviceQueue = nullptr;
    PFN_vkCreateBuffer createBuffer = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory allocateMemory = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    PFN_vkBindBufferMemory bindBufferMemory = nullptr;
    PFN_vkMapMemory mapMemory = nullptr;
    PFN_vkUnmapMemory unmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges flushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges invalidateMappedMemoryRanges = nullptr;
    PFN_vkCreateShaderModule createShaderModule = nullptr;
    PFN_vkDestroyShaderModule destroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout createDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroyDescriptorSetLayout = nullptr;
    PFN_vkCreatePipelineLayout createPipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout destroyPipelineLayout = nullptr;
    PFN_vkCreateComputePipelines createComputePipelines = nullptr;
    PFN_vkDestroyPipeline destroyPipeline = nullptr;
    PFN_vkCreateDescriptorPool createDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool destroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets allocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets updateDescriptorSets = nullptr;
    PFN_vkCreateCommandPool createCommandPool = nullptr;
    PFN_vkDestroyCommandPool destroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers allocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer beginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer endCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier cmdPipelineBarrier = nullptr;
    PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmdBindDescriptorSets = nullptr;
    PFN_vkCmdPushConstants cmdPushConstants = nullptr;
    PFN_vkCmdDispatch cmdDispatch = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
};

struct ComputeResources {
    VkDevice device = VK_NULL_HANDLE;
    ComputeFunctions* functions = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mappedMemory = nullptr;
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool keepAliveUntilProcessExit = false;

    ~ComputeResources() {
        if (keepAliveUntilProcessExit || device == VK_NULL_HANDLE
            || functions == nullptr || functions->destroyDevice == nullptr) {
            return;
        }

        if (fence != VK_NULL_HANDLE && functions->destroyFence != nullptr) {
            functions->destroyFence(device, fence, nullptr);
        }
        if (commandPool != VK_NULL_HANDLE && functions->destroyCommandPool != nullptr) {
            functions->destroyCommandPool(device, commandPool, nullptr);
        }
        if (pipeline != VK_NULL_HANDLE && functions->destroyPipeline != nullptr) {
            functions->destroyPipeline(device, pipeline, nullptr);
        }
        if (pipelineLayout != VK_NULL_HANDLE && functions->destroyPipelineLayout != nullptr) {
            functions->destroyPipelineLayout(device, pipelineLayout, nullptr);
        }
        if (shaderModule != VK_NULL_HANDLE && functions->destroyShaderModule != nullptr) {
            functions->destroyShaderModule(device, shaderModule, nullptr);
        }
        if (descriptorPool != VK_NULL_HANDLE && functions->destroyDescriptorPool != nullptr) {
            functions->destroyDescriptorPool(device, descriptorPool, nullptr);
        }
        if (descriptorSetLayout != VK_NULL_HANDLE
            && functions->destroyDescriptorSetLayout != nullptr) {
            functions->destroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        }
        if (mappedMemory != nullptr && memory != VK_NULL_HANDLE
            && functions->unmapMemory != nullptr) {
            functions->unmapMemory(device, memory);
        }
        if (buffer != VK_NULL_HANDLE && functions->destroyBuffer != nullptr) {
            functions->destroyBuffer(device, buffer, nullptr);
        }
        if (memory != VK_NULL_HANDLE && functions->freeMemory != nullptr) {
            functions->freeMemory(device, memory, nullptr);
        }
        functions->destroyDevice(device, nullptr);
    }
};

struct ComputePushConstants {
    uint32_t count;
    uint32_t offsetA;
    uint32_t offsetB;
    uint32_t offsetOutput;
};

bool runVectorAddComputeSmokeTest(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    PFN_vkGetInstanceProcAddr getProcAddress,
    ProbeResult* result,
    bool* quarantineNativeContext
) {
    constexpr uint32_t kElementCount = 256;
    constexpr uint32_t kElementsPerWorkgroup = 64;
    constexpr VkDeviceSize kBytesPerElement = sizeof(uint32_t);
    constexpr VkDeviceSize kBufferBytes =
        static_cast<VkDeviceSize>(kElementCount) * 3u * kBytesPerElement;

    result->computeStatus = "failed";
    result->computeReason = "COMPUTE_TEST_NOT_INITIALIZED";
    result->computeBufferBytes = kBufferBytes;

    auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(
        getProcAddress(instance, "vkCreateDevice"));
    auto getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        getProcAddress(instance, "vkGetDeviceProcAddr"));
    auto getPhysicalDeviceMemoryProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            getProcAddress(instance, "vkGetPhysicalDeviceMemoryProperties"));
    if (createDevice == nullptr || getDeviceProcAddr == nullptr
        || getPhysicalDeviceMemoryProperties == nullptr) {
        result->computeStatus = "unsupported";
        result->computeReason = "VULKAN_COMPUTE_INSTANCE_ENTRY_POINT_MISSING";
        return false;
    }

    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = queueFamilyIndex;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceFeatures enabledFeatures{};
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.pEnabledFeatures = &enabledFeatures;

    ComputeFunctions functions;
    ComputeResources resources;
    resources.functions = &functions;
    const VkResult deviceResult =
        createDevice(physicalDevice, &deviceInfo, nullptr, &resources.device);
    if (deviceResult != VK_SUCCESS || resources.device == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_DEVICE_FAILED";
        return false;
    }

    functions.destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(
        getDeviceProcAddr(resources.device, "vkDestroyDevice"));
    if (functions.destroyDevice == nullptr) {
        resources.keepAliveUntilProcessExit = true;
        *quarantineNativeContext = true;
        result->computeReason = "VK_COMPUTE_DESTROY_DEVICE_MISSING_CONTEXT_QUARANTINED";
        return false;
    }

#define PULSE_LOAD_DEVICE(member, type, symbol) \
    functions.member = reinterpret_cast<type>(getDeviceProcAddr(resources.device, symbol)); \
    if (functions.member == nullptr) { \
        result->computeReason = "VULKAN_COMPUTE_ENTRY_POINT_MISSING_" symbol; \
        return false; \
    }

    PULSE_LOAD_DEVICE(getDeviceQueue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue")
    PULSE_LOAD_DEVICE(createBuffer, PFN_vkCreateBuffer, "vkCreateBuffer")
    PULSE_LOAD_DEVICE(destroyBuffer, PFN_vkDestroyBuffer, "vkDestroyBuffer")
    PULSE_LOAD_DEVICE(getBufferMemoryRequirements, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements")
    PULSE_LOAD_DEVICE(allocateMemory, PFN_vkAllocateMemory, "vkAllocateMemory")
    PULSE_LOAD_DEVICE(freeMemory, PFN_vkFreeMemory, "vkFreeMemory")
    PULSE_LOAD_DEVICE(bindBufferMemory, PFN_vkBindBufferMemory, "vkBindBufferMemory")
    PULSE_LOAD_DEVICE(mapMemory, PFN_vkMapMemory, "vkMapMemory")
    PULSE_LOAD_DEVICE(unmapMemory, PFN_vkUnmapMemory, "vkUnmapMemory")
    PULSE_LOAD_DEVICE(flushMappedMemoryRanges, PFN_vkFlushMappedMemoryRanges, "vkFlushMappedMemoryRanges")
    PULSE_LOAD_DEVICE(invalidateMappedMemoryRanges, PFN_vkInvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges")
    PULSE_LOAD_DEVICE(createShaderModule, PFN_vkCreateShaderModule, "vkCreateShaderModule")
    PULSE_LOAD_DEVICE(destroyShaderModule, PFN_vkDestroyShaderModule, "vkDestroyShaderModule")
    PULSE_LOAD_DEVICE(createDescriptorSetLayout, PFN_vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout")
    PULSE_LOAD_DEVICE(destroyDescriptorSetLayout, PFN_vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout")
    PULSE_LOAD_DEVICE(createPipelineLayout, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout")
    PULSE_LOAD_DEVICE(destroyPipelineLayout, PFN_vkDestroyPipelineLayout, "vkDestroyPipelineLayout")
    PULSE_LOAD_DEVICE(createComputePipelines, PFN_vkCreateComputePipelines, "vkCreateComputePipelines")
    PULSE_LOAD_DEVICE(destroyPipeline, PFN_vkDestroyPipeline, "vkDestroyPipeline")
    PULSE_LOAD_DEVICE(createDescriptorPool, PFN_vkCreateDescriptorPool, "vkCreateDescriptorPool")
    PULSE_LOAD_DEVICE(destroyDescriptorPool, PFN_vkDestroyDescriptorPool, "vkDestroyDescriptorPool")
    PULSE_LOAD_DEVICE(allocateDescriptorSets, PFN_vkAllocateDescriptorSets, "vkAllocateDescriptorSets")
    PULSE_LOAD_DEVICE(updateDescriptorSets, PFN_vkUpdateDescriptorSets, "vkUpdateDescriptorSets")
    PULSE_LOAD_DEVICE(createCommandPool, PFN_vkCreateCommandPool, "vkCreateCommandPool")
    PULSE_LOAD_DEVICE(destroyCommandPool, PFN_vkDestroyCommandPool, "vkDestroyCommandPool")
    PULSE_LOAD_DEVICE(allocateCommandBuffers, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers")
    PULSE_LOAD_DEVICE(beginCommandBuffer, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer")
    PULSE_LOAD_DEVICE(endCommandBuffer, PFN_vkEndCommandBuffer, "vkEndCommandBuffer")
    PULSE_LOAD_DEVICE(cmdPipelineBarrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier")
    PULSE_LOAD_DEVICE(cmdBindPipeline, PFN_vkCmdBindPipeline, "vkCmdBindPipeline")
    PULSE_LOAD_DEVICE(cmdBindDescriptorSets, PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets")
    PULSE_LOAD_DEVICE(cmdPushConstants, PFN_vkCmdPushConstants, "vkCmdPushConstants")
    PULSE_LOAD_DEVICE(cmdDispatch, PFN_vkCmdDispatch, "vkCmdDispatch")
    PULSE_LOAD_DEVICE(createFence, PFN_vkCreateFence, "vkCreateFence")
    PULSE_LOAD_DEVICE(destroyFence, PFN_vkDestroyFence, "vkDestroyFence")
    PULSE_LOAD_DEVICE(queueSubmit, PFN_vkQueueSubmit, "vkQueueSubmit")
    PULSE_LOAD_DEVICE(waitForFences, PFN_vkWaitForFences, "vkWaitForFences")

#undef PULSE_LOAD_DEVICE

    VkQueue queue = VK_NULL_HANDLE;
    functions.getDeviceQueue(resources.device, queueFamilyIndex, 0, &queue);
    if (queue == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_GET_DEVICE_QUEUE_RETURNED_NULL";
        return false;
    }

    VkPhysicalDeviceMemoryProperties memoryProperties{};
    getPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);

    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = kBufferBytes;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult operationResult =
        functions.createBuffer(resources.device, &bufferInfo, nullptr, &resources.buffer);
    if (operationResult != VK_SUCCESS || resources.buffer == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_STORAGE_BUFFER_FAILED";
        return false;
    }

    VkMemoryRequirements memoryRequirements{};
    functions.getBufferMemoryRequirements(
        resources.device, resources.buffer, &memoryRequirements);
    uint32_t memoryTypeIndex = UINT32_MAX;
    uint32_t fallbackHostVisibleIndex = UINT32_MAX;
    bool memoryIsHostCoherent = false;
    for (uint32_t index = 0; index < memoryProperties.memoryTypeCount; ++index) {
        if ((memoryRequirements.memoryTypeBits & (1u << index)) == 0) continue;
        const VkMemoryPropertyFlags flags = memoryProperties.memoryTypes[index].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0) continue;
        if (fallbackHostVisibleIndex == UINT32_MAX) fallbackHostVisibleIndex = index;
        if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
            memoryTypeIndex = index;
            memoryIsHostCoherent = true;
            break;
        }
    }
    if (memoryTypeIndex == UINT32_MAX) memoryTypeIndex = fallbackHostVisibleIndex;
    if (memoryTypeIndex == UINT32_MAX) {
        result->computeStatus = "unsupported";
        result->computeReason = "NO_HOST_VISIBLE_STORAGE_BUFFER_MEMORY";
        return false;
    }
    if ((memoryProperties.memoryTypes[memoryTypeIndex].propertyFlags
        & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0) {
        memoryIsHostCoherent = true;
    }

    VkMemoryAllocateInfo allocationInfo{};
    allocationInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocationInfo.allocationSize = memoryRequirements.size;
    allocationInfo.memoryTypeIndex = memoryTypeIndex;
    operationResult = functions.allocateMemory(
        resources.device, &allocationInfo, nullptr, &resources.memory);
    if (operationResult != VK_SUCCESS || resources.memory == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_ALLOCATE_STORAGE_MEMORY_FAILED";
        return false;
    }

    operationResult = functions.bindBufferMemory(
        resources.device, resources.buffer, resources.memory, 0);
    if (operationResult != VK_SUCCESS) {
        result->computeReason = "VK_COMPUTE_BIND_STORAGE_MEMORY_FAILED";
        return false;
    }

    operationResult = functions.mapMemory(
        resources.device, resources.memory, 0, VK_WHOLE_SIZE, 0, &resources.mappedMemory);
    if (operationResult != VK_SUCCESS || resources.mappedMemory == nullptr) {
        result->computeReason = "VK_COMPUTE_MAP_STORAGE_MEMORY_FAILED";
        return false;
    }

    auto* values = static_cast<uint32_t*>(resources.mappedMemory);
    for (uint32_t index = 0; index < kElementCount; ++index) {
        values[index] = index + 7u;
        values[kElementCount + index] = (index * 3u) + 11u;
        values[(kElementCount * 2u) + index] = 0u;
    }

    if (!memoryIsHostCoherent) {
        VkMappedMemoryRange flushRange{};
        flushRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        flushRange.memory = resources.memory;
        flushRange.offset = 0;
        flushRange.size = VK_WHOLE_SIZE;
        operationResult = functions.flushMappedMemoryRanges(resources.device, 1, &flushRange);
        if (operationResult != VK_SUCCESS) {
            result->computeReason = "VK_COMPUTE_FLUSH_HOST_WRITES_FAILED";
            return false;
        }
    }

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = kPulseVectorAddSpvByteSize;
    shaderInfo.pCode = kPulseVectorAddSpv;
    operationResult = functions.createShaderModule(
        resources.device, &shaderInfo, nullptr, &resources.shaderModule);
    if (operationResult != VK_SUCCESS || resources.shaderModule == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_SHADER_MODULE_FAILED";
        return false;
    }

    VkDescriptorSetLayoutBinding descriptorBinding{};
    descriptorBinding.binding = 0;
    descriptorBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorBinding.descriptorCount = 1;
    descriptorBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo descriptorLayoutInfo{};
    descriptorLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    descriptorLayoutInfo.bindingCount = 1;
    descriptorLayoutInfo.pBindings = &descriptorBinding;
    operationResult = functions.createDescriptorSetLayout(
        resources.device, &descriptorLayoutInfo, nullptr, &resources.descriptorSetLayout);
    if (operationResult != VK_SUCCESS || resources.descriptorSetLayout == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_DESCRIPTOR_LAYOUT_FAILED";
        return false;
    }

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(ComputePushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &resources.descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    operationResult = functions.createPipelineLayout(
        resources.device, &pipelineLayoutInfo, nullptr, &resources.pipelineLayout);
    if (operationResult != VK_SUCCESS || resources.pipelineLayout == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_PIPELINE_LAYOUT_FAILED";
        return false;
    }

    VkPipelineShaderStageCreateInfo shaderStage{};
    shaderStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    shaderStage.module = resources.shaderModule;
    shaderStage.pName = "main";

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = shaderStage;
    pipelineInfo.layout = resources.pipelineLayout;
    operationResult = functions.createComputePipelines(
        resources.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &resources.pipeline);
    if (operationResult != VK_SUCCESS || resources.pipeline == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_PIPELINE_FAILED";
        return false;
    }
    result->computeStatus = "pipeline_ready";

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 1;
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    operationResult = functions.createDescriptorPool(
        resources.device, &poolInfo, nullptr, &resources.descriptorPool);
    if (operationResult != VK_SUCCESS || resources.descriptorPool == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_DESCRIPTOR_POOL_FAILED";
        return false;
    }

    VkDescriptorSetAllocateInfo descriptorAllocateInfo{};
    descriptorAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    descriptorAllocateInfo.descriptorPool = resources.descriptorPool;
    descriptorAllocateInfo.descriptorSetCount = 1;
    descriptorAllocateInfo.pSetLayouts = &resources.descriptorSetLayout;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    operationResult = functions.allocateDescriptorSets(
        resources.device, &descriptorAllocateInfo, &descriptorSet);
    if (operationResult != VK_SUCCESS || descriptorSet == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_ALLOCATE_DESCRIPTOR_SET_FAILED";
        return false;
    }

    VkDescriptorBufferInfo descriptorBufferInfo{};
    descriptorBufferInfo.buffer = resources.buffer;
    descriptorBufferInfo.offset = 0;
    descriptorBufferInfo.range = kBufferBytes;
    VkWriteDescriptorSet descriptorWrite{};
    descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrite.dstSet = descriptorSet;
    descriptorWrite.dstBinding = 0;
    descriptorWrite.descriptorCount = 1;
    descriptorWrite.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    descriptorWrite.pBufferInfo = &descriptorBufferInfo;
    functions.updateDescriptorSets(resources.device, 1, &descriptorWrite, 0, nullptr);

    VkCommandPoolCreateInfo commandPoolInfo{};
    commandPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commandPoolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    commandPoolInfo.queueFamilyIndex = queueFamilyIndex;
    operationResult = functions.createCommandPool(
        resources.device, &commandPoolInfo, nullptr, &resources.commandPool);
    if (operationResult != VK_SUCCESS || resources.commandPool == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_COMMAND_POOL_FAILED";
        return false;
    }

    VkCommandBufferAllocateInfo commandAllocateInfo{};
    commandAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandAllocateInfo.commandPool = resources.commandPool;
    commandAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandAllocateInfo.commandBufferCount = 1;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    operationResult = functions.allocateCommandBuffers(
        resources.device, &commandAllocateInfo, &commandBuffer);
    if (operationResult != VK_SUCCESS || commandBuffer == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_ALLOCATE_COMMAND_BUFFER_FAILED";
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    operationResult = functions.beginCommandBuffer(commandBuffer, &beginInfo);
    if (operationResult != VK_SUCCESS) {
        result->computeReason = "VK_COMPUTE_BEGIN_COMMAND_BUFFER_FAILED";
        return false;
    }

    VkBufferMemoryBarrier hostToShaderBarrier{};
    hostToShaderBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    hostToShaderBarrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    hostToShaderBarrier.dstAccessMask =
        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    hostToShaderBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hostToShaderBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    hostToShaderBarrier.buffer = resources.buffer;
    hostToShaderBarrier.offset = 0;
    hostToShaderBarrier.size = VK_WHOLE_SIZE;
    functions.cmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        0, nullptr,
        1, &hostToShaderBarrier,
        0, nullptr);

    functions.cmdBindPipeline(
        commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, resources.pipeline);
    functions.cmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        resources.pipelineLayout,
        0, 1, &descriptorSet,
        0, nullptr);

    const ComputePushConstants pushConstants{
        kElementCount,
        0u,
        kElementCount,
        kElementCount * 2u
    };
    functions.cmdPushConstants(
        commandBuffer,
        resources.pipelineLayout,
        VK_SHADER_STAGE_COMPUTE_BIT,
        0,
        sizeof(pushConstants),
        &pushConstants);
    functions.cmdDispatch(
        commandBuffer,
        (kElementCount + kElementsPerWorkgroup - 1u) / kElementsPerWorkgroup,
        1,
        1);

    VkBufferMemoryBarrier shaderToHostBarrier{};
    shaderToHostBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    shaderToHostBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    shaderToHostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    shaderToHostBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shaderToHostBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shaderToHostBarrier.buffer = resources.buffer;
    shaderToHostBarrier.offset = 0;
    shaderToHostBarrier.size = VK_WHOLE_SIZE;
    functions.cmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        0, nullptr,
        1, &shaderToHostBarrier,
        0, nullptr);

    operationResult = functions.endCommandBuffer(commandBuffer);
    if (operationResult != VK_SUCCESS) {
        result->computeReason = "VK_COMPUTE_END_COMMAND_BUFFER_FAILED";
        return false;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    operationResult = functions.createFence(
        resources.device, &fenceInfo, nullptr, &resources.fence);
    if (operationResult != VK_SUCCESS || resources.fence == VK_NULL_HANDLE) {
        result->computeReason = "VK_COMPUTE_CREATE_FENCE_FAILED";
        return false;
    }

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    const auto hostSubmitStart = std::chrono::steady_clock::now();
    operationResult = functions.queueSubmit(queue, 1, &submitInfo, resources.fence);
    if (operationResult != VK_SUCCESS) {
        const auto submitEnd = std::chrono::steady_clock::now();
        result->hostSubmitToFenceDurationNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                submitEnd - hostSubmitStart).count());
        result->computeReason = "VK_COMPUTE_QUEUE_SUBMIT_FAILED";
        return false;
    }

    // This is host-observed submit-to-fence latency, not a GPU timestamp query.
    // Capability probing is bounded to one second; a timeout quarantines all
    // potentially in-flight objects instead of freeing resources under the driver.
    operationResult = functions.waitForFences(
        resources.device, 1, &resources.fence, VK_TRUE, 1000000000ULL);
    const auto hostSubmitEnd = std::chrono::steady_clock::now();
    result->hostSubmitToFenceDurationNs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            hostSubmitEnd - hostSubmitStart).count());
    if (operationResult != VK_SUCCESS) {
        resources.keepAliveUntilProcessExit = true;
        *quarantineNativeContext = true;
        result->computeStatus = "failed";
        result->computeReason = operationResult == VK_TIMEOUT
            ? "VK_COMPUTE_FENCE_TIMEOUT_CONTEXT_QUARANTINED"
            : "VK_COMPUTE_FENCE_WAIT_FAILED_CONTEXT_QUARANTINED";
        return false;
    }

    result->commandSubmissionVerified = true;
    result->computeDispatchCompleted = true;
    result->computeStatus = "dispatch_completed";
    result->computeReason = "VULKAN_COMPUTE_DISPATCH_FENCE_SIGNALED";

    if (!memoryIsHostCoherent) {
        VkMappedMemoryRange invalidateRange{};
        invalidateRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        invalidateRange.memory = resources.memory;
        invalidateRange.offset = 0;
        invalidateRange.size = VK_WHOLE_SIZE;
        operationResult = functions.invalidateMappedMemoryRanges(
            resources.device, 1, &invalidateRange);
        if (operationResult != VK_SUCCESS) {
            result->computeReason = "VK_COMPUTE_INVALIDATE_READBACK_FAILED";
            return false;
        }
    }

    const auto cpuValidationStart = std::chrono::steady_clock::now();
    bool allElementsMatch = true;
    for (uint32_t index = 0; index < kElementCount; ++index) {
        const uint32_t a = values[index];
        const uint32_t b = values[kElementCount + index];
        const uint32_t expected = (a * 3u) + (b * 5u) + index;
        const uint32_t actual = values[(kElementCount * 2u) + index];
        if (actual != expected) {
            allElementsMatch = false;
            break;
        }
    }

    const auto cpuValidationEnd = std::chrono::steady_clock::now();
    result->cpuReferenceValidationDurationNs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            cpuValidationEnd - cpuValidationStart).count());

    if (!allElementsMatch) {
        result->computeStatus = "readback_mismatch";
        result->computeReason = "GPU_OUTPUT_DID_NOT_MATCH_CPU_REFERENCE";
        return false;
    }

    result->computeStatus = "readback_verified";
    result->computeReason = "ALL_256_GPU_RESULTS_MATCHED_CPU_REFERENCE";
    result->computeReadbackVerified = true;
    result->computeElementsValidated = kElementCount;
    return true;
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_ru_pulse_hud_PulseGraphicsVulkanProbe_probeJson(JNIEnv* env, jclass) {
    ProbeResult result;
    bool quarantineNativeContext = false;
    void* library = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
        result.status = "unsupported";
        result.reason = "VULKAN_LOADER_NOT_AVAILABLE";
        result.rayStatus = "unavailable";
        return env->NewStringUTF(toJson(result).c_str());
    }

    auto getProcAddress = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        dlsym(library, "vkGetInstanceProcAddr"));
    if (getProcAddress == nullptr) {
        result.status = "unsupported";
        result.reason = "VK_GET_INSTANCE_PROC_ADDR_MISSING";
        result.rayStatus = "unavailable";
        const std::string json = toJson(result);
        dlclose(library);
        return env->NewStringUTF(json.c_str());
    }

    auto createInstance = reinterpret_cast<PFN_vkCreateInstance>(
        getProcAddress(VK_NULL_HANDLE, "vkCreateInstance"));
    auto destroyInstanceGlobal = reinterpret_cast<PFN_vkDestroyInstance>(
        getProcAddress(VK_NULL_HANDLE, "vkDestroyInstance"));
    auto enumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        getProcAddress(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));

    if (createInstance == nullptr) {
        result.status = "unsupported";
        result.reason = "VK_CREATE_INSTANCE_MISSING";
        result.rayStatus = "unavailable";
        const std::string json = toJson(result);
        dlclose(library);
        return env->NewStringUTF(json.c_str());
    }

    uint32_t loaderVersion = VK_API_VERSION_1_0;
    if (enumerateInstanceVersion != nullptr) {
        uint32_t reportedVersion = VK_API_VERSION_1_0;
        if (enumerateInstanceVersion(&reportedVersion) == VK_SUCCESS) {
            loaderVersion = reportedVersion;
        }
    }
    const uint32_t requestedVersion = minVersion(loaderVersion, VK_API_VERSION_1_2);

    VkApplicationInfo applicationInfo{};
    applicationInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    applicationInfo.pApplicationName = "PULSE Runtime Capability Probe";
    applicationInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    applicationInfo.pEngineName = "PULSE";
    applicationInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    applicationInfo.apiVersion = requestedVersion;

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &applicationInfo;

    VkInstance instance = VK_NULL_HANDLE;
    const VkResult createResult = createInstance(&createInfo, nullptr, &instance);
    if (createResult != VK_SUCCESS || instance == VK_NULL_HANDLE) {
        result.status = "loader_available";
        result.reason = "VK_CREATE_INSTANCE_FAILED";
        result.rayStatus = "unavailable";
        const std::string json = toJson(result);
        dlclose(library);
        return env->NewStringUTF(json.c_str());
    }

    result.status = "instance_created";
    result.reason = "VK_INSTANCE_CREATED";
    auto destroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(
        getProcAddress(instance, "vkDestroyInstance"));
    if (destroyInstance == nullptr) destroyInstance = destroyInstanceGlobal;

    auto enumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(
        getProcAddress(instance, "vkEnumeratePhysicalDevices"));
    auto getPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        getProcAddress(instance, "vkGetPhysicalDeviceProperties"));
    auto getQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        getProcAddress(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto enumerateDeviceExtensions = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        getProcAddress(instance, "vkEnumerateDeviceExtensionProperties"));

    if (enumeratePhysicalDevices == nullptr || getPhysicalDeviceProperties == nullptr
        || getQueueFamilyProperties == nullptr || enumerateDeviceExtensions == nullptr) {
        result.reason = "VULKAN_PHYSICAL_DEVICE_FUNCTION_MISSING";
        if (destroyInstance != nullptr) destroyInstance(instance, nullptr);
        const std::string json = toJson(result);
        dlclose(library);
        return env->NewStringUTF(json.c_str());
    }

    uint32_t physicalDeviceCount = 0;
    VkResult enumerateResult = enumeratePhysicalDevices(instance, &physicalDeviceCount, nullptr);
    if (enumerateResult != VK_SUCCESS || physicalDeviceCount == 0) {
        result.status = "unsupported";
        result.reason = physicalDeviceCount == 0
            ? "NO_VULKAN_PHYSICAL_DEVICE" : "VK_ENUMERATE_PHYSICAL_DEVICES_FAILED";
        result.rayStatus = "unavailable";
        if (destroyInstance != nullptr) destroyInstance(instance, nullptr);
        const std::string json = toJson(result);
        dlclose(library);
        return env->NewStringUTF(json.c_str());
    }

    std::vector<VkPhysicalDevice> devices(physicalDeviceCount);
    enumerateResult = enumeratePhysicalDevices(instance, &physicalDeviceCount, devices.data());
    if (enumerateResult != VK_SUCCESS && enumerateResult != VK_INCOMPLETE) {
        result.reason = "VK_ENUMERATE_PHYSICAL_DEVICES_FAILED";
        if (destroyInstance != nullptr) destroyInstance(instance, nullptr);
        const std::string json = toJson(result);
        dlclose(library);
        return env->NewStringUTF(json.c_str());
    }
    devices.resize(physicalDeviceCount);
    result.deviceCount = physicalDeviceCount;
    result.status = "physical_device_queried";
    result.reason = "PHYSICAL_DEVICE_QUERY_COMPLETED";
    result.rayStatus = "unavailable";

    VkPhysicalDevice selectedComputeDevice = VK_NULL_HANDLE;
    uint32_t selectedQueueFamilyIndex = UINT32_MAX;
    uint32_t selectedDeviceVersion = 0;
    uint32_t highestEnumeratedVersion = VK_API_VERSION_1_0;

    // Select one device for all reported capabilities so queue and RT evidence
    // cannot accidentally be combined across different physical devices.
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties properties{};
        getPhysicalDeviceProperties(device, &properties);
        if (properties.apiVersion > highestEnumeratedVersion) {
            highestEnumeratedVersion = properties.apiVersion;
        }

        uint32_t queueCount = 0;
        getQueueFamilyProperties(device, &queueCount, nullptr);
        if (queueCount == 0) continue;

        std::vector<VkQueueFamilyProperties> queues(queueCount);
        getQueueFamilyProperties(device, &queueCount, queues.data());
        uint32_t computeQueueFamilyIndex = UINT32_MAX;
        for (uint32_t queueIndex = 0; queueIndex < queueCount; ++queueIndex) {
            const auto& queue = queues[queueIndex];
            if (queue.queueCount > 0 && (queue.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                computeQueueFamilyIndex = queueIndex;
                break;
            }
        }

        if (computeQueueFamilyIndex != UINT32_MAX
            && (selectedComputeDevice == VK_NULL_HANDLE
                || properties.apiVersion > selectedDeviceVersion)) {
            selectedComputeDevice = device;
            selectedQueueFamilyIndex = computeQueueFamilyIndex;
            selectedDeviceVersion = properties.apiVersion;
        }
    }

    if (selectedComputeDevice != VK_NULL_HANDLE) {
        result.computeQueueVerified = true;
        result.apiVersion = versionString(selectedDeviceVersion);
        result.status = "compute_queue_verified";
        result.reason = "COMPUTE_QUEUE_FAMILY_FOUND";

        runVectorAddComputeSmokeTest(
            instance, selectedComputeDevice, selectedQueueFamilyIndex,
            getProcAddress, &result, &quarantineNativeContext);
        if (result.commandSubmissionVerified) {
            result.status = "command_submitted";
            result.reason = "VULKAN_COMPUTE_SHADER_COMMAND_SUBMITTED";
        } else if (result.computeStatus != "not_run") {
            result.reason = result.computeReason;
        }

        uint32_t extensionCount = 0;
        VkResult extResult = enumerateDeviceExtensions(
            selectedComputeDevice, nullptr, &extensionCount, nullptr);
        if (extResult == VK_SUCCESS && extensionCount > 0) {
            std::vector<VkExtensionProperties> extensions(extensionCount);
            extResult = enumerateDeviceExtensions(
                selectedComputeDevice, nullptr, &extensionCount, extensions.data());
            if (extResult == VK_SUCCESS || extResult == VK_INCOMPLETE) {
                extensions.resize(extensionCount);
                const bool hasRayQuery =
                    hasExtension(extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME);
                const bool hasAccelerationStructure =
                    hasExtension(extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
                const bool hasDeferredHostOperations =
                    hasExtension(extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
                const bool hasBufferAddressExtension =
                    hasExtension(extensions, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
                const bool hasCoreBufferAddress =
                    selectedDeviceVersion >= VK_API_VERSION_1_2;

                if (hasRayQuery && hasAccelerationStructure && hasDeferredHostOperations
                    && (hasBufferAddressExtension || hasCoreBufferAddress)) {
                    result.rayStatus = "extensions_present";
                    // Feature structs are queried only when the selected physical device
                    // and the Vulkan instance both support Vulkan 1.2.
                    if (selectedDeviceVersion >= VK_API_VERSION_1_2
                        && requestedVersion >= VK_API_VERSION_1_2) {
                        auto getFeatures2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
                            getProcAddress(instance, "vkGetPhysicalDeviceFeatures2"));
                        if (getFeatures2 != nullptr) {
                            VkPhysicalDeviceBufferDeviceAddressFeatures bufferAddress{};
                            bufferAddress.sType =
                                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES;
                            VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration{};
                            acceleration.sType =
                                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
                            VkPhysicalDeviceRayQueryFeaturesKHR ray{};
                            ray.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;

                            VkPhysicalDeviceFeatures2 features{};
                            features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                            features.pNext = &ray;
                            ray.pNext = &acceleration;
                            acceleration.pNext = &bufferAddress;
                            getFeatures2(selectedComputeDevice, &features);

                            result.bufferDeviceAddress =
                                bufferAddress.bufferDeviceAddress == VK_TRUE;
                            result.accelerationStructure =
                                acceleration.accelerationStructure == VK_TRUE;
                            result.rayQuery = ray.rayQuery == VK_TRUE;
                            if (result.bufferDeviceAddress && result.accelerationStructure
                                && result.rayQuery) {
                                result.rayStatus = "features_verified";
                            }
                        }
                    }
                }
            }
        }
    } else {
        result.apiVersion = versionString(highestEnumeratedVersion);
        result.reason = "NO_COMPUTE_QUEUE_FAMILY_FOUND";
    }

    if (!quarantineNativeContext) {
        if (destroyInstance != nullptr) destroyInstance(instance, nullptr);
        dlclose(library);
    }
    const std::string json = toJson(result);
    return env->NewStringUTF(json.c_str());
}
