#include "pulse_vulkan_image_compute.h"
#include "pulse_image_transform_spv.h"
#include "pulse_image_reference.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

namespace {

constexpr uint32_t kWidth = PULSE_IMAGE_REFERENCE_WIDTH;
constexpr uint32_t kHeight = PULSE_IMAGE_REFERENCE_HEIGHT;
constexpr VkDeviceSize kTightRowBytes = PULSE_IMAGE_REFERENCE_TIGHT_ROW_BYTES;
constexpr VkDeviceSize kImageBytes = PULSE_IMAGE_REFERENCE_TIGHT_BUFFER_BYTES;

struct ImageFunctions {
    PFN_vkDestroyDevice destroyDevice = nullptr;
    PFN_vkGetDeviceQueue getDeviceQueue = nullptr;
    PFN_vkCreateBuffer createBuffer = nullptr;
    PFN_vkDestroyBuffer destroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements getBufferMemoryRequirements = nullptr;
    PFN_vkCreateImage createImage = nullptr;
    PFN_vkDestroyImage destroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements getImageMemoryRequirements = nullptr;
    PFN_vkBindImageMemory bindImageMemory = nullptr;
    PFN_vkAllocateMemory allocateMemory = nullptr;
    PFN_vkFreeMemory freeMemory = nullptr;
    PFN_vkBindBufferMemory bindBufferMemory = nullptr;
    PFN_vkMapMemory mapMemory = nullptr;
    PFN_vkUnmapMemory unmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges flushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges invalidateMappedMemoryRanges = nullptr;
    PFN_vkCreateImageView createImageView = nullptr;
    PFN_vkDestroyImageView destroyImageView = nullptr;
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
    PFN_vkCmdCopyBufferToImage cmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer cmdCopyImageToBuffer = nullptr;
    PFN_vkCmdBindPipeline cmdBindPipeline = nullptr;
    PFN_vkCmdBindDescriptorSets cmdBindDescriptorSets = nullptr;
    PFN_vkCmdDispatch cmdDispatch = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkCreateQueryPool createQueryPool = nullptr;
    PFN_vkDestroyQueryPool destroyQueryPool = nullptr;
    PFN_vkCmdResetQueryPool cmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp cmdWriteTimestamp = nullptr;
    PFN_vkGetQueryPoolResults getQueryPoolResults = nullptr;
};

struct MappedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    bool coherent = false;
};

struct ImageAllocation {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceSize allocationBytes = 0;
};

struct ImageResources {
    VkDevice device = VK_NULL_HANDLE;
    ImageFunctions* functions = nullptr;
    MappedBuffer upload;
    MappedBuffer readback;
    ImageAllocation input;
    ImageAllocation output;
    VkShaderModule shaderModule = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool timestampQueryPool = VK_NULL_HANDLE;
    bool keepAliveUntilProcessExit = false;

    void cleanupBuffer(MappedBuffer* buffer) {
        if (buffer->mapped != nullptr && buffer->memory != VK_NULL_HANDLE
            && functions->unmapMemory != nullptr) {
            functions->unmapMemory(device, buffer->memory);
            buffer->mapped = nullptr;
        }
        if (buffer->buffer != VK_NULL_HANDLE && functions->destroyBuffer != nullptr) {
            functions->destroyBuffer(device, buffer->buffer, nullptr);
            buffer->buffer = VK_NULL_HANDLE;
        }
        if (buffer->memory != VK_NULL_HANDLE && functions->freeMemory != nullptr) {
            functions->freeMemory(device, buffer->memory, nullptr);
            buffer->memory = VK_NULL_HANDLE;
        }
    }

    void cleanupImage(ImageAllocation* image) {
        if (image->view != VK_NULL_HANDLE && functions->destroyImageView != nullptr) {
            functions->destroyImageView(device, image->view, nullptr);
            image->view = VK_NULL_HANDLE;
        }
        if (image->image != VK_NULL_HANDLE && functions->destroyImage != nullptr) {
            functions->destroyImage(device, image->image, nullptr);
            image->image = VK_NULL_HANDLE;
        }
        if (image->memory != VK_NULL_HANDLE && functions->freeMemory != nullptr) {
            functions->freeMemory(device, image->memory, nullptr);
            image->memory = VK_NULL_HANDLE;
        }
    }

    ~ImageResources() {
        if (keepAliveUntilProcessExit || device == VK_NULL_HANDLE
            || functions == nullptr || functions->destroyDevice == nullptr) {
            return;
        }

        if (fence != VK_NULL_HANDLE && functions->destroyFence != nullptr) {
            functions->destroyFence(device, fence, nullptr);
        }
        if (timestampQueryPool != VK_NULL_HANDLE && functions->destroyQueryPool != nullptr) {
            functions->destroyQueryPool(device, timestampQueryPool, nullptr);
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
        cleanupImage(&input);
        cleanupImage(&output);
        cleanupBuffer(&upload);
        cleanupBuffer(&readback);
        functions->destroyDevice(device, nullptr);
    }
};

uint32_t findMemoryType(
    const VkPhysicalDeviceMemoryProperties& properties,
    uint32_t allowedBits,
    VkMemoryPropertyFlags required,
    VkMemoryPropertyFlags preferred
) {
    for (uint32_t index = 0; index < properties.memoryTypeCount; ++index) {
        if ((allowedBits & (1u << index)) == 0) continue;
        const VkMemoryPropertyFlags flags = properties.memoryTypes[index].propertyFlags;
        if ((flags & required) == required && (flags & preferred) == preferred) {
            return index;
        }
    }
    for (uint32_t index = 0; index < properties.memoryTypeCount; ++index) {
        if ((allowedBits & (1u << index)) == 0) continue;
        const VkMemoryPropertyFlags flags = properties.memoryTypes[index].propertyFlags;
        if ((flags & required) == required) return index;
    }
    return UINT32_MAX;
}

bool allocateMappedBuffer(
    ImageResources* resources,
    const VkPhysicalDeviceMemoryProperties& memoryProperties,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    MappedBuffer* output,
    std::string* failure
) {
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult status = resources->functions->createBuffer(
        resources->device, &bufferInfo, nullptr, &output->buffer);
    if (status != VK_SUCCESS || output->buffer == VK_NULL_HANDLE) {
        *failure = "VK_IMAGE_CREATE_STAGING_BUFFER_FAILED";
        return false;
    }

    VkMemoryRequirements requirements{};
    resources->functions->getBufferMemoryRequirements(
        resources->device, output->buffer, &requirements);
    const uint32_t memoryIndex = findMemoryType(
        memoryProperties, requirements.memoryTypeBits,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memoryIndex == UINT32_MAX) {
        *failure = "VK_IMAGE_NO_HOST_VISIBLE_STAGING_MEMORY";
        return false;
    }
    output->coherent = (memoryProperties.memoryTypes[memoryIndex].propertyFlags
        & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memoryIndex;
    status = resources->functions->allocateMemory(
        resources->device, &allocation, nullptr, &output->memory);
    if (status != VK_SUCCESS || output->memory == VK_NULL_HANDLE) {
        *failure = "VK_IMAGE_ALLOCATE_STAGING_MEMORY_FAILED";
        return false;
    }
    status = resources->functions->bindBufferMemory(
        resources->device, output->buffer, output->memory, 0);
    if (status != VK_SUCCESS) {
        *failure = "VK_IMAGE_BIND_STAGING_MEMORY_FAILED";
        return false;
    }
    status = resources->functions->mapMemory(
        resources->device, output->memory, 0, VK_WHOLE_SIZE, 0, &output->mapped);
    if (status != VK_SUCCESS || output->mapped == nullptr) {
        *failure = "VK_IMAGE_MAP_STAGING_MEMORY_FAILED";
        return false;
    }
    return true;
}

bool allocateImage(
    ImageResources* resources,
    const VkPhysicalDeviceMemoryProperties& memoryProperties,
    VkImageUsageFlags usage,
    ImageAllocation* output,
    std::string* failure
) {
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    imageInfo.extent = {kWidth, kHeight, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = usage;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkResult status = resources->functions->createImage(
        resources->device, &imageInfo, nullptr, &output->image);
    if (status != VK_SUCCESS || output->image == VK_NULL_HANDLE) {
        *failure = "VK_IMAGE_CREATE_IMAGE_FAILED";
        return false;
    }

    VkMemoryRequirements requirements{};
    resources->functions->getImageMemoryRequirements(
        resources->device, output->image, &requirements);
    output->allocationBytes = requirements.size;
    const uint32_t memoryIndex = findMemoryType(
        memoryProperties, requirements.memoryTypeBits, 0,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (memoryIndex == UINT32_MAX) {
        *failure = "VK_IMAGE_NO_COMPATIBLE_IMAGE_MEMORY";
        return false;
    }

    VkMemoryAllocateInfo allocation{};
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = memoryIndex;
    status = resources->functions->allocateMemory(
        resources->device, &allocation, nullptr, &output->memory);
    if (status != VK_SUCCESS || output->memory == VK_NULL_HANDLE) {
        *failure = "VK_IMAGE_ALLOCATE_IMAGE_MEMORY_FAILED";
        return false;
    }
    status = resources->functions->bindImageMemory(
        resources->device, output->image, output->memory, 0);
    if (status != VK_SUCCESS) {
        *failure = "VK_IMAGE_BIND_IMAGE_MEMORY_FAILED";
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = output->image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    status = resources->functions->createImageView(
        resources->device, &viewInfo, nullptr, &output->view);
    if (status != VK_SUCCESS || output->view == VK_NULL_HANDLE) {
        *failure = "VK_IMAGE_CREATE_IMAGE_VIEW_FAILED";
        return false;
    }
    return true;
}

}  // namespace

bool pulseRunImageTransformComputeSmokeTest(
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    PFN_vkGetInstanceProcAddr getProcAddress,
    bool requiredFormatFeaturesVerified,
    uint32_t queueTimestampValidBits,
    double timestampPeriodNs,
    PulseImageComputeResult* result,
    bool* quarantineNativeContext
) {
    if (result == nullptr || quarantineNativeContext == nullptr) return false;
    result->width = kWidth;
    result->height = kHeight;
    result->stagingBufferBytes = kImageBytes * 2u;
    result->timestampValidBits = queueTimestampValidBits;
    result->timestampPeriodNs = timestampPeriodNs;
    if (!requiredFormatFeaturesVerified) {
        result->status = "unsupported";
        result->reason = "RGBA8_OPTIMAL_STORAGE_AND_TRANSFER_FEATURES_NOT_VERIFIED";
        return false;
    }

    if (getProcAddress == nullptr || physicalDevice == VK_NULL_HANDLE) {
        result->status = "unsupported";
        result->reason = "VULKAN_IMAGE_PROBE_INPUT_UNAVAILABLE";
        return false;
    }

    auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(
        getProcAddress(VK_NULL_HANDLE, "vkCreateDevice"));
    auto getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        getProcAddress(VK_NULL_HANDLE, "vkGetDeviceProcAddr"));
    auto getPhysicalDeviceMemoryProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            getProcAddress(VK_NULL_HANDLE, "vkGetPhysicalDeviceMemoryProperties"));
    if (createDevice == nullptr || getDeviceProcAddr == nullptr
        || getPhysicalDeviceMemoryProperties == nullptr) {
        result->status = "unsupported";
        result->reason = "VULKAN_IMAGE_INSTANCE_ENTRY_POINT_MISSING";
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

    ImageFunctions functions;
    ImageResources resources;
    resources.functions = &functions;
    VkResult status = createDevice(physicalDevice, &deviceInfo, nullptr, &resources.device);
    if (status != VK_SUCCESS || resources.device == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_DEVICE_FAILED";
        return false;
    }

    functions.destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(
        getDeviceProcAddr(resources.device, "vkDestroyDevice"));
    if (functions.destroyDevice == nullptr) {
        resources.keepAliveUntilProcessExit = true;
        *quarantineNativeContext = true;
        result->status = "failed";
        result->reason = "VK_IMAGE_DESTROY_DEVICE_MISSING_CONTEXT_QUARANTINED";
        return false;
    }

#define PULSE_LOAD_IMAGE_DEVICE(member, type, symbol)     functions.member = reinterpret_cast<type>(getDeviceProcAddr(resources.device, symbol));     if (functions.member == nullptr) {         result->status = "unsupported";         result->reason = "VULKAN_IMAGE_ENTRY_POINT_MISSING_" symbol;         return false;     }

    PULSE_LOAD_IMAGE_DEVICE(getDeviceQueue, PFN_vkGetDeviceQueue, "vkGetDeviceQueue")
    PULSE_LOAD_IMAGE_DEVICE(createBuffer, PFN_vkCreateBuffer, "vkCreateBuffer")
    PULSE_LOAD_IMAGE_DEVICE(destroyBuffer, PFN_vkDestroyBuffer, "vkDestroyBuffer")
    PULSE_LOAD_IMAGE_DEVICE(getBufferMemoryRequirements, PFN_vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements")
    PULSE_LOAD_IMAGE_DEVICE(createImage, PFN_vkCreateImage, "vkCreateImage")
    PULSE_LOAD_IMAGE_DEVICE(destroyImage, PFN_vkDestroyImage, "vkDestroyImage")
    PULSE_LOAD_IMAGE_DEVICE(getImageMemoryRequirements, PFN_vkGetImageMemoryRequirements, "vkGetImageMemoryRequirements")
    PULSE_LOAD_IMAGE_DEVICE(bindImageMemory, PFN_vkBindImageMemory, "vkBindImageMemory")
    PULSE_LOAD_IMAGE_DEVICE(allocateMemory, PFN_vkAllocateMemory, "vkAllocateMemory")
    PULSE_LOAD_IMAGE_DEVICE(freeMemory, PFN_vkFreeMemory, "vkFreeMemory")
    PULSE_LOAD_IMAGE_DEVICE(bindBufferMemory, PFN_vkBindBufferMemory, "vkBindBufferMemory")
    PULSE_LOAD_IMAGE_DEVICE(mapMemory, PFN_vkMapMemory, "vkMapMemory")
    PULSE_LOAD_IMAGE_DEVICE(unmapMemory, PFN_vkUnmapMemory, "vkUnmapMemory")
    PULSE_LOAD_IMAGE_DEVICE(flushMappedMemoryRanges, PFN_vkFlushMappedMemoryRanges, "vkFlushMappedMemoryRanges")
    PULSE_LOAD_IMAGE_DEVICE(invalidateMappedMemoryRanges, PFN_vkInvalidateMappedMemoryRanges, "vkInvalidateMappedMemoryRanges")
    PULSE_LOAD_IMAGE_DEVICE(createImageView, PFN_vkCreateImageView, "vkCreateImageView")
    PULSE_LOAD_IMAGE_DEVICE(destroyImageView, PFN_vkDestroyImageView, "vkDestroyImageView")
    PULSE_LOAD_IMAGE_DEVICE(createShaderModule, PFN_vkCreateShaderModule, "vkCreateShaderModule")
    PULSE_LOAD_IMAGE_DEVICE(destroyShaderModule, PFN_vkDestroyShaderModule, "vkDestroyShaderModule")
    PULSE_LOAD_IMAGE_DEVICE(createDescriptorSetLayout, PFN_vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout")
    PULSE_LOAD_IMAGE_DEVICE(destroyDescriptorSetLayout, PFN_vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout")
    PULSE_LOAD_IMAGE_DEVICE(createPipelineLayout, PFN_vkCreatePipelineLayout, "vkCreatePipelineLayout")
    PULSE_LOAD_IMAGE_DEVICE(destroyPipelineLayout, PFN_vkDestroyPipelineLayout, "vkDestroyPipelineLayout")
    PULSE_LOAD_IMAGE_DEVICE(createComputePipelines, PFN_vkCreateComputePipelines, "vkCreateComputePipelines")
    PULSE_LOAD_IMAGE_DEVICE(destroyPipeline, PFN_vkDestroyPipeline, "vkDestroyPipeline")
    PULSE_LOAD_IMAGE_DEVICE(createDescriptorPool, PFN_vkCreateDescriptorPool, "vkCreateDescriptorPool")
    PULSE_LOAD_IMAGE_DEVICE(destroyDescriptorPool, PFN_vkDestroyDescriptorPool, "vkDestroyDescriptorPool")
    PULSE_LOAD_IMAGE_DEVICE(allocateDescriptorSets, PFN_vkAllocateDescriptorSets, "vkAllocateDescriptorSets")
    PULSE_LOAD_IMAGE_DEVICE(updateDescriptorSets, PFN_vkUpdateDescriptorSets, "vkUpdateDescriptorSets")
    PULSE_LOAD_IMAGE_DEVICE(createCommandPool, PFN_vkCreateCommandPool, "vkCreateCommandPool")
    PULSE_LOAD_IMAGE_DEVICE(destroyCommandPool, PFN_vkDestroyCommandPool, "vkDestroyCommandPool")
    PULSE_LOAD_IMAGE_DEVICE(allocateCommandBuffers, PFN_vkAllocateCommandBuffers, "vkAllocateCommandBuffers")
    PULSE_LOAD_IMAGE_DEVICE(beginCommandBuffer, PFN_vkBeginCommandBuffer, "vkBeginCommandBuffer")
    PULSE_LOAD_IMAGE_DEVICE(endCommandBuffer, PFN_vkEndCommandBuffer, "vkEndCommandBuffer")
    PULSE_LOAD_IMAGE_DEVICE(cmdPipelineBarrier, PFN_vkCmdPipelineBarrier, "vkCmdPipelineBarrier")
    PULSE_LOAD_IMAGE_DEVICE(cmdCopyBufferToImage, PFN_vkCmdCopyBufferToImage, "vkCmdCopyBufferToImage")
    PULSE_LOAD_IMAGE_DEVICE(cmdCopyImageToBuffer, PFN_vkCmdCopyImageToBuffer, "vkCmdCopyImageToBuffer")
    PULSE_LOAD_IMAGE_DEVICE(cmdBindPipeline, PFN_vkCmdBindPipeline, "vkCmdBindPipeline")
    PULSE_LOAD_IMAGE_DEVICE(cmdBindDescriptorSets, PFN_vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets")
    PULSE_LOAD_IMAGE_DEVICE(cmdDispatch, PFN_vkCmdDispatch, "vkCmdDispatch")
    PULSE_LOAD_IMAGE_DEVICE(createFence, PFN_vkCreateFence, "vkCreateFence")
    PULSE_LOAD_IMAGE_DEVICE(destroyFence, PFN_vkDestroyFence, "vkDestroyFence")
    PULSE_LOAD_IMAGE_DEVICE(queueSubmit, PFN_vkQueueSubmit, "vkQueueSubmit")
    PULSE_LOAD_IMAGE_DEVICE(waitForFences, PFN_vkWaitForFences, "vkWaitForFences")

#undef PULSE_LOAD_IMAGE_DEVICE

    // Timestamp queries are optional: their absence must never block image compute.
    functions.createQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>(
        getDeviceProcAddr(resources.device, "vkCreateQueryPool"));
    functions.destroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>(
        getDeviceProcAddr(resources.device, "vkDestroyQueryPool"));
    functions.cmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>(
        getDeviceProcAddr(resources.device, "vkCmdResetQueryPool"));
    functions.cmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(
        getDeviceProcAddr(resources.device, "vkCmdWriteTimestamp"));
    functions.getQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>(
        getDeviceProcAddr(resources.device, "vkGetQueryPoolResults"));

    if (queueTimestampValidBits == 0 || !std::isfinite(timestampPeriodNs)
        || timestampPeriodNs <= 0.0) {
        result->gpuTimestampStatus = "unsupported";
        result->gpuTimestampReason = queueTimestampValidBits == 0
            ? "QUEUE_FAMILY_TIMESTAMP_VALID_BITS_ZERO"
            : "TIMESTAMP_PERIOD_NOT_FINITE_OR_POSITIVE";
    } else if (functions.createQueryPool == nullptr
        || functions.destroyQueryPool == nullptr
        || functions.cmdResetQueryPool == nullptr
        || functions.cmdWriteTimestamp == nullptr
        || functions.getQueryPoolResults == nullptr) {
        result->gpuTimestampStatus = "unsupported";
        result->gpuTimestampReason = "VULKAN_TIMESTAMP_ENTRY_POINT_MISSING";
    } else {
        VkQueryPoolCreateInfo queryPoolInfo{};
        queryPoolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        queryPoolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryPoolInfo.queryCount = 2;
        const VkResult queryPoolStatus = functions.createQueryPool(
            resources.device, &queryPoolInfo, nullptr, &resources.timestampQueryPool);
        if (queryPoolStatus == VK_SUCCESS
            && resources.timestampQueryPool != VK_NULL_HANDLE) {
            result->gpuTimestampStatus = "not_available";
            result->gpuTimestampReason = "GPU_TIMESTAMP_QUERY_POOL_READY_BUT_NOT_SUBMITTED";
        } else {
            result->gpuTimestampStatus = "failed";
            result->gpuTimestampReason = "VK_CREATE_TIMESTAMP_QUERY_POOL_FAILED";
        }
    }

    VkQueue queue = VK_NULL_HANDLE;
    functions.getDeviceQueue(resources.device, queueFamilyIndex, 0, &queue);
    if (queue == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_GET_DEVICE_QUEUE_RETURNED_NULL";
        return false;
    }

    VkPhysicalDeviceMemoryProperties memoryProperties{};
    getPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
    std::string failure;
    if (!allocateMappedBuffer(
        &resources, memoryProperties, kImageBytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &resources.upload, &failure)
        || !allocateMappedBuffer(
        &resources, memoryProperties, kImageBytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT, &resources.readback, &failure)) {
        result->status = "unsupported";
        result->reason = failure;
        return false;
    }

    if (!pulseInitializeImageTransformReference(
        static_cast<uint8_t*>(resources.upload.mapped),
        static_cast<size_t>(kImageBytes),
        kWidth, kHeight, static_cast<size_t>(kTightRowBytes))) {
        result->status = "failed";
        result->reason = "CPU_IMAGE_REFERENCE_INITIALIZATION_FAILED";
        return false;
    }
    std::memset(resources.readback.mapped, 0, static_cast<size_t>(kImageBytes));

    if (!resources.upload.coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = resources.upload.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        status = functions.flushMappedMemoryRanges(resources.device, 1, &range);
        if (status != VK_SUCCESS) {
            result->status = "failed";
            result->reason = "VK_IMAGE_FLUSH_STAGING_MEMORY_FAILED";
            return false;
        }
    }

    const VkImageUsageFlags inputUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags outputUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!allocateImage(&resources, memoryProperties, inputUsage, &resources.input, &failure)
        || !allocateImage(&resources, memoryProperties, outputUsage, &resources.output, &failure)) {
        result->status = "unsupported";
        result->reason = failure;
        return false;
    }
    result->inputImageAllocationBytes = resources.input.allocationBytes;
    result->outputImageAllocationBytes = resources.output.allocationBytes;

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = kPulseImageTransformSpvByteSize;
    shaderInfo.pCode = kPulseImageTransformSpv;
    status = functions.createShaderModule(
        resources.device, &shaderInfo, nullptr, &resources.shaderModule);
    if (status != VK_SUCCESS || resources.shaderModule == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_SHADER_MODULE_FAILED";
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[2]{};
    for (uint32_t index = 0; index < 2; ++index) {
        bindings[index].binding = index;
        bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[index].descriptorCount = 1;
        bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo descriptorLayoutInfo{};
    descriptorLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    descriptorLayoutInfo.bindingCount = 2;
    descriptorLayoutInfo.pBindings = bindings;
    status = functions.createDescriptorSetLayout(
        resources.device, &descriptorLayoutInfo, nullptr, &resources.descriptorSetLayout);
    if (status != VK_SUCCESS || resources.descriptorSetLayout == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_DESCRIPTOR_LAYOUT_FAILED";
        return false;
    }

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &resources.descriptorSetLayout;
    status = functions.createPipelineLayout(
        resources.device, &pipelineLayoutInfo, nullptr, &resources.pipelineLayout);
    if (status != VK_SUCCESS || resources.pipelineLayout == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_PIPELINE_LAYOUT_FAILED";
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
    status = functions.createComputePipelines(
        resources.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &resources.pipeline);
    if (status != VK_SUCCESS || resources.pipeline == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_COMPUTE_PIPELINE_FAILED";
        return false;
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    poolSize.descriptorCount = 2;
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    status = functions.createDescriptorPool(
        resources.device, &poolInfo, nullptr, &resources.descriptorPool);
    if (status != VK_SUCCESS || resources.descriptorPool == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_DESCRIPTOR_POOL_FAILED";
        return false;
    }

    VkDescriptorSetAllocateInfo descriptorAllocateInfo{};
    descriptorAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    descriptorAllocateInfo.descriptorPool = resources.descriptorPool;
    descriptorAllocateInfo.descriptorSetCount = 1;
    descriptorAllocateInfo.pSetLayouts = &resources.descriptorSetLayout;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    status = functions.allocateDescriptorSets(
        resources.device, &descriptorAllocateInfo, &descriptorSet);
    if (status != VK_SUCCESS || descriptorSet == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_ALLOCATE_DESCRIPTOR_SET_FAILED";
        return false;
    }

    VkDescriptorImageInfo imageInfos[2]{};
    imageInfos[0].imageView = resources.input.view;
    imageInfos[0].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    imageInfos[1].imageView = resources.output.view;
    imageInfos[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet descriptorWrites[2]{};
    for (uint32_t index = 0; index < 2; ++index) {
        descriptorWrites[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrites[index].dstSet = descriptorSet;
        descriptorWrites[index].dstBinding = index;
        descriptorWrites[index].descriptorCount = 1;
        descriptorWrites[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        descriptorWrites[index].pImageInfo = &imageInfos[index];
    }
    functions.updateDescriptorSets(resources.device, 2, descriptorWrites, 0, nullptr);

    VkCommandPoolCreateInfo commandPoolInfo{};
    commandPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commandPoolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    commandPoolInfo.queueFamilyIndex = queueFamilyIndex;
    status = functions.createCommandPool(
        resources.device, &commandPoolInfo, nullptr, &resources.commandPool);
    if (status != VK_SUCCESS || resources.commandPool == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_COMMAND_POOL_FAILED";
        return false;
    }

    VkCommandBufferAllocateInfo commandAllocateInfo{};
    commandAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandAllocateInfo.commandPool = resources.commandPool;
    commandAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandAllocateInfo.commandBufferCount = 1;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    status = functions.allocateCommandBuffers(
        resources.device, &commandAllocateInfo, &commandBuffer);
    if (status != VK_SUCCESS || commandBuffer == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_ALLOCATE_COMMAND_BUFFER_FAILED";
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    status = functions.beginCommandBuffer(commandBuffer, &beginInfo);
    if (status != VK_SUCCESS) {
        result->status = "failed";
        result->reason = "VK_IMAGE_BEGIN_COMMAND_BUFFER_FAILED";
        return false;
    }

    VkImageMemoryBarrier initialBarriers[2]{};
    initialBarriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    initialBarriers[0].srcAccessMask = 0;
    initialBarriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    initialBarriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    initialBarriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    initialBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initialBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initialBarriers[0].image = resources.input.image;
    initialBarriers[0].subresourceRange = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    initialBarriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    initialBarriers[1].srcAccessMask = 0;
    initialBarriers[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    initialBarriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    initialBarriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
    initialBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initialBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    initialBarriers[1].image = resources.output.image;
    initialBarriers[1].subresourceRange = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    functions.cmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        2, initialBarriers);

    VkBufferImageCopy uploadRegion{};
    uploadRegion.bufferOffset = 0;
    uploadRegion.bufferRowLength = 0;
    uploadRegion.bufferImageHeight = 0;
    uploadRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    uploadRegion.imageOffset = {0, 0, 0};
    uploadRegion.imageExtent = {kWidth, kHeight, 1};
    functions.cmdCopyBufferToImage(
        commandBuffer, resources.upload.buffer, resources.input.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &uploadRegion);

    VkImageMemoryBarrier inputToCompute{};
    inputToCompute.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    inputToCompute.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    inputToCompute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    inputToCompute.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    inputToCompute.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    inputToCompute.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    inputToCompute.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    inputToCompute.image = resources.input.image;
    inputToCompute.subresourceRange = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    functions.cmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &inputToCompute);

    functions.cmdBindPipeline(
        commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, resources.pipeline);
    functions.cmdBindDescriptorSets(
        commandBuffer,
        VK_PIPELINE_BIND_POINT_COMPUTE,
        resources.pipelineLayout,
        0, 1, &descriptorSet, 0, nullptr);
    if (resources.timestampQueryPool != VK_NULL_HANDLE) {
        functions.cmdResetQueryPool(commandBuffer, resources.timestampQueryPool, 0, 2);
        functions.cmdWriteTimestamp(
            commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            resources.timestampQueryPool, 0);
    }
    functions.cmdDispatch(commandBuffer, 2, 2, 1);
    if (resources.timestampQueryPool != VK_NULL_HANDLE) {
        functions.cmdWriteTimestamp(
            commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            resources.timestampQueryPool, 1);
    }

    VkImageMemoryBarrier outputToTransfer{};
    outputToTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    outputToTransfer.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    outputToTransfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    outputToTransfer.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    outputToTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    outputToTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    outputToTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    outputToTransfer.image = resources.output.image;
    outputToTransfer.subresourceRange = {
        VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1
    };
    functions.cmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &outputToTransfer);

    VkBufferImageCopy readbackRegion{};
    readbackRegion.bufferOffset = 0;
    readbackRegion.bufferRowLength = 0;
    readbackRegion.bufferImageHeight = 0;
    readbackRegion.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    readbackRegion.imageOffset = {0, 0, 0};
    readbackRegion.imageExtent = {kWidth, kHeight, 1};
    functions.cmdCopyImageToBuffer(
        commandBuffer, resources.output.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        resources.readback.buffer, 1, &readbackRegion);

    VkBufferMemoryBarrier readbackBarrier{};
    readbackBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    readbackBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readbackBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readbackBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readbackBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readbackBarrier.buffer = resources.readback.buffer;
    readbackBarrier.offset = 0;
    readbackBarrier.size = VK_WHOLE_SIZE;
    functions.cmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0, 0, nullptr, 1, &readbackBarrier, 0, nullptr);

    status = functions.endCommandBuffer(commandBuffer);
    if (status != VK_SUCCESS) {
        result->status = "failed";
        result->reason = "VK_IMAGE_END_COMMAND_BUFFER_FAILED";
        return false;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    status = functions.createFence(resources.device, &fenceInfo, nullptr, &resources.fence);
    if (status != VK_SUCCESS || resources.fence == VK_NULL_HANDLE) {
        result->status = "failed";
        result->reason = "VK_IMAGE_CREATE_FENCE_FAILED";
        return false;
    }

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    const auto submitStart = std::chrono::steady_clock::now();
    status = functions.queueSubmit(queue, 1, &submitInfo, resources.fence);
    if (status != VK_SUCCESS) {
        if (resources.timestampQueryPool != VK_NULL_HANDLE) {
            result->gpuTimestampStatus = "failed";
            result->gpuTimestampReason = "VK_TIMESTAMP_QUEUE_SUBMIT_FAILED";
        }
        result->status = "failed";
        result->reason = "VK_IMAGE_QUEUE_SUBMIT_FAILED";
        return false;
    }
    if (resources.timestampQueryPool != VK_NULL_HANDLE) {
        result->gpuTimestampStatus = "pending";
        result->gpuTimestampReason = "GPU_TIMESTAMP_QUERY_AWAITING_FENCE";
    }
    status = functions.waitForFences(
        resources.device, 1, &resources.fence, VK_TRUE, 1000000000ULL);
    const auto submitEnd = std::chrono::steady_clock::now();
    result->hostSubmitToFenceDurationNs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            submitEnd - submitStart).count());
    if (status != VK_SUCCESS) {
        if (resources.timestampQueryPool != VK_NULL_HANDLE) {
            result->gpuTimestampStatus = "failed";
            result->gpuTimestampReason = "GPU_TIMESTAMP_FENCE_DID_NOT_COMPLETE";
        }
        resources.keepAliveUntilProcessExit = true;
        *quarantineNativeContext = true;
        result->status = "failed";
        result->reason = status == VK_TIMEOUT
            ? "VK_IMAGE_FENCE_TIMEOUT_CONTEXT_QUARANTINED"
            : "VK_IMAGE_FENCE_WAIT_FAILED_CONTEXT_QUARANTINED";
        return false;
    }

    result->dispatchCompleted = true;
    result->status = "dispatch_completed";

    if (resources.timestampQueryPool != VK_NULL_HANDLE) {
        uint64_t timestamps[2] = {0, 0};
        const VkResult queryResult = functions.getQueryPoolResults(
            resources.device, resources.timestampQueryPool, 0, 2,
            sizeof(timestamps), timestamps, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT);
        if (queryResult != VK_SUCCESS) {
            result->gpuTimestampStatus = "failed";
            result->gpuTimestampReason = "VK_GET_TIMESTAMP_QUERY_RESULTS_FAILED";
        } else {
            const uint64_t timestampMask = queueTimestampValidBits >= 64
                ? std::numeric_limits<uint64_t>::max()
                : ((uint64_t{1} << queueTimestampValidBits) - 1u);
            const uint64_t elapsedTicks = (timestamps[1] - timestamps[0]) & timestampMask;
            const long double elapsedNs =
                static_cast<long double>(elapsedTicks)
                * static_cast<long double>(timestampPeriodNs);
            if (elapsedTicks == 0) {
                result->gpuTimestampStatus = "below_resolution";
                result->gpuTimestampReason = "GPU_TIMESTAMP_DELTA_BELOW_RESOLUTION";
            } else if (!std::isfinite(elapsedNs) || elapsedNs > static_cast<long double>(
                std::numeric_limits<double>::max())) {
                result->gpuTimestampStatus = "failed";
                result->gpuTimestampReason = "GPU_TIMESTAMP_DURATION_OVERFLOW";
            } else {
                result->gpuTimestampDurationNs = static_cast<double>(elapsedNs);
                if (result->gpuTimestampDurationNs <= 0.0) {
                    result->gpuTimestampStatus = "below_resolution";
                    result->gpuTimestampReason = "GPU_TIMESTAMP_DURATION_UNREPRESENTABLE";
                } else {
                    result->gpuTimestampStatus = "measured";
                    result->gpuTimestampReason = "GPU_TIMESTAMP_DURATION_MEASURED";
                }
            }
        }
    }
    if (!resources.readback.coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = resources.readback.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        status = functions.invalidateMappedMemoryRanges(resources.device, 1, &range);
        if (status != VK_SUCCESS) {
            result->status = "failed";
            result->reason = "VK_IMAGE_INVALIDATE_READBACK_FAILED";
            return false;
        }
    }

    const auto cpuStart = std::chrono::steady_clock::now();
    const bool match = pulseValidateImageTransformReference(
        static_cast<const uint8_t*>(resources.upload.mapped),
        static_cast<size_t>(kImageBytes),
        static_cast<size_t>(kTightRowBytes),
        static_cast<const uint8_t*>(resources.readback.mapped),
        static_cast<size_t>(kImageBytes),
        static_cast<size_t>(kTightRowBytes),
        kWidth, kHeight,
        &result->mismatchX, &result->mismatchY, &result->mismatchChannel);
    const auto cpuEnd = std::chrono::steady_clock::now();
    result->cpuReferenceValidationDurationNs = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            cpuEnd - cpuStart).count());
    if (!match) {
        result->status = "readback_mismatch";
        result->reason = "RGBA8_GPU_IMAGE_OUTPUT_DID_NOT_MATCH_CPU_REFERENCE";
        return false;
    }

    result->status = "readback_verified";
    result->reason = "ALL_RGBA8_IMAGE_PIXELS_MATCHED_CPU_REFERENCE";
    result->readbackVerified = true;
    result->pixelsValidated = kWidth * kHeight;
    return true;
}
