#include <vulkan/vulkan.h>
#include <jni.h>

#include <dlfcn.h>
#include <cstdint>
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
        << ",\"rayTracing\":{"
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

bool submitEmptyCommandBuffer(
    VkInstance instance,
    VkPhysicalDevice physicalDevice,
    uint32_t queueFamilyIndex,
    PFN_vkGetInstanceProcAddr getProcAddress,
    std::string* failureReason,
    bool* quarantineNativeContext
) {
    auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(
        getProcAddress(instance, "vkCreateDevice"));
    auto getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        getProcAddress(instance, "vkGetDeviceProcAddr"));
    if (createDevice == nullptr || getDeviceProcAddr == nullptr) {
        *failureReason = "LOGICAL_DEVICE_ENTRY_POINT_MISSING";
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

    VkDevice device = VK_NULL_HANDLE;
    const VkResult deviceResult = createDevice(physicalDevice, &deviceInfo, nullptr, &device);
    if (deviceResult != VK_SUCCESS || device == VK_NULL_HANDLE) {
        *failureReason = "VK_CREATE_DEVICE_FAILED";
        return false;
    }

    auto destroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(
        getDeviceProcAddr(device, "vkDestroyDevice"));
    auto getDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(
        getDeviceProcAddr(device, "vkGetDeviceQueue"));
    auto createCommandPool = reinterpret_cast<PFN_vkCreateCommandPool>(
        getDeviceProcAddr(device, "vkCreateCommandPool"));
    auto destroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(
        getDeviceProcAddr(device, "vkDestroyCommandPool"));
    auto allocateCommandBuffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(
        getDeviceProcAddr(device, "vkAllocateCommandBuffers"));
    auto beginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>(
        getDeviceProcAddr(device, "vkBeginCommandBuffer"));
    auto endCommandBuffer = reinterpret_cast<PFN_vkEndCommandBuffer>(
        getDeviceProcAddr(device, "vkEndCommandBuffer"));
    auto createFence = reinterpret_cast<PFN_vkCreateFence>(
        getDeviceProcAddr(device, "vkCreateFence"));
    auto destroyFence = reinterpret_cast<PFN_vkDestroyFence>(
        getDeviceProcAddr(device, "vkDestroyFence"));
    auto queueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(
        getDeviceProcAddr(device, "vkQueueSubmit"));
    auto waitForFences = reinterpret_cast<PFN_vkWaitForFences>(
        getDeviceProcAddr(device, "vkWaitForFences"));

    if (destroyDevice == nullptr) {
        *failureReason = "VK_DESTROY_DEVICE_ENTRY_POINT_MISSING_CONTEXT_QUARANTINED";
        *quarantineNativeContext = true;
        return false;
    }
    if (getDeviceQueue == nullptr || createCommandPool == nullptr
        || destroyCommandPool == nullptr || allocateCommandBuffers == nullptr
        || beginCommandBuffer == nullptr || endCommandBuffer == nullptr
        || createFence == nullptr || destroyFence == nullptr || queueSubmit == nullptr
        || waitForFences == nullptr) {
        *failureReason = "VULKAN_DEVICE_COMMAND_ENTRY_POINT_MISSING";
        destroyDevice(device, nullptr);
        return false;
    }

    VkQueue queue = VK_NULL_HANDLE;
    getDeviceQueue(device, queueFamilyIndex, 0, &queue);
    if (queue == VK_NULL_HANDLE) {
        *failureReason = "VK_GET_DEVICE_QUEUE_RETURNED_NULL";
        destroyDevice(device, nullptr);
        return false;
    }

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = queueFamilyIndex;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkResult operationResult = createCommandPool(device, &poolInfo, nullptr, &commandPool);
    if (operationResult != VK_SUCCESS || commandPool == VK_NULL_HANDLE) {
        *failureReason = "VK_CREATE_COMMAND_POOL_FAILED";
        destroyDevice(device, nullptr);
        return false;
    }

    VkCommandBufferAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocateInfo.commandPool = commandPool;
    allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocateInfo.commandBufferCount = 1;

    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    operationResult = allocateCommandBuffers(device, &allocateInfo, &commandBuffer);
    if (operationResult != VK_SUCCESS || commandBuffer == VK_NULL_HANDLE) {
        *failureReason = "VK_ALLOCATE_COMMAND_BUFFER_FAILED";
        destroyCommandPool(device, commandPool, nullptr);
        destroyDevice(device, nullptr);
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    operationResult = beginCommandBuffer(commandBuffer, &beginInfo);
    if (operationResult != VK_SUCCESS) {
        *failureReason = "VK_BEGIN_COMMAND_BUFFER_FAILED";
        destroyCommandPool(device, commandPool, nullptr);
        destroyDevice(device, nullptr);
        return false;
    }

    operationResult = endCommandBuffer(commandBuffer);
    if (operationResult != VK_SUCCESS) {
        *failureReason = "VK_END_COMMAND_BUFFER_FAILED";
        destroyCommandPool(device, commandPool, nullptr);
        destroyDevice(device, nullptr);
        return false;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    operationResult = createFence(device, &fenceInfo, nullptr, &fence);
    if (operationResult != VK_SUCCESS || fence == VK_NULL_HANDLE) {
        *failureReason = "VK_CREATE_FENCE_FAILED";
        destroyCommandPool(device, commandPool, nullptr);
        destroyDevice(device, nullptr);
        return false;
    }

    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    operationResult = queueSubmit(queue, 1, &submitInfo, fence);
    if (operationResult != VK_SUCCESS) {
        *failureReason = "VK_QUEUE_SUBMIT_FAILED";
        destroyFence(device, fence, nullptr);
        destroyCommandPool(device, commandPool, nullptr);
        destroyDevice(device, nullptr);
        return false;
    }

    // One-second hard ceiling: capability probing must never wait indefinitely.
    operationResult = waitForFences(device, 1, &fence, VK_TRUE, 1000000000ULL);
    if (operationResult != VK_SUCCESS) {
        // A submitted command buffer may still reference its pool/device. Do not
        // destroy in-flight Vulkan objects after a timeout or device error.
        // Quarantine this one probe context until process exit instead.
        *quarantineNativeContext = true;
        *failureReason = operationResult == VK_TIMEOUT
            ? "VK_COMMAND_SUBMISSION_TIMEOUT_CONTEXT_QUARANTINED"
            : "VK_FENCE_WAIT_FAILED_CONTEXT_QUARANTINED";
        return false;
    }

    *failureReason = "EMPTY_COMMAND_BUFFER_SUBMITTED_AND_FENCE_SIGNALED";
    destroyFence(device, fence, nullptr);
    destroyCommandPool(device, commandPool, nullptr);
    destroyDevice(device, nullptr);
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

        std::string submissionReason;
        result.commandSubmissionVerified = submitEmptyCommandBuffer(
            instance, selectedComputeDevice, selectedQueueFamilyIndex,
            getProcAddress, &submissionReason, &quarantineNativeContext);
        result.reason = submissionReason;
        if (result.commandSubmissionVerified) {
            result.status = "command_submitted";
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
