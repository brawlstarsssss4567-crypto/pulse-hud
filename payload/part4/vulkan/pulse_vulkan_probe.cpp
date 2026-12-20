#include <vulkan/vulkan.h>
#include "pulse_vector_add_spv.h"
#include "pulse_vulkan_compute.h"
#include "pulse_vulkan_image_compute.h"
#include <jni.h>

#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <iomanip>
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
    PulseComputeExecutionResult compute;
    PulseImageComputeResult imageCompute;
    std::string imageFormatStatus = "not_probed";
    bool imageFormatQueried = false;
    bool imageStorageSupported = false;
    bool imageTransferSourceSupported = false;
    bool imageTransferDestinationSupported = false;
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
        << "\"status\":\"" << result.compute.status << "\","
        << "\"reason\":\"" << result.compute.reason << "\","
        << "\"dispatchCompleted\":" << (result.compute.dispatchCompleted ? "true" : "false") << ","
        << "\"readbackVerified\":" << (result.compute.readbackVerified ? "true" : "false") << ","
        << "\"elementsValidated\":" << result.compute.elementsValidated << ","
        << "\"bufferBytes\":" << result.compute.bufferBytes << ","
        << "\"hostSubmitToFenceDurationNs\":" << result.compute.hostSubmitToFenceDurationNs << ","
        << "\"cpuReferenceValidationDurationNs\":" << result.compute.cpuReferenceValidationDurationNs
        << "},\"imageComputeFormat\":{"
        << "\"format\":\"VK_FORMAT_R8G8B8A8_UNORM\","
        << "\"status\":\"" << result.imageFormatStatus << "\","
        << "\"queried\":" << (result.imageFormatQueried ? "true" : "false") << ","
        << "\"storageImageSupported\":" << (result.imageStorageSupported ? "true" : "false") << ","
        << "\"transferSourceSupported\":" << (result.imageTransferSourceSupported ? "true" : "false") << ","
        << "\"transferDestinationSupported\":" << (result.imageTransferDestinationSupported ? "true" : "false")
        << "},\"imageCompute\":{"
        << "\"shaderId\":\"PULSE_IMAGE_TRANSFORM_COMPUTE_SHADER_V1\","
        << "\"status\":\"" << result.imageCompute.status << "\","
        << "\"reason\":\"" << result.imageCompute.reason << "\","
        << "\"dispatchCompleted\":" << (result.imageCompute.dispatchCompleted ? "true" : "false") << ","
        << "\"readbackVerified\":" << (result.imageCompute.readbackVerified ? "true" : "false") << ","
        << "\"width\":" << result.imageCompute.width << ","
        << "\"height\":" << result.imageCompute.height << ","
        << "\"pixelsValidated\":" << result.imageCompute.pixelsValidated << ","
        << "\"mismatchX\":" << result.imageCompute.mismatchX << ","
        << "\"mismatchY\":" << result.imageCompute.mismatchY << ","
        << "\"mismatchChannel\":" << result.imageCompute.mismatchChannel << ","
        << "\"stagingBufferBytes\":" << result.imageCompute.stagingBufferBytes << ","
        << "\"inputImageAllocationBytes\":" << result.imageCompute.inputImageAllocationBytes << ","
        << "\"outputImageAllocationBytes\":" << result.imageCompute.outputImageAllocationBytes << ","
        << "\"hostSubmitToFenceDurationNs\":" << result.imageCompute.hostSubmitToFenceDurationNs << ","
        << "\"cpuReferenceValidationDurationNs\":" << result.imageCompute.cpuReferenceValidationDurationNs << ","
        << "\"gpuTimestampStatus\":\"" << result.imageCompute.gpuTimestampStatus << "\","
        << "\"gpuTimestampReason\":\"" << result.imageCompute.gpuTimestampReason << "\","
        << "\"gpuTimestampDurationNs\":" << std::setprecision(17)
        << result.imageCompute.gpuTimestampDurationNs << ","
        << "\"timestampValidBits\":" << result.imageCompute.timestampValidBits << ","
        << "\"timestampPeriodNs\":" << result.imageCompute.timestampPeriodNs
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
    uint32_t selectedQueueTimestampValidBits = 0;
    double selectedTimestampPeriodNs = 0.0;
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
            selectedQueueTimestampValidBits = queues[computeQueueFamilyIndex].timestampValidBits;
            const double timestampPeriod = static_cast<double>(properties.limits.timestampPeriod);
            selectedTimestampPeriodNs = std::isfinite(timestampPeriod) && timestampPeriod > 0.0
                ? timestampPeriod : 0.0;
        }
    }

    if (selectedComputeDevice != VK_NULL_HANDLE) {
        result.computeQueueVerified = true;
        result.apiVersion = versionString(selectedDeviceVersion);
        result.status = "compute_queue_verified";
        result.reason = "COMPUTE_QUEUE_FAMILY_FOUND";

        auto getPhysicalDeviceFormatProperties =
            reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
                getProcAddress(instance, "vkGetPhysicalDeviceFormatProperties"));
        if (getPhysicalDeviceFormatProperties != nullptr) {
            VkFormatProperties formatProperties{};
            getPhysicalDeviceFormatProperties(
                selectedComputeDevice, VK_FORMAT_R8G8B8A8_UNORM, &formatProperties);
            result.imageFormatQueried = true;
            result.imageStorageSupported =
                (formatProperties.optimalTilingFeatures
                    & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
            result.imageTransferSourceSupported =
                (formatProperties.optimalTilingFeatures
                    & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) != 0;
            result.imageTransferDestinationSupported =
                (formatProperties.optimalTilingFeatures
                    & VK_FORMAT_FEATURE_TRANSFER_DST_BIT) != 0;
            if (result.imageStorageSupported && result.imageTransferSourceSupported
                && result.imageTransferDestinationSupported) {
                result.imageFormatStatus = "supported";
            } else if (result.imageStorageSupported || result.imageTransferSourceSupported
                || result.imageTransferDestinationSupported) {
                result.imageFormatStatus = "partial_support";
            } else {
                result.imageFormatStatus = "unsupported";
            }
        } else {
            result.imageFormatStatus = "unsupported";
        }

        pulseRunVectorAddComputeSmokeTest(
            instance, selectedComputeDevice, selectedQueueFamilyIndex,
            getProcAddress, &result.compute, &quarantineNativeContext);
        result.commandSubmissionVerified = result.compute.commandSubmissionVerified;
        if (result.commandSubmissionVerified) {
            result.status = "command_submitted";
            result.reason = "VULKAN_COMPUTE_SHADER_COMMAND_SUBMITTED";
        } else if (result.compute.status != "not_run") {
            result.reason = result.compute.reason;
        }

        if (result.imageFormatStatus == "supported" && !quarantineNativeContext) {
            pulseRunImageTransformComputeSmokeTest(
                selectedComputeDevice, selectedQueueFamilyIndex, getProcAddress,
                true, selectedQueueTimestampValidBits, selectedTimestampPeriodNs,
                &result.imageCompute, &quarantineNativeContext);
        } else if (result.imageFormatStatus != "not_probed") {
            result.imageCompute.status = "unsupported";
            result.imageCompute.reason = "RGBA8_OPTIMAL_STORAGE_AND_TRANSFER_FEATURES_NOT_VERIFIED";
        } else if (quarantineNativeContext) {
            result.imageCompute.status = "not_run";
            result.imageCompute.reason = "SKIPPED_AFTER_NATIVE_CONTEXT_QUARANTINE";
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
