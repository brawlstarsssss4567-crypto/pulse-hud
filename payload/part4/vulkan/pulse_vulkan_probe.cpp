#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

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

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_ru_pulse_hud_PulseGraphicsVulkanProbe_probeJson(JNIEnv* env, jclass) {
    ProbeResult result;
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

    uint32_t bestDeviceVersion = VK_API_VERSION_1_0;
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties properties{};
        getPhysicalDeviceProperties(device, &properties);
        if (properties.apiVersion > bestDeviceVersion) bestDeviceVersion = properties.apiVersion;

        uint32_t queueCount = 0;
        getQueueFamilyProperties(device, &queueCount, nullptr);
        if (queueCount > 0) {
            std::vector<VkQueueFamilyProperties> queues(queueCount);
            getQueueFamilyProperties(device, &queueCount, queues.data());
            for (const auto& queue : queues) {
                if (queue.queueCount > 0 && (queue.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                    result.computeQueueVerified = true;
                    break;
                }
            }
        }

        uint32_t extensionCount = 0;
        VkResult extResult = enumerateDeviceExtensions(device, nullptr, &extensionCount, nullptr);
        if (extResult != VK_SUCCESS || extensionCount == 0) continue;
        std::vector<VkExtensionProperties> extensions(extensionCount);
        extResult = enumerateDeviceExtensions(device, nullptr, &extensionCount, extensions.data());
        if (extResult != VK_SUCCESS && extResult != VK_INCOMPLETE) continue;
        extensions.resize(extensionCount);

        const bool hasRayQuery = hasExtension(extensions, VK_KHR_RAY_QUERY_EXTENSION_NAME);
        const bool hasAccelerationStructure =
            hasExtension(extensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        const bool hasDeferredHostOperations =
            hasExtension(extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        const bool hasBufferAddressExtension =
            hasExtension(extensions, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
        const bool hasCoreBufferAddress = properties.apiVersion >= VK_API_VERSION_1_2;

        if (hasRayQuery && hasAccelerationStructure && hasDeferredHostOperations
            && (hasBufferAddressExtension || hasCoreBufferAddress)) {
            result.rayStatus = "extensions_present";
            // Feature structs are queried only when the physical device supports Vulkan 1.2.
            // This avoids treating extension names as proof that the features are enabled.
            if (properties.apiVersion >= VK_API_VERSION_1_2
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
                    getFeatures2(device, &features);

                    result.bufferDeviceAddress = bufferAddress.bufferDeviceAddress == VK_TRUE;
                    result.accelerationStructure =
                        acceleration.accelerationStructure == VK_TRUE;
                    result.rayQuery = ray.rayQuery == VK_TRUE;
                    if (result.bufferDeviceAddress && result.accelerationStructure && result.rayQuery) {
                        result.rayStatus = "features_verified";
                    }
                }
            }
        }
    }

    if (bestDeviceVersion > VK_API_VERSION_1_0) {
        result.apiVersion = versionString(bestDeviceVersion);
    } else {
        result.apiVersion = "1.0.0";
    }
    if (result.computeQueueVerified) {
        result.status = "compute_queue_verified";
        result.reason = "COMPUTE_QUEUE_FAMILY_FOUND";
    } else {
        result.reason = "NO_COMPUTE_QUEUE_FAMILY_FOUND";
    }

    if (destroyInstance != nullptr) destroyInstance(instance, nullptr);
    const std::string json = toJson(result);
    dlclose(library);
    return env->NewStringUTF(json.c_str());
}
