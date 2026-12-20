package ru.pulse.hud;

import org.json.JSONException;
import org.json.JSONObject;

/** Optional native Vulkan loader/device probe; unavailable paths fail closed. */
public final class PulseGraphicsVulkanProbe {
    private static final boolean NATIVE_LIBRARY_LOADED;
    private static JSONObject cachedResult;

    static {
        boolean loaded = false;
        try {
            System.loadLibrary("pulse_vulkan_probe");
            loaded = true;
        } catch (UnsatisfiedLinkError | SecurityException ignored) {
            // Android API levels or devices without the Vulkan native library keep a safe fallback.
        }
        NATIVE_LIBRARY_LOADED = loaded;
    }

    private PulseGraphicsVulkanProbe() { }

    public static synchronized JSONObject read() {
        if (cachedResult != null) return cachedResult;

        JSONObject fallback = new JSONObject();
        try {
            fallback.put("probeStatus", "not_run");
            fallback.put("reason", "NATIVE_PROBE_LIBRARY_UNAVAILABLE");
            fallback.put("apiVersion", JSONObject.NULL);
            fallback.put("deviceCount", 0);
            fallback.put("computeQueueVerified", false);
            fallback.put("commandSubmissionVerified", false);
            JSONObject imageFormat = new JSONObject();
            imageFormat.put("format", "VK_FORMAT_R8G8B8A8_UNORM");
            imageFormat.put("status", "not_probed");
            imageFormat.put("queried", false);
            imageFormat.put("storageImageSupported", false);
            imageFormat.put("transferSourceSupported", false);
            imageFormat.put("transferDestinationSupported", false);
            fallback.put("imageComputeFormat", imageFormat);
            JSONObject compute = new JSONObject();
            compute.put("shaderId", "PULSE_VECTOR_ADD_COMPUTE_SHADER_V1");
            compute.put("status", "not_run");
            compute.put("reason", "COMPUTE_SHADER_NOT_RUN");
            compute.put("dispatchCompleted", false);
            compute.put("readbackVerified", false);
            compute.put("elementsValidated", 0);
            compute.put("bufferBytes", 0);
            compute.put("hostSubmitToFenceDurationNs", 0);
            compute.put("cpuReferenceValidationDurationNs", 0);
            fallback.put("computeShader", compute);
            JSONObject ray = new JSONObject();
            ray.put("status", "not_probed");
            ray.put("bufferDeviceAddress", false);
            ray.put("accelerationStructure", false);
            ray.put("rayQuery", false);
            fallback.put("rayTracing", ray);
        } catch (JSONException ignored) { }

        if (!NATIVE_LIBRARY_LOADED) {
            cachedResult = fallback;
            return cachedResult;
        }
        try {
            JSONObject result = new JSONObject(probeJson());
            if (!result.has("probeStatus") || !result.has("computeQueueVerified")
                || !result.has("commandSubmissionVerified") || !result.has("computeShader")
                || !result.has("imageComputeFormat") || !result.has("rayTracing")) {
                cachedResult = fallback;
                return cachedResult;
            }
            cachedResult = result;
            return cachedResult;
        } catch (UnsatisfiedLinkError | JSONException | RuntimeException error) {
            try {
                fallback.put("reason", "NATIVE_PROBE_FAILED_" + error.getClass().getSimpleName());
            } catch (JSONException ignored) { }
            cachedResult = fallback;
            return cachedResult;
        }
    }

    private static native String probeJson();
}
