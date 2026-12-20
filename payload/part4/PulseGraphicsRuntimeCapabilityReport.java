package ru.pulse.hud;

import android.content.Context;
import android.os.Build;
import com.getcapacitor.JSObject;
import org.json.JSONArray;
import org.json.JSONObject;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.TimeZone;
import java.util.UUID;

/**
 * Builds a privacy-minimal, evidence-graded capability report from public Android
 * and ONNX Runtime probes. A detected provider is never reported as session-tested.
 */
public final class PulseGraphicsRuntimeCapabilityReport {
    private PulseGraphicsRuntimeCapabilityReport() { }

    public static JSObject read(Context context) {
        JSObject androidCapabilities = PulseGraphicsAndroidCapabilities.read(context);
        boolean runtimeAvailable = androidCapabilities.optBoolean("onnxRuntimeAvailable", false);

        JSObject report = new JSObject();
        report.put("schemaVersion", "1.0");
        report.put("reportId", "runtime-" + UUID.randomUUID().toString());
        report.put("capturedAt", utcNow());

        JSObject platform = new JSObject();
        platform.put("os", "android");
        platform.put("apiLevel", Build.VERSION.SDK_INT);
        platform.put("abi", primaryAbi());
        platform.put("deviceClass", "unknown");
        report.put("platform", platform);

        JSObject runtime = new JSObject();
        runtime.put("sdkAbiVersion", 1);
        // The current app bridge has no end-to-end owned renderer attached.
        runtime.put("rendererIntegration", "not_integrated");

        JSObject inference = new JSObject();
        inference.put("name", runtimeAvailable ? "onnxruntime" : "none");
        inference.put("status", runtimeAvailable
            ? "provider_discovery_complete" : "unavailable");
        inference.put("version", runtimeAvailable
            ? androidCapabilities.optString("onnxRuntimeVersion", "unknown")
            : JSONObject.NULL);
        runtime.put("inferenceRuntime", inference);
        report.put("runtime", runtime);

        JSONObject nativeProbe = PulseGraphicsVulkanProbe.read();
        JSONArray providers = new JSONArray();
        addProvider(providers, androidCapabilities, "cpuProviderAvailable",
            "CPU", "not_claimed", null);
        addProvider(providers, androidCapabilities, "nnapiProviderAvailable",
            "NNAPI", "delegate_only",
            "NNAPI availability does not prove that inference executes on a dedicated NPU.");
        addProvider(providers, androidCapabilities, "xnnpackProviderAvailable",
            "XNNPACK", "not_claimed", null);
        JSONObject nativeCompute = nativeProbe.optJSONObject("computeShader");
        boolean computeReadbackVerified = nativeCompute != null
            && nativeCompute.optBoolean("readbackVerified", false);
        if (nativeProbe.optBoolean("computeQueueVerified", false)) {
            boolean commandSubmitted = nativeProbe.optBoolean("commandSubmissionVerified", false);
            JSObject vulkanProvider = new JSObject();
            vulkanProvider.put("name", "VULKAN_COMPUTE");
            vulkanProvider.put("detected", true);
            vulkanProvider.put("sessionSmokeTested", false);
            vulkanProvider.put("source", computeReadbackVerified
                ? "VULKAN_COMPUTE_SHADER"
                : (commandSubmitted ? "VULKAN_COMMAND_SUBMISSION" : "VULKAN_PHYSICAL_DEVICE_QUERY"));
            vulkanProvider.put("acceleratorGuarantee", "not_claimed");
            JSONArray limitations = new JSONArray();
            if (computeReadbackVerified) {
                limitations.put("A deterministic 256-element vector-add shader completed and matched CPU readback. This is a compute smoke test, not DLSS/RTX inference or renderer integration.");
            } else if (commandSubmitted) {
                limitations.put("A Vulkan command submission completed, but the compute shader readback was not verified. No model inference or renderer integration has been tested.");
            } else {
                limitations.put("A compute-capable queue family was found, but command submission has not been verified.");
            }
            vulkanProvider.put("limitations", limitations);
            providers.put(vulkanProvider);
        }
        report.put("providers", providers);

        JSObject graphics = new JSObject();
        JSObject vulkan = new JSObject();
        // PackageManager declarations are advisory; the native probe queries the Vulkan loader,
        // physical devices and queue families. An unbuilt/unsupported probe remains explicit.
        vulkan.put("featureDeclaration",
            androidCapabilities.optBoolean("vulkanFeatureDeclared", false));
        vulkan.put("probeStatus", nativeProbe.optString("probeStatus", "not_run"));
        vulkan.put("apiVersion", nativeProbe.isNull("apiVersion")
            ? JSONObject.NULL : nativeProbe.optString("apiVersion"));
        vulkan.put("deviceCount", nativeProbe.optInt("deviceCount", 0));
        vulkan.put("computeQueueVerified", nativeProbe.optBoolean("computeQueueVerified", false));
        vulkan.put("commandSubmissionVerified",
            nativeProbe.optBoolean("commandSubmissionVerified", false));
        vulkan.put("computeShaderStatus", nativeCompute == null
            ? "not_run" : nativeCompute.optString("status", "not_run"));
        vulkan.put("computeDispatchCompleted", nativeCompute != null
            && nativeCompute.optBoolean("dispatchCompleted", false));
        vulkan.put("computeReadbackVerified", computeReadbackVerified);
        vulkan.put("computeElementsValidated", nativeCompute == null
            ? 0 : nativeCompute.optInt("elementsValidated", 0));
        vulkan.put("computeBufferBytes", nativeCompute == null
            ? 0 : nativeCompute.optLong("bufferBytes", 0));
        vulkan.put("hostSubmitToFenceDurationNs", nativeCompute == null
            ? 0 : nativeCompute.optLong("hostSubmitToFenceDurationNs", 0));
        vulkan.put("cpuReferenceValidationDurationNs", nativeCompute == null
            ? 0 : nativeCompute.optLong("cpuReferenceValidationDurationNs", 0));
        JSONObject nativeImageFormat = nativeProbe.optJSONObject("imageComputeFormat");
        JSObject imageFormat = new JSObject();
        imageFormat.put("format", nativeImageFormat == null
            ? "VK_FORMAT_R8G8B8A8_UNORM" : nativeImageFormat.optString("format", "VK_FORMAT_R8G8B8A8_UNORM"));
        imageFormat.put("status", nativeImageFormat == null
            ? "not_probed" : nativeImageFormat.optString("status", "not_probed"));
        imageFormat.put("queried", nativeImageFormat != null
            && nativeImageFormat.optBoolean("queried", false));
        imageFormat.put("storageImageSupported", nativeImageFormat != null
            && nativeImageFormat.optBoolean("storageImageSupported", false));
        imageFormat.put("transferSourceSupported", nativeImageFormat != null
            && nativeImageFormat.optBoolean("transferSourceSupported", false));
        imageFormat.put("transferDestinationSupported", nativeImageFormat != null
            && nativeImageFormat.optBoolean("transferDestinationSupported", false));
        vulkan.put("imageComputeFormat", imageFormat);

        JSONObject nativeImageCompute = nativeProbe.optJSONObject("imageCompute");
        JSObject imageCompute = new JSObject();
        imageCompute.put("shaderId", nativeImageCompute == null
            ? "PULSE_IMAGE_TRANSFORM_COMPUTE_SHADER_V1"
            : nativeImageCompute.optString("shaderId", "PULSE_IMAGE_TRANSFORM_COMPUTE_SHADER_V1"));
        imageCompute.put("status", nativeImageCompute == null
            ? "not_run" : nativeImageCompute.optString("status", "not_run"));
        imageCompute.put("reason", nativeImageCompute == null
            ? "IMAGE_COMPUTE_NOT_RUN" : nativeImageCompute.optString("reason", "IMAGE_COMPUTE_REASON_UNAVAILABLE"));
        imageCompute.put("dispatchCompleted", nativeImageCompute != null
            && nativeImageCompute.optBoolean("dispatchCompleted", false));
        imageCompute.put("readbackVerified", nativeImageCompute != null
            && nativeImageCompute.optBoolean("readbackVerified", false));
        imageCompute.put("width", nativeImageCompute == null ? 0 : nativeImageCompute.optInt("width", 0));
        imageCompute.put("height", nativeImageCompute == null ? 0 : nativeImageCompute.optInt("height", 0));
        imageCompute.put("pixelsValidated", nativeImageCompute == null
            ? 0 : nativeImageCompute.optInt("pixelsValidated", 0));
        imageCompute.put("mismatchX", nativeImageCompute == null ? 0 : nativeImageCompute.optInt("mismatchX", 0));
        imageCompute.put("mismatchY", nativeImageCompute == null ? 0 : nativeImageCompute.optInt("mismatchY", 0));
        imageCompute.put("mismatchChannel", nativeImageCompute == null
            ? 0 : nativeImageCompute.optInt("mismatchChannel", 0));
        imageCompute.put("stagingBufferBytes", nativeImageCompute == null
            ? 0 : nativeImageCompute.optLong("stagingBufferBytes", 0));
        imageCompute.put("inputImageAllocationBytes", nativeImageCompute == null
            ? 0 : nativeImageCompute.optLong("inputImageAllocationBytes", 0));
        imageCompute.put("outputImageAllocationBytes", nativeImageCompute == null
            ? 0 : nativeImageCompute.optLong("outputImageAllocationBytes", 0));
        imageCompute.put("hostSubmitToFenceDurationNs", nativeImageCompute == null
            ? 0 : nativeImageCompute.optLong("hostSubmitToFenceDurationNs", 0));
        imageCompute.put("cpuReferenceValidationDurationNs", nativeImageCompute == null
            ? 0 : nativeImageCompute.optLong("cpuReferenceValidationDurationNs", 0));
        imageCompute.put("gpuTimestampStatus", nativeImageCompute == null
            ? "not_available" : nativeImageCompute.optString("gpuTimestampStatus", "not_available"));
        imageCompute.put("gpuTimestampReason", nativeImageCompute == null
            ? "GPU_TIMESTAMP_NOT_AVAILABLE" : nativeImageCompute.optString("gpuTimestampReason", "GPU_TIMESTAMP_REASON_UNAVAILABLE"));
        imageCompute.put("gpuTimestampDurationNs", nativeImageCompute == null
            ? 0.0 : nativeImageCompute.optDouble("gpuTimestampDurationNs", 0.0));
        imageCompute.put("timestampValidBits", nativeImageCompute == null
            ? 0 : nativeImageCompute.optInt("timestampValidBits", 0));
        imageCompute.put("timestampPeriodNs", nativeImageCompute == null
            ? 0.0 : nativeImageCompute.optDouble("timestampPeriodNs", 0.0));
        vulkan.put("imageCompute", imageCompute);
        vulkan.put("computeReason", nativeCompute == null
            ? "COMPUTE_SHADER_NOT_RUN" : nativeCompute.optString("reason", "COMPUTE_SHADER_REASON_UNAVAILABLE"));
        if (nativeProbe.has("reason")) {
            vulkan.put("reason", nativeProbe.optString("reason"));
        }
        graphics.put("vulkan", vulkan);

        JSONObject nativeRayTracing = nativeProbe.optJSONObject("rayTracing");
        JSObject rayTracing = new JSObject();
        rayTracing.put("status", nativeRayTracing == null
            ? "not_probed" : nativeRayTracing.optString("status", "not_probed"));
        rayTracing.put("bufferDeviceAddress", nativeRayTracing != null
            && nativeRayTracing.optBoolean("bufferDeviceAddress", false));
        rayTracing.put("accelerationStructure", nativeRayTracing != null
            && nativeRayTracing.optBoolean("accelerationStructure", false));
        rayTracing.put("rayQuery", nativeRayTracing != null
            && nativeRayTracing.optBoolean("rayQuery", false));
        graphics.put("rayTracing", rayTracing);
        report.put("graphics", graphics);

        JSObject telemetry = new JSObject();
        JSObject gpuUtilization = new JSObject();
        gpuUtilization.put("status", "unavailable");
        telemetry.put("gpuUtilization", gpuUtilization);
        JSObject gpuTemperature = new JSObject();
        gpuTemperature.put("status", "unavailable");
        telemetry.put("gpuTemperature", gpuTemperature);
        JSObject gpuMemory = new JSObject();
        gpuMemory.put("status", "driver_managed");
        telemetry.put("gpuMemory", gpuMemory);
        report.put("telemetry", telemetry);

        JSObject privacy = new JSObject();
        privacy.put("framePixelsUploaded", false);
        privacy.put("uploadConsentRecorded", false);
        privacy.put("deviceIdentifiersCollected", false);
        privacy.put("rawFrameRetention", "none");
        report.put("privacy", privacy);

        return report;
    }

    private static void addProvider(
        JSONArray providers,
        JSObject capabilities,
        String availabilityKey,
        String providerName,
        String acceleratorGuarantee,
        String limitation
    ) {
        if (!capabilities.optBoolean(availabilityKey, false)) return;

        JSObject provider = new JSObject();
        provider.put("name", providerName);
        provider.put("detected", true);
        // Discovery is not an inference smoke test.
        provider.put("sessionSmokeTested", false);
        provider.put("source", "ONNX_PROVIDER_ENUMERATION");
        provider.put("acceleratorGuarantee", acceleratorGuarantee);

        JSONArray limitations = new JSONArray();
        if (limitation != null) limitations.put(limitation);
        provider.put("limitations", limitations);
        providers.put(provider);
    }

    private static String primaryAbi() {
        if (Build.SUPPORTED_ABIS != null) {
            for (String abi : Build.SUPPORTED_ABIS) {
                if ("arm64-v8a".equals(abi) || "armeabi-v7a".equals(abi)
                    || "x86".equals(abi) || "x86_64".equals(abi)) {
                    return abi;
                }
            }
        }
        return "unknown";
    }

    private static String utcNow() {
        SimpleDateFormat format =
            new SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSS'Z'", Locale.US);
        format.setTimeZone(TimeZone.getTimeZone("UTC"));
        return format.format(new Date());
    }
}
