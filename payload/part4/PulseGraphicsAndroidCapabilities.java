package ru.pulse.hud;

import android.app.ActivityManager;
import android.content.Context;
import android.content.pm.FeatureInfo;
import android.content.pm.PackageManager;
import android.content.pm.ConfigurationInfo;
import android.os.Build;
import android.util.DisplayMetrics;
import android.view.Display;
import android.view.WindowManager;
import com.getcapacitor.JSObject;

/** Public, non-identifying Android graphics capability snapshot. */
public final class PulseGraphicsAndroidCapabilities {
    private PulseGraphicsAndroidCapabilities() { }

    public static JSObject read(Context context) {
        JSObject out = new JSObject();
        PackageManager pm = context.getPackageManager();
        boolean vulkanLevelDeclared = pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL);
        boolean vulkanVersionDeclared = pm.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION);
        int vulkanLevel = -1;
        int vulkanVersion = -1;
        try {
            FeatureInfo[] features = pm.getSystemAvailableFeatures();
            if (features != null) {
                for (FeatureInfo feature : features) {
                    if (feature == null || feature.name == null) continue;
                    if (PackageManager.FEATURE_VULKAN_HARDWARE_LEVEL.equals(feature.name)) vulkanLevel = feature.version;
                    else if (PackageManager.FEATURE_VULKAN_HARDWARE_VERSION.equals(feature.name)) vulkanVersion = feature.version;
                }
            }
        } catch (RuntimeException ignored) { }

        String glEsVersion = "unknown";
        try {
            ActivityManager activityManager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
            if (activityManager != null) {
                ConfigurationInfo config = activityManager.getDeviceConfigurationInfo();
                if (config != null && config.getGlEsVersion() != null) glEsVersion = config.getGlEsVersion();
            }
        } catch (RuntimeException ignored) { }

        StringBuilder abiList = new StringBuilder();
        if (Build.SUPPORTED_ABIS != null) {
            for (String abi : Build.SUPPORTED_ABIS) {
                if (abi == null || abi.length() == 0) continue;
                if (abiList.length() > 0) abiList.append(',');
                abiList.append(abi);
            }
        }
        out.put("apiVersion", 1);
        out.put("androidApiLevel", Build.VERSION.SDK_INT);
        out.put("glEsVersion", glEsVersion);
        out.put("vulkanFeatureDeclared", vulkanLevelDeclared || vulkanVersionDeclared);
        out.put("vulkanLevel", vulkanLevel);
        out.put("vulkanVersion", vulkanVersion);
        out.put("supportedAbis", abiList.toString());
        out.put("supports64BitAbi", abiList.indexOf("arm64-v8a") >= 0 || abiList.indexOf("x86_64") >= 0);
        out.put("manufacturer", Build.MANUFACTURER == null ? "unknown" : Build.MANUFACTURER);
        out.put("deviceModel", Build.MODEL == null ? "unknown" : Build.MODEL);
        out.put("androidRelease", Build.VERSION.RELEASE == null ? "unknown" : Build.VERSION.RELEASE);
        out.put("cpuCores", Runtime.getRuntime().availableProcessors());

        try {
            ActivityManager activityManager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
            if (activityManager != null) {
                ActivityManager.MemoryInfo memory = new ActivityManager.MemoryInfo();
                activityManager.getMemoryInfo(memory);
                out.put("totalMemoryBytes", memory.totalMem);
                out.put("availableMemoryBytes", memory.availMem);
                out.put("usedMemoryBytes", Math.max(0L, memory.totalMem - memory.availMem));
                out.put("lowRamDevice", Build.VERSION.SDK_INT >= Build.VERSION_CODES.KITKAT
                    && activityManager.isLowRamDevice());
                out.put("memoryClassMb", activityManager.getMemoryClass());
                out.put("largeMemoryClassMb", activityManager.getLargeMemoryClass());
            }
        } catch (RuntimeException ignored) { }

        try {
            WindowManager windowManager = (WindowManager) context.getSystemService(Context.WINDOW_SERVICE);
            if (windowManager != null) {
                Display display = windowManager.getDefaultDisplay();
                if (display != null) {
                    DisplayMetrics metrics = new DisplayMetrics();
                    display.getRealMetrics(metrics);
                    out.put("displayWidthPixels", metrics.widthPixels);
                    out.put("displayHeightPixels", metrics.heightPixels);
                    out.put("displayDensityDpi", metrics.densityDpi);
                    float refreshRate = display.getRefreshRate();
                    if (refreshRate > 0f && !Float.isNaN(refreshRate) && !Float.isInfinite(refreshRate)) {
                        out.put("displayRefreshRateHz", refreshRate);
                    }
                }
            }
        } catch (RuntimeException ignored) { }

        out.put("computeFeatureDeclared", vulkanLevelDeclared || isAtLeastGles31(glEsVersion));
        out.put("rayQueryRuntimeProbe", "REQUIRES_NATIVE_VULKAN_RENDERER_PROBE");
        out.put("rendererIntegrated", false);
        out.put("gpuMemory", "UNAVAILABLE_SHARED_OR_DRIVER_MANAGED");
        JSObject inference = PulseGraphicsInferenceRuntime.readCapabilities(context);
        for (java.util.Iterator<String> it = inference.keys(); it.hasNext();) {
            String key = it.next();
            out.put(key, inference.opt(key));
        }
        boolean inferenceRuntimeConnected = inference.optBoolean("onnxRuntimeAvailable", false);
        out.put("spatialModelLoaded", inference.optBoolean("spatialModelLoaded", false));
        out.put("rtxDenoiserModelLoaded", inference.optBoolean("rtxDenoiserModelLoaded", false));
        out.put("neuralRuntimeProbe", inferenceRuntimeConnected
            ? "ONNX_RUNTIME_CONNECTED" : "NO_INFERENCE_PROVIDER_CONNECTED");
        String modelPackage = inference.optString("modelPackage", "MODEL_WEIGHTS_NOT_BUNDLED");
        out.put("modelWeights", modelPackage.startsWith("SIGNED_PACKAGE_PRESENT")
            ? "SIGNED_PACKAGE_PRESENT_UNVERIFIED" : "NOT_BUNDLED");
        out.put("provenance", "ANDROID_PACKAGE_MANAGER_CONFIGURATION_INFO_AND_ONNX_RUNTIME_PROVIDER_ENUMERATION");
        return out;
    }

    private static boolean isAtLeastGles31(String value) {
        if (value == null) return false;
        try {
            String[] parts = value.split("\\.");
            int major = Integer.parseInt(parts[0]);
            int minor = parts.length > 1 ? Integer.parseInt(parts[1]) : 0;
            return major > 3 || (major == 3 && minor >= 1);
        } catch (RuntimeException ignored) { return false; }
    }
}
