package ru.pulse.hud;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;
import android.os.SystemClock;
import android.view.Display;
import android.view.WindowManager;
import com.getcapacitor.JSArray;
import com.getcapacitor.JSObject;
import org.json.JSONObject;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Demand-driven public Android telemetry adapters for Pulse: Hephaestus.
 * No polling thread, foreground service, wake lock or additional permission.
 */
public final class PulseAndroidTelemetryRuntime {
    private static final Object LOCK = new Object();
    private static PulseTelemetryCoordinator coordinator;
    private PulseAndroidTelemetryRuntime() { }

    public static JSObject readSnapshot(Context context) {
        if (context == null) throw new IllegalArgumentException("context_required");
        synchronized (LOCK) {
            Context app = context.getApplicationContext();
            ensureInitialized(app != null ? app : context);
            long nowNs = SystemClock.elapsedRealtimeNanos();
            coordinator.setForegroundActive(true);
            try {
                coordinator.tick(nowNs);
            } finally {
                coordinator.setForegroundActive(false);
            }
            return buildSnapshot(nowNs);
        }
    }

    private static void ensureInitialized(Context context) {
        if (coordinator != null) return;
        coordinator = new PulseTelemetryCoordinator();
        registerCollectors(coordinator, context);
    }

    private static void registerCollectors(PulseTelemetryCoordinator target, final Context context) {
        target.register("battery.level_pct", 2_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                Intent battery = batteryIntent(context);
                if (battery == null) return unavailable("battery.level_pct", "percent", nowNs,
                    "android.intent.action.BATTERY_CHANGED", "battery_sticky_broadcast_unavailable");
                int level = battery.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
                int scale = battery.getIntExtra(BatteryManager.EXTRA_SCALE, -1);
                if (level < 0 || scale <= 0 || level > scale) return unavailable(
                    "battery.level_pct", "percent", nowNs, "android.intent.action.BATTERY_CHANGED",
                    "battery_level_fields_invalid");
                return real("battery.level_pct", 100.0d * level / scale, "percent", nowNs,
                    "android.intent.action.BATTERY_CHANGED", 2_000L);
            }
        });

        target.register("battery.temperature_c", 5_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                Intent battery = batteryIntent(context);
                if (battery == null) return unavailable("battery.temperature_c", "celsius", nowNs,
                    "android.intent.action.BATTERY_CHANGED", "battery_sticky_broadcast_unavailable");
                int value = battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Integer.MIN_VALUE);
                if (value == Integer.MIN_VALUE || value < -400 || value > 1_000) return unavailable(
                    "battery.temperature_c", "celsius", nowNs, "android.intent.action.BATTERY_CHANGED",
                    "battery_temperature_unavailable_or_out_of_range");
                return real("battery.temperature_c", value / 10.0d, "celsius", nowNs,
                    "android.intent.action.BATTERY_CHANGED", 5_000L);
            }
        });

        target.register("thermal.status", 2_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return unavailable(
                    "thermal.status", "android_thermal_status", nowNs, "android.os.PowerManager",
                    "requires_android_api_29");
                try {
                    PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
                    if (power == null) return unavailable("thermal.status", "android_thermal_status",
                        nowNs, "android.os.PowerManager", "power_manager_unavailable");
                    return real("thermal.status", power.getCurrentThermalStatus(),
                        "android_thermal_status", nowNs, "PowerManager.getCurrentThermalStatus", 2_000L);
                } catch (RuntimeException error) {
                    return unavailable("thermal.status", "android_thermal_status", nowNs,
                        "PowerManager.getCurrentThermalStatus", "thermal_status_read_failed");
                }
            }
        });

        target.register("thermal.headroom_10s", 10_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.R) return unavailable(
                    "thermal.headroom_10s", "ratio", nowNs, "android.os.PowerManager",
                    "requires_android_api_30");
                try {
                    PowerManager power = (PowerManager) context.getSystemService(Context.POWER_SERVICE);
                    if (power == null) return unavailable("thermal.headroom_10s", "ratio", nowNs,
                        "android.os.PowerManager", "power_manager_unavailable");
                    float value = power.getThermalHeadroom(10);
                    if (Float.isNaN(value) || Float.isInfinite(value) || value < 0.0f) return unavailable(
                        "thermal.headroom_10s", "ratio", nowNs, "PowerManager.getThermalHeadroom",
                        "thermal_headroom_not_supported_or_not_ready");
                    return PulseMetricEnvelope.create("thermal.headroom_10s", (double) value,
                        "ratio", nowNs, "PowerManager.getThermalHeadroom",
                        PulseMetricEnvelope.ESTIMATED, null, 10_000L,
                        "Android thermal headroom is a device-dependent forecast, not a direct temperature reading.");
                } catch (RuntimeException error) {
                    return unavailable("thermal.headroom_10s", "ratio", nowNs,
                        "PowerManager.getThermalHeadroom", "thermal_headroom_read_failed");
                }
            }
        });

        target.register("memory.available_mb", 2_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                try {
                    ActivityManager manager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
                    if (manager == null) return unavailable("memory.available_mb", "MiB", nowNs,
                        "ActivityManager.getMemoryInfo", "activity_manager_unavailable");
                    ActivityManager.MemoryInfo info = new ActivityManager.MemoryInfo();
                    manager.getMemoryInfo(info);
                    if (info.availMem < 0L) return unavailable("memory.available_mb", "MiB", nowNs,
                        "ActivityManager.getMemoryInfo", "available_memory_invalid");
                    return real("memory.available_mb", info.availMem / (1024.0d * 1024.0d),
                        "MiB", nowNs, "ActivityManager.getMemoryInfo", 2_000L);
                } catch (RuntimeException error) {
                    return unavailable("memory.available_mb", "MiB", nowNs,
                        "ActivityManager.getMemoryInfo", "memory_read_failed");
                }
            }
        });

        target.register("memory.low_state", 2_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                try {
                    ActivityManager manager = (ActivityManager) context.getSystemService(Context.ACTIVITY_SERVICE);
                    if (manager == null) return unavailable("memory.low_state", "boolean_0_or_1", nowNs,
                        "ActivityManager.getMemoryInfo", "activity_manager_unavailable");
                    ActivityManager.MemoryInfo info = new ActivityManager.MemoryInfo();
                    manager.getMemoryInfo(info);
                    return real("memory.low_state", info.lowMemory ? 1.0d : 0.0d,
                        "boolean_0_or_1", nowNs, "ActivityManager.MemoryInfo.lowMemory", 2_000L);
                } catch (RuntimeException error) {
                    return unavailable("memory.low_state", "boolean_0_or_1", nowNs,
                        "ActivityManager.getMemoryInfo", "memory_state_read_failed");
                }
            }
        });

        target.register("display.refresh_rate_hz", 5_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                try {
                    WindowManager manager = (WindowManager) context.getSystemService(Context.WINDOW_SERVICE);
                    if (manager == null) return unavailable("display.refresh_rate_hz", "Hz", nowNs,
                        "WindowManager/Display", "window_manager_unavailable");
                    Display display = manager.getDefaultDisplay();
                    if (display == null) return unavailable("display.refresh_rate_hz", "Hz", nowNs,
                        "WindowManager/Display", "default_display_unavailable");
                    float value = display.getRefreshRate();
                    if (Float.isNaN(value) || Float.isInfinite(value) || value <= 0.0f) return unavailable(
                        "display.refresh_rate_hz", "Hz", nowNs, "Display.getRefreshRate",
                        "display_refresh_rate_invalid");
                    return real("display.refresh_rate_hz", value, "Hz", nowNs,
                        "Display.getRefreshRate", 5_000L);
                } catch (RuntimeException error) {
                    return unavailable("display.refresh_rate_hz", "Hz", nowNs,
                        "Display.getRefreshRate", "display_read_failed");
                }
            }
        });

        target.register("runtime.available_processors", 60_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                int cores = Runtime.getRuntime().availableProcessors();
                if (cores <= 0) return unavailable("device.cpu_cores", "processors", nowNs,
                    "Runtime.availableProcessors", "cpu_core_count_unavailable");
                return real("device.cpu_cores", cores, "cores", nowNs,
                    "Runtime.availableProcessors", 60_000L);
            }
        });

        registerUnavailable(target, "cpu.utilization_pct", "percent",
            "Android has no universal public API for cross-device CPU utilization.");
        registerUnavailable(target, "gpu.utilization_pct", "percent",
            "GPU utilization requires a supported vendor or renderer integration.");
        registerUnavailable(target, "gpu.temperature_c", "celsius",
            "GPU temperature requires a supported vendor thermal provider.");
        registerUnavailable(target, "game.fps", "frames_per_second",
            "External-game FPS requires instrumentation in the game's renderer.");
    }

    private static void registerUnavailable(PulseTelemetryCoordinator target,
                                            final String id, final String unit,
                                            final String explanation) {
        target.register(id, 10_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                return PulseMetricEnvelope.unavailable(id, unit, nowNs,
                    "pulse.capability.registry", explanation);
            }
        });
    }

    private static Intent batteryIntent(Context context) {
        try {
            return context.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        } catch (RuntimeException error) {
            return null;
        }
    }

    private static PulseMetricEnvelope real(String id, double value, String unit,
                                            long nowNs, String source, long windowMs) {
        return PulseMetricEnvelope.create(id, value, unit, nowNs, source,
            PulseMetricEnvelope.REAL, null, windowMs, null);
    }

    private static PulseMetricEnvelope unavailable(String id, String unit, long nowNs,
                                                    String source, String reason) {
        return PulseMetricEnvelope.unavailable(id, unit, nowNs, source, reason);
    }

    private static JSObject buildSnapshot(long sampledAtNs) {
        Map<String, PulseMetricEnvelope> latest = new LinkedHashMap<String, PulseMetricEnvelope>();
        List<PulseMetricEnvelope> history = coordinator.getHistorySnapshot();
        for (PulseMetricEnvelope metric : history) latest.put(metric.getMetricId(), metric);

        JSArray metrics = new JSArray();
        int real = 0, estimated = 0, unavailable = 0;
        for (PulseMetricEnvelope metric : latest.values()) {
            JSObject item = new JSObject();
            item.put("id", metric.getMetricId());
            item.put("value", metric.getValue() == null ? JSONObject.NULL : metric.getValue());
            item.put("unit", metric.getUnit());
            item.put("timestampElapsedRealtimeNs", metric.getTimestampElapsedRealtimeNs());
            item.put("source", metric.getSource());
            item.put("status", metric.getStatus());
            item.put("confidence", metric.getConfidence() == null ? JSONObject.NULL : metric.getConfidence());
            item.put("sampleWindowMs", metric.getSampleWindowMs());
            item.put("reason", metric.getReason());
            item.put("schemaVersion", metric.getSchemaVersion());
            metrics.put(item);
            if (PulseMetricEnvelope.REAL.equals(metric.getStatus())) real++;
            else if (PulseMetricEnvelope.ESTIMATED.equals(metric.getStatus())) estimated++;
            else if (PulseMetricEnvelope.UNAVAILABLE.equals(metric.getStatus())) unavailable++;
        }

        JSObject snapshot = new JSObject();
        snapshot.put("apiVersion", 1);
        snapshot.put("runtime", "PULSE_HEPHAESTUS_ANDROID_PUBLIC_API");
        snapshot.put("sampledAtElapsedRealtimeNs", sampledAtNs);
        snapshot.put("metrics", metrics);
        snapshot.put("metricCount", latest.size());
        snapshot.put("realCount", real);
        snapshot.put("estimatedCount", estimated);
        snapshot.put("unavailableCount", unavailable);
        snapshot.put("samplingActive", false);
        snapshot.put("backgroundPolling", false);
        snapshot.put("historyCapacity", PulseTelemetryCoordinator.DEFAULT_HISTORY_CAPACITY);
        return snapshot;
    }
}
