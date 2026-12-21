package ru.pulse.hud;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Lifecycle-aware, pull-driven telemetry scheduler.
 *
 * It deliberately owns no thread or Android service: the app lifecycle calls tick()
 * while foregrounded. Multiple UI/overlay consumers share the same sampled records.
 */
public final class PulseTelemetryCoordinator {
    public interface MetricCollector {
        PulseMetricEnvelope collect(long nowElapsedRealtimeNs) throws Exception;
    }

    public enum Pressure {
        NORMAL(1L),
        MODERATE(2L),
        HIGH(4L);

        private final long intervalMultiplier;
        Pressure(long intervalMultiplier) { this.intervalMultiplier = intervalMultiplier; }
    }

    public static final int DEFAULT_HISTORY_CAPACITY = 256;
    public static final int MAX_COLLECTORS = 64;
    public static final long MIN_INTERVAL_MS = 1_000L;
    public static final long MAX_INTERVAL_MS = 60_000L;

    private static final String COORDINATOR_SOURCE = "pulse.telemetry.coordinator";

    private static final class Slot {
        final String metricId;
        final long minimumIntervalMs;
        final MetricCollector collector;
        long lastAttemptNs;
        long lastSampleTimestampNs;

        Slot(String metricId, long minimumIntervalMs, MetricCollector collector) {
            this.metricId = metricId;
            this.minimumIntervalMs = minimumIntervalMs;
            this.collector = collector;
        }
    }

    private final Map<String, Slot> collectors = new LinkedHashMap<String, Slot>();
    private final PulseMetricEnvelope[] history;
    private int historyHead;
    private int historySize;
    private boolean foregroundActive;
    private Pressure pressure = Pressure.NORMAL;
    private long lastTickNs;

    public PulseTelemetryCoordinator() {
        this(DEFAULT_HISTORY_CAPACITY);
    }

    public PulseTelemetryCoordinator(int historyCapacity) {
        if (historyCapacity < 1 || historyCapacity > 4096) {
            throw new IllegalArgumentException("historyCapacity_out_of_range");
        }
        history = new PulseMetricEnvelope[historyCapacity];
    }

    public synchronized void register(String metricId, long minimumIntervalMs,
                                      MetricCollector collector) {
        if (metricId == null || !metricId.matches("[a-z][a-z0-9_.-]{1,63}")) {
            throw new IllegalArgumentException("metricId_format_invalid");
        }
        if (minimumIntervalMs < MIN_INTERVAL_MS || minimumIntervalMs > MAX_INTERVAL_MS) {
            throw new IllegalArgumentException("minimumIntervalMs_out_of_range");
        }
        if (collector == null) throw new IllegalArgumentException("collector_required");
        if (!collectors.containsKey(metricId) && collectors.size() >= MAX_COLLECTORS) {
            throw new IllegalStateException("collector_limit_reached");
        }
        if (collectors.containsKey(metricId)) {
            throw new IllegalArgumentException("collector_already_registered");
        }
        collectors.put(metricId, new Slot(metricId, minimumIntervalMs, collector));
    }

    public synchronized boolean unregister(String metricId) {
        return collectors.remove(metricId) != null;
    }

    public synchronized void setForegroundActive(boolean active) {
        foregroundActive = active;
    }

    public synchronized boolean isForegroundActive() {
        return foregroundActive;
    }

    public synchronized void setPressure(Pressure nextPressure) {
        if (nextPressure == null) throw new IllegalArgumentException("pressure_required");
        pressure = nextPressure;
    }

    public synchronized Pressure getPressure() {
        return pressure;
    }

    /**
     * Samples due collectors once. Calling tick again inside a collector's interval
     * returns no duplicate record, so dashboard and overlay can share one cadence.
     */
    public synchronized List<PulseMetricEnvelope> tick(long nowElapsedRealtimeNs) {
        if (nowElapsedRealtimeNs <= 0L) {
            throw new IllegalArgumentException("now_must_be_positive_monotonic_ns");
        }
        if (lastTickNs > nowElapsedRealtimeNs) {
            throw new IllegalArgumentException("monotonic_clock_moved_backwards");
        }
        lastTickNs = nowElapsedRealtimeNs;
        if (!foregroundActive) return Collections.emptyList();

        List<PulseMetricEnvelope> emitted = new ArrayList<PulseMetricEnvelope>();
        for (Slot slot : collectors.values()) {
            long intervalMs = slot.minimumIntervalMs * pressure.intervalMultiplier;
            long intervalNs = intervalMs * 1_000_000L;
            boolean due = slot.lastAttemptNs == 0L
                || nowElapsedRealtimeNs - slot.lastAttemptNs >= intervalNs;
            if (!due) continue;

            slot.lastAttemptNs = nowElapsedRealtimeNs;
            PulseMetricEnvelope sample;
            try {
                sample = slot.collector.collect(nowElapsedRealtimeNs);
                if (sample == null || !slot.metricId.equals(sample.getMetricId())
                        || sample.getTimestampElapsedRealtimeNs() > nowElapsedRealtimeNs
                        || sample.getTimestampElapsedRealtimeNs() <= slot.lastSampleTimestampNs) {
                    sample = PulseMetricEnvelope.unavailable(slot.metricId, "none",
                        nowElapsedRealtimeNs, COORDINATOR_SOURCE, "collector_sample_invalid_or_non_monotonic");
                }
            } catch (Exception failure) {
                String type = failure.getClass().getSimpleName();
                if (type.length() == 0) type = "Exception";
                sample = PulseMetricEnvelope.unavailable(slot.metricId, "none",
                    nowElapsedRealtimeNs, COORDINATOR_SOURCE, "collector_failed:" + type);
            }

            slot.lastSampleTimestampNs = sample.getTimestampElapsedRealtimeNs();
            appendHistory(sample);
            emitted.add(sample);
        }
        return Collections.unmodifiableList(emitted);
    }

    public synchronized List<PulseMetricEnvelope> getHistorySnapshot() {
        List<PulseMetricEnvelope> snapshot = new ArrayList<PulseMetricEnvelope>(historySize);
        for (int i = 0; i < historySize; i++) {
            snapshot.add(history[(historyHead + i) % history.length]);
        }
        return Collections.unmodifiableList(snapshot);
    }

    public synchronized void clearHistory() {
        for (int i = 0; i < history.length; i++) history[i] = null;
        historyHead = 0;
        historySize = 0;
    }

    public synchronized int getRegisteredCollectorCount() {
        return collectors.size();
    }

    private void appendHistory(PulseMetricEnvelope sample) {
        if (historySize < history.length) {
            int index = (historyHead + historySize) % history.length;
            history[index] = sample;
            historySize++;
        } else {
            history[historyHead] = sample;
            historyHead = (historyHead + 1) % history.length;
        }
    }
}
