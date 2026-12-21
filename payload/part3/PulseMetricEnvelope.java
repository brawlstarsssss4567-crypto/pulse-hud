package ru.pulse.hud;

/**
 * Immutable, provenance-aware metric record shared by PULSE telemetry consumers.
 * Missing values are represented as UNAVAILABLE, never as numeric zero.
 */
public final class PulseMetricEnvelope {
    public static final int SCHEMA_VERSION = 1;
    public static final String REAL = "REAL";
    public static final String ESTIMATED = "ESTIMATED";
    public static final String EXPERIMENTAL = "EXPERIMENTAL";
    public static final String UNAVAILABLE = "UNAVAILABLE";

    private final String metricId;
    private final Double value;
    private final String unit;
    private final long timestampElapsedRealtimeNs;
    private final String source;
    private final String status;
    private final Double confidence;
    private final long sampleWindowMs;
    private final String reason;
    private final int schemaVersion;

    private PulseMetricEnvelope(String metricId, Double value, String unit,
                                long timestampElapsedRealtimeNs, String source,
                                String status, Double confidence, long sampleWindowMs,
                                String reason) {
        this.metricId = metricId;
        this.value = value;
        this.unit = unit;
        this.timestampElapsedRealtimeNs = timestampElapsedRealtimeNs;
        this.source = source;
        this.status = status;
        this.confidence = confidence;
        this.sampleWindowMs = sampleWindowMs;
        this.reason = reason;
        this.schemaVersion = SCHEMA_VERSION;
    }

    public static PulseMetricEnvelope create(String metricId, Double value, String unit,
                                             long timestampElapsedRealtimeNs, String source,
                                             String status, Double confidence,
                                             long sampleWindowMs, String reason) {
        String id = requireText(metricId, "metricId");
        String normalizedUnit = requireText(unit, "unit");
        String normalizedSource = requireText(source, "source");
        String normalizedStatus = requireText(status, "status");
        if (!id.matches("[a-z][a-z0-9_.-]{1,63}")) {
            throw new IllegalArgumentException("metricId_format_invalid");
        }
        if (timestampElapsedRealtimeNs <= 0L) {
            throw new IllegalArgumentException("timestamp_must_be_positive_monotonic_ns");
        }
        if (sampleWindowMs < 0L) {
            throw new IllegalArgumentException("sampleWindowMs_must_be_non_negative");
        }
        if (!REAL.equals(normalizedStatus) && !ESTIMATED.equals(normalizedStatus)
                && !EXPERIMENTAL.equals(normalizedStatus) && !UNAVAILABLE.equals(normalizedStatus)) {
            throw new IllegalArgumentException("status_invalid");
        }
        if (value != null && (value.isNaN() || value.isInfinite())) {
            throw new IllegalArgumentException("value_must_be_finite");
        }
        if (confidence != null && (confidence.isNaN() || confidence.isInfinite()
                || confidence < 0.0 || confidence > 1.0)) {
            throw new IllegalArgumentException("confidence_out_of_range");
        }
        String normalizedReason = reason == null ? "" : reason.trim();
        if (UNAVAILABLE.equals(normalizedStatus)) {
            if (value != null || normalizedReason.length() == 0) {
                throw new IllegalArgumentException("unavailable_requires_null_value_and_reason");
            }
        } else {
            if (value == null) {
                throw new IllegalArgumentException("available_metric_requires_value");
            }
            if ((ESTIMATED.equals(normalizedStatus) || EXPERIMENTAL.equals(normalizedStatus))
                    && normalizedReason.length() == 0) {
                throw new IllegalArgumentException("estimated_or_experimental_requires_reason");
            }
        }
        return new PulseMetricEnvelope(id, value, normalizedUnit,
            timestampElapsedRealtimeNs, normalizedSource, normalizedStatus,
            confidence, sampleWindowMs, normalizedReason);
    }

    public static PulseMetricEnvelope unavailable(String metricId, String unit,
                                                   long timestampElapsedRealtimeNs,
                                                   String source, String reason) {
        return create(metricId, null, unit, timestampElapsedRealtimeNs, source,
            UNAVAILABLE, null, 0L, reason);
    }

    private static String requireText(String value, String field) {
        if (value == null || value.trim().length() == 0) {
            throw new IllegalArgumentException(field + "_required");
        }
        return value.trim();
    }

    public boolean isStale(long nowElapsedRealtimeNs, long maxAgeMs) {
        if (maxAgeMs < 0L) throw new IllegalArgumentException("maxAgeMs_must_be_non_negative");
        if (nowElapsedRealtimeNs < timestampElapsedRealtimeNs) return true;
        if (maxAgeMs > Long.MAX_VALUE / 1_000_000L) return false;
        return nowElapsedRealtimeNs - timestampElapsedRealtimeNs > maxAgeMs * 1_000_000L;
    }

    public String getMetricId() { return metricId; }
    public Double getValue() { return value; }
    public String getUnit() { return unit; }
    public long getTimestampElapsedRealtimeNs() { return timestampElapsedRealtimeNs; }
    public String getSource() { return source; }
    public String getStatus() { return status; }
    public Double getConfidence() { return confidence; }
    public long getSampleWindowMs() { return sampleWindowMs; }
    public String getReason() { return reason; }
    public int getSchemaVersion() { return schemaVersion; }
}
