package ru.pulse.hud;

import java.util.List;

public final class PulseTelemetryCoordinatorTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static void expectFailure(Runnable action, String message) {
        try {
            action.run();
            throw new AssertionError(message);
        } catch (IllegalArgumentException expected) {
            // Expected validation failure.
        }
    }

    private static PulseMetricEnvelope real(String id, double value, long timestampNs) {
        return PulseMetricEnvelope.create(id, value, "percent", timestampNs,
            "test.os.api", PulseMetricEnvelope.REAL, null, 1_000L, null);
    }

    public static void main(String[] args) {
        expectFailure(new Runnable() {
            @Override public void run() {
                PulseMetricEnvelope.create("battery.level", Double.NaN, "percent", 1L,
                    "test", PulseMetricEnvelope.REAL, null, 0L, null);
            }
        }, "NaN must be rejected");

        expectFailure(new Runnable() {
            @Override public void run() {
                PulseMetricEnvelope.unavailable("battery.level", "percent", 1L, "test", "");
            }
        }, "UNAVAILABLE must include a reason");

        expectFailure(new Runnable() {
            @Override public void run() {
                PulseMetricEnvelope.create("battery.level", 50.0, "percent", 1L,
                    "test", PulseMetricEnvelope.ESTIMATED, null, 0L, null);
            }
        }, "ESTIMATED must include a reason");

        PulseMetricEnvelope stale = real("battery.level", 50.0, 1_000_000_000L);
        check(stale.isStale(3_000_000_001L, 2_000L), "stale metric must be detected");
        check(stale.isStale(900_000_000L, 2_000L), "future timestamp must fail closed");

        final int[] calls = { 0 };
        PulseTelemetryCoordinator coordinator = new PulseTelemetryCoordinator(2);
        coordinator.register("battery.level", 1_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) {
                calls[0]++;
                return real("battery.level", calls[0], nowNs);
            }
        });

        check(coordinator.tick(1_000_000_000L).isEmpty(), "background coordinator must not sample");
        coordinator.setForegroundActive(true);
        check(coordinator.tick(2_000_000_000L).size() == 1, "first foreground tick must sample");
        check(coordinator.tick(2_500_000_000L).isEmpty(), "requests inside interval must coalesce");
        check(calls[0] == 1, "coalesced request must not call collector twice");

        coordinator.setPressure(PulseTelemetryCoordinator.Pressure.HIGH);
        check(coordinator.tick(4_000_000_000L).isEmpty(), "high pressure must slow sampling fourfold");
        check(coordinator.tick(6_000_000_000L).size() == 1, "sample becomes due after pressure interval");
        check(coordinator.tick(9_000_000_000L).isEmpty(), "pressure interval must still coalesce requests");
        check(coordinator.tick(10_000_000_000L).size() == 1, "next pressure interval must produce a third sample");
        List<PulseMetricEnvelope> boundedHistory = coordinator.getHistorySnapshot();
        check(boundedHistory.size() == 2, "history must remain bounded");
        check(boundedHistory.get(0).getTimestampElapsedRealtimeNs() == 6_000_000_000L,
            "ring buffer must evict the oldest entry and retain chronological order");

        coordinator.setForegroundActive(false);
        check(coordinator.tick(11_000_000_000L).isEmpty(), "stopped lifecycle must not sample");

        PulseTelemetryCoordinator failing = new PulseTelemetryCoordinator();
        failing.register("thermal.status", 1_000L, new PulseTelemetryCoordinator.MetricCollector() {
            @Override public PulseMetricEnvelope collect(long nowNs) throws Exception {
                throw new IllegalStateException("details must not leak into metric reason");
            }
        });
        failing.setForegroundActive(true);
        List<PulseMetricEnvelope> failed = failing.tick(1_000_000_000L);
        check(failed.size() == 1, "collector failure must emit a diagnostic metric");
        check(PulseMetricEnvelope.UNAVAILABLE.equals(failed.get(0).getStatus()),
            "collector failure must be UNAVAILABLE");
        check(failed.get(0).getValue() == null, "collector failure must not be encoded as zero");
        check(failed.get(0).getReason().equals("collector_failed:IllegalStateException"),
            "failure details must be reduced to a safe error code");

        System.out.println("PulseTelemetryCoordinatorTest: PASS");
    }
}
