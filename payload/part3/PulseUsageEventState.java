package ru.pulse.hud;

/** Deterministic state reducer for Android UsageEvents lifecycle events. */
public final class PulseUsageEventState {
    private PulseUsageEventState() { }

    public static String apply(String currentForegroundPackage, String eventPackage,
                               boolean resumed, boolean pausedOrBackgrounded) {
        String current = currentForegroundPackage == null ? "" : currentForegroundPackage.trim();
        String event = eventPackage == null ? "" : eventPackage.trim();
        if (event.isEmpty()) return current;
        if (resumed) return event;
        if (pausedOrBackgrounded && event.equals(current)) return "";
        return current;
    }
}
