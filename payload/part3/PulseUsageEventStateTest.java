package ru.pulse.hud;

public final class PulseUsageEventStateTest {
    private static void equal(String expected, String actual, String message) {
        if (!expected.equals(actual)) throw new AssertionError(message + ": expected " + expected + ", got " + actual);
    }
    public static void main(String[] args) {
        String foreground = "";
        foreground = PulseUsageEventState.apply(foreground, "com.example.game", true, false);
        equal("com.example.game", foreground, "resume sets foreground package");
        foreground = PulseUsageEventState.apply(foreground, "com.android.systemui", true, false);
        equal("com.android.systemui", foreground, "new resumed package becomes foreground");
        foreground = PulseUsageEventState.apply(foreground, "com.example.game", false, true);
        equal("com.android.systemui", foreground, "old package pause cannot clear current package");
        foreground = PulseUsageEventState.apply(foreground, "com.android.systemui", false, true);
        equal("", foreground, "current package pause clears foreground state");
        foreground = PulseUsageEventState.apply("com.example.game", null, false, false);
        equal("com.example.game", foreground, "poll without a new event retains persisted foreground state");
        System.out.println("PulseUsageEventStateTest: PASS");
    }
}
