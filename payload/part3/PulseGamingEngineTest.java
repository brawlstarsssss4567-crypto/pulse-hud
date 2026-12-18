package ru.pulse.hud;

public final class PulseGamingEngineTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }
    private static void equal(String expected, String actual, String message) {
        if (!expected.equals(actual)) throw new AssertionError(message + ": expected " + expected + ", got " + actual);
    }
    public static void main(String[] args) {
        String[] modes = { "black_hole_max", "competitive", "balanced", "battery_saver", "thermal_shield", "ai_adaptive" };
        for (String mode : modes) check(PulseGamingEngine.isValidMode(mode), "mode must be allow-listed: " + mode);
        check(!PulseGamingEngine.isValidMode("root_overclock"), "unknown modes must fail closed");
        equal(PulseGamingEngine.DEFAULT_MODE, PulseGamingEngine.normalizeMode("bad"), "invalid mode default");
        equal("game", PulseGamingEngine.resolveProfile("black_hole_max", "game", -1, Float.NaN, Float.NaN, false), "max game profile");
        equal("game", PulseGamingEngine.resolveProfile("competitive", "game", -1, Float.NaN, Float.NaN, false), "competitive game profile");
        equal("balanced", PulseGamingEngine.resolveProfile("balanced", "game", -1, Float.NaN, Float.NaN, false), "balanced game profile");
        equal("battery", PulseGamingEngine.resolveProfile("battery_saver", "game", -1, Float.NaN, Float.NaN, false), "battery saver profile");
        equal("battery", PulseGamingEngine.resolveProfile("thermal_shield", "game", -1, Float.NaN, Float.NaN, false), "thermal shield profile");
        equal("game", PulseGamingEngine.resolveProfile("ai_adaptive", "game", 0, 37f, 0.2f, false), "cool adaptive profile");
        equal("battery", PulseGamingEngine.resolveProfile("ai_adaptive", "game", 3, 37f, 0.2f, false), "hot adaptive profile");
        equal("battery", PulseGamingEngine.resolveProfile("ai_adaptive", "game", 0, 37f, 0.2f, true), "power-save adaptive profile");
        equal("browser", PulseGamingEngine.resolveProfile("black_hole_max", "browser", 0, 37f, 0.1f, false), "non-game app unchanged");
        check(PulseGamingEngine.isThermalGuard("thermal_shield", -1, Float.NaN, Float.NaN, false), "thermal shield always guards");
        check(PulseGamingEngine.isThermalGuard("ai_adaptive", 3, 37f, 0.1f, false), "thermal status activates guard");
        check(!PulseGamingEngine.isThermalGuard("ai_adaptive", 0, 37f, 0.1f, false), "cool device does not guard");
        check(PulseGamingEngine.detectionIntervalMs("competitive", "game") == 1500L, "competitive poll interval");
        check(PulseGamingEngine.detectionIntervalMs("black_hole_max", "game") == 2000L, "max poll interval");
        System.out.println("PulseGamingEngineTest: PASS");
    }
}
