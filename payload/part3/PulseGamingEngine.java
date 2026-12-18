package ru.pulse.hud;

/**
 * Policy-only gaming mode resolver. It never writes device clocks or controls
 * threads belonging to another application.
 */
public final class PulseGamingEngine {
    public static final String KEY_MODE = "pulse_gaming_mode";
    public static final String DEFAULT_MODE = "ai_adaptive";
    public static final String BLACK_HOLE_MAX = "black_hole_max";
    public static final String COMPETITIVE = "competitive";
    public static final String BALANCED = "balanced";
    public static final String BATTERY_SAVER = "battery_saver";
    public static final String THERMAL_SHIELD = "thermal_shield";
    public static final String AI_ADAPTIVE = "ai_adaptive";

    private PulseGamingEngine() { }

    public static boolean isValidMode(String mode) {
        return BLACK_HOLE_MAX.equals(mode) || COMPETITIVE.equals(mode)
            || BALANCED.equals(mode) || BATTERY_SAVER.equals(mode)
            || THERMAL_SHIELD.equals(mode) || AI_ADAPTIVE.equals(mode);
    }

    public static String normalizeMode(String mode) {
        return isValidMode(mode) ? mode : DEFAULT_MODE;
    }

    public static String modeName(String mode) {
        switch (normalizeMode(mode)) {
            case BLACK_HOLE_MAX: return "BLACK HOLE MAX";
            case COMPETITIVE: return "COMPETITIVE";
            case BALANCED: return "BALANCED";
            case BATTERY_SAVER: return "BATTERY SAVER";
            case THERMAL_SHIELD: return "THERMAL SHIELD";
            default: return "AI ADAPTIVE";
        }
    }

    /** Apply gaming policy only to apps already classified as games. */
    public static String resolveProfile(
        String mode, String detectedProfile, int thermalStatus,
        float batteryTempC, float thermalHeadroom, boolean powerSave
    ) {
        String base = detectedProfile == null ? "balanced" : detectedProfile;
        if (!"game".equals(base)) return base;
        switch (normalizeMode(mode)) {
            case BALANCED: return "balanced";
            case BATTERY_SAVER:
            case THERMAL_SHIELD: return "battery";
            case AI_ADAPTIVE:
                return isHot(thermalStatus, batteryTempC, thermalHeadroom) || powerSave ? "battery" : "game";
            case BLACK_HOLE_MAX:
            case COMPETITIVE:
            default: return "game";
        }
    }

    /** This guard slows PULSE's own sampling/HUD work; it does not throttle a game. */
    public static boolean isThermalGuard(
        String mode, int thermalStatus, float batteryTempC,
        float thermalHeadroom, boolean powerSave
    ) {
        String normalized = normalizeMode(mode);
        return THERMAL_SHIELD.equals(normalized) || BATTERY_SAVER.equals(normalized)
            || isHot(thermalStatus, batteryTempC, thermalHeadroom) || powerSave;
    }

    public static long detectionIntervalMs(String mode, String profile) {
        if (!"game".equals(profile)) return 5_000L;
        switch (normalizeMode(mode)) {
            case COMPETITIVE: return 1_500L;
            case BLACK_HOLE_MAX: return 2_000L;
            default: return 2_500L;
        }
    }

    private static boolean isHot(int thermalStatus, float batteryTempC, float thermalHeadroom) {
        return thermalStatus >= 2
            || (!Float.isNaN(batteryTempC) && !Float.isInfinite(batteryTempC) && batteryTempC >= 41.5f)
            || (!Float.isNaN(thermalHeadroom) && !Float.isInfinite(thermalHeadroom) && thermalHeadroom >= 0.80f);
    }
}
