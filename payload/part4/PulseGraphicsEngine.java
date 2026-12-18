package ru.pulse.hud;

/** Capability-gated policy for the original PULSE Graphics SDK. */
public final class PulseGraphicsEngine {
    public static final String KEY_MODE = "pulse_graphics_mode";
    public static final String KEY_SPATIAL = "pulse_graphics_spatial";
    public static final String KEY_TEMPORAL = "pulse_graphics_temporal";
    public static final String KEY_FRAME_GENERATION = "pulse_graphics_frame_generation";
    public static final String KEY_DENOISING = "pulse_graphics_denoising";
    public static final String KEY_SCREEN_SPACE = "pulse_graphics_screen_space";
    public static final String KEY_HARDWARE_RT = "pulse_graphics_hardware_rt";

    public static final String MODE_OFF = "off";
    public static final String MODE_QUALITY = "quality";
    public static final String MODE_BALANCED = "balanced";
    public static final String MODE_PERFORMANCE = "performance";
    public static final String MODE_ULTRA_PERFORMANCE = "ultra_performance";
    public static final String DEFAULT_MODE = MODE_BALANCED;

    public static final String SPATIAL_SR = "spatial_sr";
    public static final String TEMPORAL_SR = "temporal_sr";
    public static final String FRAME_GENERATION = "frame_generation";
    public static final String DENOISING = "denoising";
    public static final String SCREEN_SPACE_AO = "screen_space_ao";
    public static final String SCREEN_SPACE_REFLECTIONS = "screen_space_reflections";
    public static final String HARDWARE_RAY_TRACING = "hardware_ray_tracing";

    public static final String STATUS_AVAILABLE = "AVAILABLE";
    public static final String STATUS_EXPERIMENTAL = "EXPERIMENTAL";
    public static final String STATUS_REQUIRES_RENDERER = "REQUIRES_RENDERER_INTEGRATION";
    public static final String STATUS_MISSING_INPUTS = "MISSING_RENDER_INPUTS";
    public static final String STATUS_UNSUPPORTED = "UNAVAILABLE";

    public static final class RendererCapabilities {
        public boolean rendererIntegrated;
        public boolean computeBackend;
        public boolean vulkan;
        public boolean rayQuery;
        public boolean accelerationStructures;
        public boolean framePacing;
    }

    public static final class FrameInputs {
        public boolean hasColor;
        public boolean hasDepth;
        public boolean hasNormals;
        public boolean hasMotionVectors;
        public boolean hasReverseMotionVectors;
        public boolean hasHistory;
        public boolean hasPreviousFrame;
        public boolean hasNextFrame;
    }

    private PulseGraphicsEngine() { }

    public static boolean isValidMode(String mode) {
        return MODE_OFF.equals(mode) || MODE_QUALITY.equals(mode)
            || MODE_BALANCED.equals(mode) || MODE_PERFORMANCE.equals(mode)
            || MODE_ULTRA_PERFORMANCE.equals(mode);
    }

    public static String normalizeMode(String mode) {
        return isValidMode(mode) ? mode : DEFAULT_MODE;
    }

    public static boolean isValidFeature(String feature) {
        return SPATIAL_SR.equals(feature) || TEMPORAL_SR.equals(feature)
            || FRAME_GENERATION.equals(feature) || DENOISING.equals(feature)
            || SCREEN_SPACE_AO.equals(feature) || SCREEN_SPACE_REFLECTIONS.equals(feature)
            || HARDWARE_RAY_TRACING.equals(feature);
    }

    /** Package feature declarations are not proof that the runtime pipeline is usable. */
    public static String resolveFeatureStatus(
        String feature, RendererCapabilities caps, FrameInputs inputs
    ) {
        if (!isValidFeature(feature)) return STATUS_UNSUPPORTED;
        if (caps == null || !caps.rendererIntegrated) return STATUS_REQUIRES_RENDERER;
        if (inputs == null || !inputs.hasColor || !caps.computeBackend) return STATUS_UNSUPPORTED;

        if (SPATIAL_SR.equals(feature)) return STATUS_EXPERIMENTAL;
        if (TEMPORAL_SR.equals(feature)) {
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasHistory && inputs.hasPreviousFrame
                ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        }
        if (FRAME_GENERATION.equals(feature)) {
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasReverseMotionVectors
                && inputs.hasPreviousFrame && inputs.hasNextFrame && caps.framePacing
                ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        }
        if (DENOISING.equals(feature) || SCREEN_SPACE_AO.equals(feature)) {
            return inputs.hasDepth ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        }
        if (SCREEN_SPACE_REFLECTIONS.equals(feature)) {
            return inputs.hasDepth && inputs.hasNormals ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        }
        if (HARDWARE_RAY_TRACING.equals(feature)) {
            return caps.vulkan && caps.rayQuery && caps.accelerationStructures
                ? STATUS_EXPERIMENTAL : STATUS_UNSUPPORTED;
        }
        return STATUS_UNSUPPORTED;
    }

    public static String modeDescription(String mode) {
        switch (normalizeMode(mode)) {
            case MODE_OFF: return "Все графические эксперименты выключены.";
            case MODE_QUALITY: return "Профиль качества для интегрированного рендерера.";
            case MODE_PERFORMANCE: return "Профиль производительности для интегрированного рендерера.";
            case MODE_ULTRA_PERFORMANCE: return "Максимальное снижение внутреннего разрешения в поддерживаемом рендерере.";
            default: return "Сбалансированный профиль интегрированного рендерера.";
        }
    }
}
