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
    public static final String MODE_OFF = "off", MODE_QUALITY = "quality", MODE_BALANCED = "balanced";
    public static final String MODE_PERFORMANCE = "performance", MODE_ULTRA_PERFORMANCE = "ultra_performance";
    public static final String DEFAULT_MODE = MODE_BALANCED;
    public static final String SPATIAL_SR = "spatial_sr", TEMPORAL_SR = "temporal_sr";
    public static final String FRAME_GENERATION = "frame_generation", DENOISING = "denoising";
    public static final String SCREEN_SPACE_AO = "screen_space_ao", SCREEN_SPACE_GI = "screen_space_gi";
    public static final String SCREEN_SPACE_CONTACT_SHADOWS = "screen_space_contact_shadows";
    public static final String SCREEN_SPACE_REFLECTIONS = "screen_space_reflections";
    public static final String HARDWARE_RAY_TRACING = "hardware_ray_tracing";
    public static final String STATUS_AVAILABLE = "AVAILABLE", STATUS_EXPERIMENTAL = "EXPERIMENTAL";
    public static final String STATUS_REQUIRES_RENDERER = "REQUIRES_RENDERER_INTEGRATION";
    public static final String STATUS_MISSING_INPUTS = "MISSING_RENDER_INPUTS", STATUS_UNSUPPORTED = "UNAVAILABLE";
    public static final String STATUS_MODEL_NOT_LOADED = "MODEL_NOT_LOADED";

    public static final class RendererCapabilities {
        public boolean rendererIntegrated, computeBackend, vulkan, vulkan12OrNewer;
        public boolean rayQuery, accelerationStructures, bufferDeviceAddress, accelerationStructureBuild;
        public boolean framePacing;
        /** Set only after a signed, quality-gated spatial model is loaded. */
        public boolean spatialModelLoaded;
        /** Set only after the dedicated RTX neural denoiser model is loaded. */
        public boolean rtxDenoiserModelLoaded;
    }
    public static final class FrameInputs {
        public boolean hasColor, hasDepth, hasNormals, hasMotionVectors, hasReverseMotionVectors;
        public boolean hasHistory, hasPreviousFrame, hasNextFrame;
        public boolean hasTopLevelAccelerationStructure;
        public boolean hasLinearHdrColor, hasDiffuseAlbedo;
    }
    private PulseGraphicsEngine() { }

    public static boolean isValidMode(String mode) {
        return MODE_OFF.equals(mode) || MODE_QUALITY.equals(mode) || MODE_BALANCED.equals(mode)
            || MODE_PERFORMANCE.equals(mode) || MODE_ULTRA_PERFORMANCE.equals(mode);
    }
    public static String normalizeMode(String mode) { return isValidMode(mode) ? mode : DEFAULT_MODE; }
    public static boolean isValidFeature(String feature) {
        return SPATIAL_SR.equals(feature) || TEMPORAL_SR.equals(feature) || FRAME_GENERATION.equals(feature)
            || DENOISING.equals(feature) || SCREEN_SPACE_AO.equals(feature) || SCREEN_SPACE_GI.equals(feature)
            || SCREEN_SPACE_CONTACT_SHADOWS.equals(feature) || SCREEN_SPACE_REFLECTIONS.equals(feature)
            || HARDWARE_RAY_TRACING.equals(feature);
    }
    /** Package feature declarations are not proof that the runtime pipeline is usable. */
    public static String resolveFeatureStatus(String feature, RendererCapabilities caps, FrameInputs inputs) {
        if (!isValidFeature(feature)) return STATUS_UNSUPPORTED;
        if (caps == null || !caps.rendererIntegrated) return STATUS_REQUIRES_RENDERER;
        if (inputs == null || !inputs.hasColor || !caps.computeBackend) return STATUS_UNSUPPORTED;
        if (SPATIAL_SR.equals(feature))
            return caps.spatialModelLoaded ? STATUS_EXPERIMENTAL : STATUS_MODEL_NOT_LOADED;
        if (TEMPORAL_SR.equals(feature))
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasHistory && inputs.hasPreviousFrame
                ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        if (FRAME_GENERATION.equals(feature))
            return inputs.hasDepth && inputs.hasMotionVectors && inputs.hasReverseMotionVectors
                && inputs.hasPreviousFrame && inputs.hasNextFrame && caps.framePacing
                ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        if (DENOISING.equals(feature)) {
            if (!caps.rtxDenoiserModelLoaded) return STATUS_MODEL_NOT_LOADED;
            return inputs.hasLinearHdrColor && inputs.hasDepth && inputs.hasNormals && inputs.hasDiffuseAlbedo
                ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        }
        if (SCREEN_SPACE_AO.equals(feature))
            return inputs.hasDepth && inputs.hasNormals ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        if (SCREEN_SPACE_GI.equals(feature) || SCREEN_SPACE_CONTACT_SHADOWS.equals(feature)
            || SCREEN_SPACE_REFLECTIONS.equals(feature))
            return inputs.hasDepth && inputs.hasNormals ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
        if (HARDWARE_RAY_TRACING.equals(feature)) {
            if (!caps.vulkan || !caps.vulkan12OrNewer || !caps.rayQuery || !caps.accelerationStructures
                || !caps.bufferDeviceAddress || !caps.accelerationStructureBuild) return STATUS_UNSUPPORTED;
            return inputs.hasDepth && inputs.hasNormals && inputs.hasTopLevelAccelerationStructure
                ? STATUS_EXPERIMENTAL : STATUS_MISSING_INPUTS;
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
