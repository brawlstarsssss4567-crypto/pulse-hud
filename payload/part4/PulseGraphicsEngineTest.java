package ru.pulse.hud;

public final class PulseGraphicsEngineTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    public static void main(String[] args) {
        check(PulseGraphicsEngine.isValidMode("balanced"), "balanced mode");
        check(PulseGraphicsEngine.isValidMode("ultra_performance"), "ultra performance mode");
        check(!PulseGraphicsEngine.isValidMode("overclock"), "reject unknown mode");
        check("balanced".equals(PulseGraphicsEngine.normalizeMode("unknown")), "safe fallback");
        check(PulseGraphicsEngine.isValidFeature(PulseGraphicsEngine.FRAME_GENERATION), "frame generation feature");
        check(!PulseGraphicsEngine.isValidFeature("arbitrary_native_action"), "reject unknown feature");

        String noRenderer = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.SPATIAL_SR, false, true, true, true, true, true, true, true);
        check(PulseGraphicsEngine.STATUS_REQUIRES_RENDERER.equals(noRenderer), "no fake live renderer");

        String spatial = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.SPATIAL_SR, true, true, true, false, false, false, true, false);
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(spatial), "spatial SR");

        String missingMotion = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.FRAME_GENERATION, true, true, true, true, false, true, true, false);
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(missingMotion), "frame gen requires motion");

        String temporal = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.TEMPORAL_SR, true, true, true, true, true, true, true, false);
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(temporal), "temporal reconstruction");

        String missingDepth = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.DENOISING, true, true, true, false, false, false, true, false);
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(missingDepth), "depth-aware denoising inputs");

        String noRayQuery = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.HARDWARE_RAY_TRACING, true, true, true, true, true, true, true, false);
        check(PulseGraphicsEngine.STATUS_UNSUPPORTED.equals(noRayQuery), "Vulkan alone is not ray query");
        String rayQuery = PulseGraphicsEngine.resolveFeatureStatus(
            PulseGraphicsEngine.HARDWARE_RAY_TRACING, true, true, true, true, true, true, true, true);
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(rayQuery), "ray query remains experimental");

        check(!PulseGraphicsEngine.modeDescription("off").isEmpty(), "mode description");
        System.out.println("PulseGraphicsEngineTest: PASS");
    }
}
