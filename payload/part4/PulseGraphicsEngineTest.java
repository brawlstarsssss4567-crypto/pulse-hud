package ru.pulse.hud;

public final class PulseGraphicsEngineTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static PulseGraphicsEngine.RendererCapabilities renderer() {
        PulseGraphicsEngine.RendererCapabilities caps = new PulseGraphicsEngine.RendererCapabilities();
        caps.rendererIntegrated = true;
        caps.computeBackend = true;
        caps.vulkan = true;
        caps.rayQuery = true;
        caps.accelerationStructures = true;
        caps.framePacing = true;
        return caps;
    }

    private static PulseGraphicsEngine.FrameInputs fullInputs() {
        PulseGraphicsEngine.FrameInputs inputs = new PulseGraphicsEngine.FrameInputs();
        inputs.hasColor = true;
        inputs.hasDepth = true;
        inputs.hasNormals = true;
        inputs.hasMotionVectors = true;
        inputs.hasReverseMotionVectors = true;
        inputs.hasHistory = true;
        inputs.hasPreviousFrame = true;
        inputs.hasNextFrame = true;
        return inputs;
    }

    public static void main(String[] args) {
        check(PulseGraphicsEngine.isValidMode("balanced"), "balanced mode");
        check(PulseGraphicsEngine.isValidMode("ultra_performance"), "ultra performance mode");
        check(!PulseGraphicsEngine.isValidMode("overclock"), "reject unknown mode");
        check("balanced".equals(PulseGraphicsEngine.normalizeMode("unknown")), "safe fallback");
        check(PulseGraphicsEngine.isValidFeature(PulseGraphicsEngine.FRAME_GENERATION), "frame generation feature");
        check(!PulseGraphicsEngine.isValidFeature("arbitrary_native_action"), "reject unknown feature");

        PulseGraphicsEngine.RendererCapabilities caps = renderer();
        PulseGraphicsEngine.FrameInputs inputs = fullInputs();
        caps.rendererIntegrated = false;
        check(PulseGraphicsEngine.STATUS_REQUIRES_RENDERER.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SPATIAL_SR, caps, inputs)),
            "no fake live renderer");
        caps.rendererIntegrated = true;

        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SPATIAL_SR, caps, inputs)),
            "spatial SR");

        inputs.hasHistory = false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.TEMPORAL_SR, caps, inputs)),
            "temporal reconstruction needs history");
        inputs.hasHistory = true;

        inputs.hasReverseMotionVectors = false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION, caps, inputs)),
            "frame generation needs backward motion vectors");
        inputs.hasReverseMotionVectors = true;
        caps.framePacing = false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION, caps, inputs)),
            "frame generation needs frame pacing");
        caps.framePacing = true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION, caps, inputs)),
            "frame generation requires paired motion and adjacent frames");

        inputs.hasDepth = false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.DENOISING, caps, inputs)),
            "depth-aware denoising inputs");
        inputs.hasDepth = true;
        inputs.hasNormals = false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_REFLECTIONS, caps, inputs)),
            "screen-space reflections need normals");
        inputs.hasNormals = true;

        caps.accelerationStructures = false;
        check(PulseGraphicsEngine.STATUS_UNSUPPORTED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING, caps, inputs)),
            "ray query without acceleration structures is not enough");
        caps.accelerationStructures = true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING, caps, inputs)),
            "hardware RT remains experimental");

        check(!PulseGraphicsEngine.modeDescription("off").isEmpty(), "mode description");
        System.out.println("PulseGraphicsEngineTest: PASS");
    }
}
