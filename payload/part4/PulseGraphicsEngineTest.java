package ru.pulse.hud;
public final class PulseGraphicsEngineTest {
    private static void check(boolean value, String message) { if (!value) throw new AssertionError(message); }
    private static PulseGraphicsEngine.RendererCapabilities renderer() {
        PulseGraphicsEngine.RendererCapabilities c = new PulseGraphicsEngine.RendererCapabilities();
        c.rendererIntegrated=true; c.computeBackend=true; c.vulkan=true; c.vulkan12OrNewer=true;
        c.rayQuery=true; c.accelerationStructures=true; c.bufferDeviceAddress=true;
        c.accelerationStructureBuild=true; c.framePacing=true; return c;
    }
    private static PulseGraphicsEngine.FrameInputs fullInputs() {
        PulseGraphicsEngine.FrameInputs i = new PulseGraphicsEngine.FrameInputs();
        i.hasColor=true; i.hasDepth=true; i.hasNormals=true; i.hasMotionVectors=true;
        i.hasReverseMotionVectors=true; i.hasHistory=true; i.hasPreviousFrame=true; i.hasNextFrame=true;
        i.hasTopLevelAccelerationStructure=true; return i;
    }
    public static void main(String[] args) {
        check(PulseGraphicsEngine.isValidMode("balanced"),"balanced mode");
        check(PulseGraphicsEngine.isValidMode("ultra_performance"),"ultra performance mode");
        check(!PulseGraphicsEngine.isValidMode("overclock"),"reject unknown mode");
        check("balanced".equals(PulseGraphicsEngine.normalizeMode("unknown")),"safe fallback");
        check(PulseGraphicsEngine.isValidFeature(PulseGraphicsEngine.FRAME_GENERATION),"frame generation");
        check(PulseGraphicsEngine.isValidFeature(PulseGraphicsEngine.SCREEN_SPACE_GI),"screen-space GI");
        check(PulseGraphicsEngine.isValidFeature(PulseGraphicsEngine.SCREEN_SPACE_CONTACT_SHADOWS),"contact shadows");
        check(!PulseGraphicsEngine.isValidFeature("arbitrary_native_action"),"reject unknown feature");
        PulseGraphicsEngine.RendererCapabilities caps=renderer();
        PulseGraphicsEngine.FrameInputs inputs=fullInputs();
        caps.rendererIntegrated=false;
        check(PulseGraphicsEngine.STATUS_REQUIRES_RENDERER.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SPATIAL_SR,caps,inputs)),"no fake renderer");
        caps.rendererIntegrated=true;
        check(PulseGraphicsEngine.STATUS_MODEL_NOT_LOADED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SPATIAL_SR,caps,inputs)),"SR requires a loaded model");
        caps.spatialModelLoaded=true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SPATIAL_SR,caps,inputs)),"spatial SR model loaded");
        inputs.hasHistory=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.TEMPORAL_SR,caps,inputs)),"temporal history");
        inputs.hasHistory=true; inputs.hasReverseMotionVectors=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION,caps,inputs)),"reverse motion");
        inputs.hasReverseMotionVectors=true; inputs.hasHistory=false;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION,caps,inputs)),"frame generation uses adjacent frames without separate history");
        caps.framePacing=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION,caps,inputs)),"frame pacing");
        caps.framePacing=true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.FRAME_GENERATION,caps,inputs)),"frame generation inputs");
        check(PulseGraphicsEngine.STATUS_MODEL_NOT_LOADED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.DENOISING,caps,inputs)),"RTX denoiser requires loaded model");
        caps.rtxDenoiserModelLoaded=true;
        inputs.hasDepth=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.DENOISING,caps,inputs)),"denoising depth");
        inputs.hasDepth=true;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.DENOISING,caps,inputs)),"denoising requires HDR, normals and albedo");
        inputs.hasLinearHdrColor=true;
        inputs.hasDiffuseAlbedo=true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.DENOISING,caps,inputs)),"RTX denoising inputs ready");
        inputs.hasDepth=true; inputs.hasNormals=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_AO,caps,inputs)),"AO normals");
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_GI,caps,inputs)),"GI normals");
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_CONTACT_SHADOWS,caps,inputs)),"shadow normals");
        inputs.hasNormals=true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_AO,caps,inputs)),"AO inputs ready");
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_GI,caps,inputs)),"GI input ready");
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.SCREEN_SPACE_CONTACT_SHADOWS,caps,inputs)),"shadow input ready");
        caps.accelerationStructures=false;
        check(PulseGraphicsEngine.STATUS_UNSUPPORTED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT acceleration structures");
        caps.accelerationStructures=true;
        caps.bufferDeviceAddress=false;
        check(PulseGraphicsEngine.STATUS_UNSUPPORTED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT buffer device address");
        caps.bufferDeviceAddress=true;
        caps.accelerationStructureBuild=false;
        check(PulseGraphicsEngine.STATUS_UNSUPPORTED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT build support");
        caps.accelerationStructureBuild=true;
        caps.vulkan12OrNewer=false;
        check(PulseGraphicsEngine.STATUS_UNSUPPORTED.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT Vulkan 1.2");
        caps.vulkan12OrNewer=true;
        inputs.hasDepth=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT requires depth");
        inputs.hasDepth=true; inputs.hasNormals=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT requires normals");
        inputs.hasNormals=true; inputs.hasTopLevelAccelerationStructure=false;
        check(PulseGraphicsEngine.STATUS_MISSING_INPUTS.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT requires scene TLAS");
        inputs.hasTopLevelAccelerationStructure=true;
        check(PulseGraphicsEngine.STATUS_EXPERIMENTAL.equals(
            PulseGraphicsEngine.resolveFeatureStatus(PulseGraphicsEngine.HARDWARE_RAY_TRACING,caps,inputs)),"RT gated");
        check(!PulseGraphicsEngine.modeDescription("off").isEmpty(),"mode description");
        System.out.println("PulseGraphicsEngineTest: PASS");
    }
}
