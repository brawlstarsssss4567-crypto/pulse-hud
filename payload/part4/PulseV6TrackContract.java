package ru.pulse.hud;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

/** Fixed tensor, benchmark and release-gate contract for PULSE V6 multi-input ONNX tracks. */
public final class PulseV6TrackContract {
    public enum Track {
        TEMPORAL_SR("temporal_sr", "pulse.v6.temporal", 1000L),
        RTX_DENOISE("rtx_denoise", "pulse.v6.neural_rtx", 100L),
        FRAME_GENERATION("frame_generation", "pulse.v6.motion", 1000L);

        public final String id;
        public final String modelId;
        public final long minimumTrainingSourceGroups;
        Track(String id, String modelId, long minimumTrainingSourceGroups) {
            this.id = id;
            this.modelId = modelId;
            this.minimumTrainingSourceGroups = minimumTrainingSourceGroups;
        }
    }

    private static final int MIN_TRAINING_EPOCHS = 20;
    private static final long MIN_TRAINING_SAMPLES = 100_000L;
    private static final long MIN_TEST_SAMPLES = 100L;
    private static final long MIN_TEST_SOURCE_GROUPS = 100L;
    private static final double MIN_TEST_PSNR_DB = 30.0;
    private static final double MIN_BASELINE_GAIN_DB = 0.05;
    private static final double MIN_SSIM_GAIN = 0.0;
    private static final double MAX_P95_LATENCY_MS = 33.333;

    private PulseV6TrackContract() { }

    public static List<String> inputNames(Track track) {
        switch (track) {
            case TEMPORAL_SR:
                return Arrays.asList(
                    "current_lr_rgb",
                    "previous_lr_rgb",
                    "backward_flow_xy",
                    "motion_confidence",
                    "scene_guides_depth_normals_albedo"
                );
            case RTX_DENOISE:
                return Collections.singletonList("noisy_radiance_depth_normals_albedo");
            case FRAME_GENERATION:
                return Arrays.asList("frame0_rgb", "frame2_rgb");
            default:
                throw new IllegalArgumentException("Unknown PULSE V6 track.");
        }
    }

    public static long[] inputShape(Track track, String inputName) {
        switch (track) {
            case TEMPORAL_SR:
                if ("current_lr_rgb".equals(inputName) || "previous_lr_rgb".equals(inputName)) return new long[]{1,3,64,64};
                if ("backward_flow_xy".equals(inputName)) return new long[]{1,2,64,64};
                if ("motion_confidence".equals(inputName)) return new long[]{1,1,64,64};
                if ("scene_guides_depth_normals_albedo".equals(inputName)) return new long[]{1,7,64,64};
                break;
            case RTX_DENOISE:
                if ("noisy_radiance_depth_normals_albedo".equals(inputName)) return new long[]{1,10,64,64};
                break;
            case FRAME_GENERATION:
                if ("frame0_rgb".equals(inputName) || "frame2_rgb".equals(inputName)) return new long[]{1,3,128,128};
                break;
            default:
                break;
        }
        throw new IllegalArgumentException("Unknown input ABI for " + track.id + ": " + inputName);
    }

    public static long[] outputShape(Track track) {
        switch (track) {
            case TEMPORAL_SR:
            case FRAME_GENERATION:
                return new long[]{1,3,128,128};
            case RTX_DENOISE:
                return new long[]{1,3,64,64};
            default:
                throw new IllegalArgumentException("Unknown PULSE V6 track.");
        }
    }

    public static String outputName(Track track) {
        switch (track) {
            case TEMPORAL_SR: return "temporal_sr_rgb";
            case RTX_DENOISE: return "denoised_linear_rgb";
            case FRAME_GENERATION: return "intermediate_frame_rgb";
            default: throw new IllegalArgumentException("Unknown PULSE V6 track.");
        }
    }

    public static boolean isProductionManifestReady(
        Track track,
        String manifestTrack,
        String modelId,
        String deploymentStatus,
        String qualityGateStatus,
        boolean independentBenchmark,
        String benchmarkSplit,
        boolean sourceSplitVerified,
        String sourceSplitFingerprint,
        int trainingEpochs,
        long trainingSamples,
        long trainingSourceGroups,
        long testSamples,
        long testSourceGroups,
        double testPsnrDb,
        double baselineGainDb,
        double ssimGain,
        boolean androidDeviceValidated,
        boolean nativeRendererIntegrated,
        String testedProvider,
        double p95LatencyMs,
        List<String> inputNames,
        Map<String, long[]> inputShapes,
        List<String> outputNames,
        long[] outputShape
    ) {
        if (track == null
            || !track.id.equals(manifestTrack)
            || !track.modelId.equals(modelId)
            || !"PRODUCTION_SIGNED".equals(deploymentStatus)
            || !"PASS".equals(qualityGateStatus)
            || !independentBenchmark
            || !"test".equals(benchmarkSplit)
            || !sourceSplitVerified
            || sourceSplitFingerprint == null
            || !sourceSplitFingerprint.matches("[a-fA-F0-9]{64}")) return false;

        if (trainingEpochs < MIN_TRAINING_EPOCHS
            || trainingSamples < MIN_TRAINING_SAMPLES
            || trainingSourceGroups < track.minimumTrainingSourceGroups
            || testSamples < MIN_TEST_SAMPLES
            || testSourceGroups < MIN_TEST_SOURCE_GROUPS) return false;

        if (!Double.isFinite(testPsnrDb) || testPsnrDb < MIN_TEST_PSNR_DB
            || !Double.isFinite(baselineGainDb) || baselineGainDb < MIN_BASELINE_GAIN_DB
            || !Double.isFinite(ssimGain) || ssimGain < MIN_SSIM_GAIN) return false;

        boolean supportedProvider = "NNAPI".equals(testedProvider)
            || "XNNPACK".equals(testedProvider)
            || "CPU".equals(testedProvider);
        if (!androidDeviceValidated || !nativeRendererIntegrated || !supportedProvider
            || !Double.isFinite(p95LatencyMs) || p95LatencyMs <= 0.0
            || p95LatencyMs > MAX_P95_LATENCY_MS) return false;

        List<String> expectedInputs = inputNames(track);
        if (!expectedInputs.equals(inputNames)) return false;
        if (inputShapes == null || inputShapes.size() != expectedInputs.size()) return false;
        for (String name : expectedInputs) {
            long[] expected = inputShape(track, name);
            long[] actual = inputShapes.get(name);
            if (actual == null || !Arrays.equals(expected, actual)) return false;
        }
        return outputNames != null
            && outputNames.size() == 1
            && outputName(track).equals(outputNames.get(0))
            && Arrays.equals(outputShape(track), outputShape);
    }
}
