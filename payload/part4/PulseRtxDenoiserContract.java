package ru.pulse.hud;

import java.util.regex.Pattern;

/** Pure-Java ABI and evidence gate shared by RTX Neural packaging and Android runtime. */
public final class PulseRtxDenoiserContract {
    public static final String MODEL_ID = "pulse.rtx.neural_denoiser";
    public static final String INPUT_ABI = "PULSE_RTX_NEURAL_DENOISE_64X64_10CH";
    public static final String INPUT_NAME = "noisy_rgb_depth_normal_albedo";
    public static final String OUTPUT_NAME = "clean_linear_rgb";
    public static final int TILE_SIZE = 64;
    public static final int INPUT_CHANNELS = 10;
    public static final int OUTPUT_CHANNELS = 3;
    private static final Pattern SHA256 = Pattern.compile("^[a-fA-F0-9]{64}$");
    private static final Pattern SEMVER = Pattern.compile("^[0-9]+\\.[0-9]+\\.[0-9]+$");

    private PulseRtxDenoiserContract() { }

    public static boolean isValidManifest(
        String modelId, String version, String fileName, String inputAbi,
        String inputName, String outputName, int inputChannels,
        int tileWidth, int tileHeight, int outputChannels, String precision,
        String status, String qualityGate, boolean packageEligible,
        boolean productionEligible, long trainingTiles, int trainingEpochs,
        int independentTestScenes, String sha256, String datasetAuditSha256,
        String testManifestSha256, String signingPublicKeySha256,
        long modelBytes, double onnxParityError, double psnrGainDb,
        double meanSsimGain
    ) {
        return MODEL_ID.equals(modelId)
            && version != null && SEMVER.matcher(version).matches()
            && "model.onnx".equals(fileName)
            && INPUT_ABI.equals(inputAbi)
            && INPUT_NAME.equals(inputName)
            && OUTPUT_NAME.equals(outputName)
            && inputChannels == INPUT_CHANNELS
            && tileWidth == TILE_SIZE && tileHeight == TILE_SIZE
            && outputChannels == OUTPUT_CHANNELS
            && "fp32".equals(precision)
            && "SIGNED_RESEARCH_PACKAGE".equals(status)
            && "RESEARCH_QUALITY_PASS".equals(qualityGate)
            && packageEligible && !productionEligible
            && trainingTiles >= 1_000_000L
            && trainingEpochs >= 20
            && independentTestScenes >= 100
            && sha256 != null && SHA256.matcher(sha256).matches()
            && datasetAuditSha256 != null && SHA256.matcher(datasetAuditSha256).matches()
            && testManifestSha256 != null && SHA256.matcher(testManifestSha256).matches()
            && signingPublicKeySha256 != null && SHA256.matcher(signingPublicKeySha256).matches()
            && modelBytes > 0L && modelBytes <= 128L * 1024L * 1024L
            && Double.isFinite(onnxParityError) && onnxParityError >= 0.0 && onnxParityError <= 1e-4
            && Double.isFinite(psnrGainDb) && psnrGainDb >= 0.05
            && Double.isFinite(meanSsimGain) && meanSsimGain >= 0.0;
    }

    /** NCHW float tile: noisy RGB, normalized depth, signed view normals, normalized albedo. */
    public static boolean isValidInput(float[] values) {
        if (values == null || values.length != INPUT_CHANNELS * TILE_SIZE * TILE_SIZE) return false;
        int plane = TILE_SIZE * TILE_SIZE;
        for (int i = 0; i < values.length; i++) {
            float value = values[i];
            if (!Float.isFinite(value)) return false;
            int channel = i / plane;
            if (channel >= 4 && channel <= 6) {
                if (value < -1f || value > 1f) return false;
            } else if (value < 0f || value > 1f) {
                return false;
            }
        }
        return true;
    }

    public static boolean isValidOutput(float[] values) {
        if (values == null || values.length != OUTPUT_CHANNELS * TILE_SIZE * TILE_SIZE) return false;
        for (float value : values) if (!Float.isFinite(value)) return false;
        return true;
    }
}
