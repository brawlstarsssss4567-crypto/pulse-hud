package ru.pulse.hud;

public final class PulseRtxDenoiserContractTest {
    private static void check(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static boolean validManifest() {
        return PulseRtxDenoiserContract.isValidManifest(
            PulseRtxDenoiserContract.MODEL_ID, "1.2.3", "model.onnx",
            PulseRtxDenoiserContract.INPUT_ABI, PulseRtxDenoiserContract.INPUT_NAME,
            PulseRtxDenoiserContract.OUTPUT_NAME, 10, 64, 64, 3, "fp32",
            "SIGNED_RESEARCH_PACKAGE", "RESEARCH_QUALITY_PASS", true, false,
            1_000_000L, 20, 100, "a".repeat(64), "b".repeat(64),
            "c".repeat(64), "d".repeat(64), 8_000_000L, 1e-6, 0.08, 0.001
        );
    }

    public static void main(String[] args) {
        check(validManifest(), "accept complete research package manifest");
        check(!PulseRtxDenoiserContract.isValidManifest(
            PulseRtxDenoiserContract.MODEL_ID, "1.2.3", "model.onnx",
            PulseRtxDenoiserContract.INPUT_ABI, PulseRtxDenoiserContract.INPUT_NAME,
            PulseRtxDenoiserContract.OUTPUT_NAME, 10, 64, 64, 3, "fp32",
            "SIGNED_RESEARCH_PACKAGE", "RESEARCH_QUALITY_PASS", true, true,
            1_000_000L, 20, 100, "a".repeat(64), "b".repeat(64),
            "c".repeat(64), "d".repeat(64), 8_000_000L, 1e-6, 0.08, 0.001
        ), "production flag must remain false");
        check(!PulseRtxDenoiserContract.isValidManifest(
            PulseRtxDenoiserContract.MODEL_ID, "1.2.3", "model.onnx",
            PulseRtxDenoiserContract.INPUT_ABI, PulseRtxDenoiserContract.INPUT_NAME,
            PulseRtxDenoiserContract.OUTPUT_NAME, 10, 64, 64, 3, "fp32",
            "SIGNED_RESEARCH_PACKAGE", "RESEARCH_QUALITY_PASS", true, false,
            999_999L, 20, 100, "a".repeat(64), "b".repeat(64),
            "c".repeat(64), "d".repeat(64), 8_000_000L, 1e-6, 0.08, 0.001
        ), "reject insufficient training tiles");
        check(!PulseRtxDenoiserContract.isValidManifest(
            PulseRtxDenoiserContract.MODEL_ID, "1.2.3", "model.onnx",
            PulseRtxDenoiserContract.INPUT_ABI, PulseRtxDenoiserContract.INPUT_NAME,
            PulseRtxDenoiserContract.OUTPUT_NAME, 10, 64, 64, 3, "fp32",
            "SIGNED_RESEARCH_PACKAGE", "RESEARCH_QUALITY_PASS", true, false,
            1_000_000L, 19, 100, "a".repeat(64), "b".repeat(64),
            "c".repeat(64), "d".repeat(64), 8_000_000L, 1e-6, 0.08, 0.001
        ), "reject insufficient training epochs");

        float[] input = new float[10 * 64 * 64];
        check(PulseRtxDenoiserContract.isValidInput(input), "accept normalized 10-channel tile");
        input[4 * 64 * 64] = -1f;
        check(PulseRtxDenoiserContract.isValidInput(input), "accept signed normals");
        input[7 * 64 * 64] = 1.01f;
        check(!PulseRtxDenoiserContract.isValidInput(input), "reject out-of-range albedo");
        input[7 * 64 * 64] = 0.5f;
        input[0] = Float.NaN;
        check(!PulseRtxDenoiserContract.isValidInput(input), "reject non-finite radiance");
        check(!PulseRtxDenoiserContract.isValidOutput(new float[12]), "reject wrong output size");
        check(PulseRtxDenoiserContract.isValidOutput(new float[3 * 64 * 64]), "accept finite RGB output");
        System.out.println("PulseRtxDenoiserContractTest: PASS");
    }
}
